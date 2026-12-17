"""High-level SurF API: build, train, encode (noising), decode (denoising) and generate.

SurF learns the cumulative intensity Lambda_theta(dt | h) of a multi-type event stream and
the type of the next event given when it happens, p_theta(k | h, dt):

    encode     z_i = Lambda_theta(tau_i | h_{i-1})          gaps of all types -> i.i.d. Exp(1) noise
    decode     dt  = Lambda_theta^{-1}(z | h), z ~ Exp(1)    noise -> time of the next event
               k   ~ p_theta(k | h, dt)                        ... and its type

Sequences are :class:`Sequence` objects (event times in the data's own unit plus the
model's type id of each event); :mod:`surf.synthetic` generates them with a known ground
truth. The full pipeline for the paper's benchmarks is :mod:`surf.main` and :mod:`surf.forecast`.
"""

import time
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

from .model import (
    SurFModel,
    amortized_nll_loss,
    csb_cumulative_intensity,
    csb_intensity,
    moe_integral,
    moe_intensity_at_tau,
)

VARIANTS = ("moe", "csb", "glq")
HEADS = {
    "moe": "mixture of exponentials (λ decays between events, closed form)",
    "csb": "cumulative softplus basis (λ rises between events, closed form)",
    "glq": "free-form λ = softplus(f) (any shape, Gauss–Legendre quadrature)",
}


def get_device(name: str = "auto") -> torch.device:
    """``auto`` picks CUDA when available, else CPU. (Apple MPS works too, via ``mps``,
    but is slower than the CPU for a model this small.)"""
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _device(model) -> torch.device:
    return next(model.parameters()).device


# =============================================================================
# Sequences and batches
# =============================================================================

class Sequence:
    """One event sequence, in the data's own time unit.

    ``times``       increasing event times t_1 < ... < t_N.
    ``type_ids``    the model's type id of each event, 1 .. num_types - 1. Id 0 is the null
                    type: a dataset whose types the model has never seen is fed this way, and
                    then only event times are predicted.
    ``T``           end of the observation window (default: the last event time).
    ``type_range``  the slice of type ids this sequence's events can take; type predictions
                    are restricted to it. None: the model does not predict its types.
    """

    def __init__(self, times, type_ids=None, T=None, type_range: Optional[slice] = None):
        self.times = np.asarray(times, dtype=float)
        self.gaps = np.diff(np.concatenate([[0.0], self.times]))
        self.type_ids = np.zeros(len(self.times), dtype=int) if type_ids is None else np.asarray(type_ids)
        self.T = float(self.times[-1] if T is None else T)
        self.type_range = type_range

    def __len__(self):
        return len(self.times)

    @property
    def has_types(self) -> bool:
        """True when the model predicts this sequence's types (more than one known type)."""
        return self.type_range is not None and self.type_range.stop - self.type_range.start > 1

    def prefix(self, n: int) -> "Sequence":
        """The first ``n`` events, observed up to the n-th one."""
        return Sequence(self.times[:n], self.type_ids[:n], self.times[n - 1], self.type_range)


def make_batch(seqs: List[Sequence], device="cpu") -> Dict[str, torch.Tensor]:
    """Pad with a BOS slot at index 0 and events at 1..L (the layout of :mod:`surf.data`)."""
    B, Lmax = len(seqs), max(len(s) for s in seqs)
    abs_t, inter = torch.zeros(B, Lmax + 1), torch.zeros(B, Lmax + 1)
    types = torch.zeros(B, Lmax + 1, dtype=torch.long)
    for b, s in enumerate(seqs):
        abs_t[b, 1:len(s) + 1] = torch.tensor(s.times, dtype=torch.float32)
        inter[b, 1:len(s) + 1] = torch.tensor(s.gaps, dtype=torch.float32)
        types[b, 1:len(s) + 1] = torch.tensor(s.type_ids, dtype=torch.long)
    lengths = torch.tensor([len(s) for s in seqs])
    batch = {
        "abs": abs_t, "inter": inter, "types": types, "lengths": lengths,
        "T": torch.tensor([s.T for s in seqs], dtype=torch.float32),
        "pad": torch.arange(Lmax + 1)[None, :] > lengths[:, None],
        "causal": torch.triu(torch.ones(Lmax + 1, Lmax + 1), diagonal=1).bool(),
    }
    return {k: v.to(device) for k, v in batch.items()}


# =============================================================================
# Forward pass and the amortized SurF loss
# =============================================================================

def _encode_history(model: SurFModel, batch, null_mark_prob=0.0):
    """Run the history encoder; also return the types the intensity head sees.

    In training, with probability ``null_mark_prob`` a whole sequence is shown with every
    type replaced by the null type 0, which is how a dataset with unknown types is fed.
    """
    types = batch["types"]
    if model.training and null_mark_prob > 0:
        hide = torch.rand(types.size(0), 1, device=types.device) < null_mark_prob
        types = torch.where(hide, torch.zeros_like(types), types)
    type_input, head_out, rates = model.encode(
        batch["abs"][..., None], batch["inter"][..., None], types,
        causal_mask=batch["causal"], src_key_padding_mask=batch["pad"])
    return type_input, head_out, rates, types


def _gather_head(model: SurFModel, head_out, rates, type_ids, idx):
    """Intensity-head output at positions ``idx`` (B, P), for any variant."""
    def g(x):
        return x.gather(1, idx[..., None].expand(-1, -1, x.size(-1)))
    if model.intensity_variant == "moe":
        return g(head_out), g(rates)
    if model.intensity_variant == "csb":
        return tuple(g(x) for x in head_out)
    return g(head_out), type_ids.gather(1, idx)          # glq: (hidden state, type ids)


def _cumulative_and_intensity(model: SurFModel, head, tau):
    """Lambda_theta(tau | h) and lambda_theta(tau | h) for a gathered head; tau is (B, P)."""
    if model.intensity_variant == "moe":
        return moe_integral(*head, tau), moe_intensity_at_tau(*head, tau)
    if model.intensity_variant == "csb":
        return csb_cumulative_intensity(*head, tau), csb_intensity(*head, tau)
    h, tid = head
    return model.intensity_head.compute_cumulative_and_intensity(h, tau, tid)


def _type_logits(model: SurFModel, type_input, idx, tau):
    """Logits of p_theta(type | h, tau) at positions ``idx`` (B, P) for gaps ``tau`` (B, P)."""
    ti = type_input.gather(1, idx[..., None].expand(-1, -1, type_input.size(-1)))
    return model.type_classifier(model.predict_types(ti, tau=tau[..., None]))


def _forward(model: SurFModel, batch, null_mark_prob=0.0):
    """Per-event (Lambda, lambda) at the observed gaps, the censored tail, and type logits."""
    type_input, head_out, rates, head_types = _encode_history(model, batch, null_mark_prob)
    B, S = batch["types"].shape
    pos = torch.arange(S - 1, device=batch["abs"].device)[None, :].expand(B, -1)   # position j -> event j+1
    tau = batch["inter"][:, 1:]
    mask = (pos < batch["lengths"][:, None]).float()
    Lam, lam = _cumulative_and_intensity(model, _gather_head(model, head_out, rates, head_types, pos),
                                         tau.clamp(min=model.epsilon))
    last = batch["lengths"][:, None]                       # right-censored tail [t_N, T]
    T_rem = (batch["T"] - batch["abs"].gather(1, last).squeeze(1)).clamp(min=0.0)[:, None]
    Lam_tail, _ = _cumulative_and_intensity(model, _gather_head(model, head_out, rates, head_types, last), T_rem)
    logits = _type_logits(model, type_input, pos, tau)
    return Lam, lam, mask, Lam_tail.squeeze(1), logits


def loss(model: SurFModel, batch, type_weight=0.5, null_mark_prob=0.0):
    """SurF loss per event: sum Lambda + Lambda(tail) - sum log lambda, plus the type cross-entropy.

    Returns (total loss, time NLL per event, type cross-entropy)."""
    Lam, lam, mask, Lam_tail, logits = _forward(model, batch, null_mark_prob)
    n_events = mask.sum().clamp(min=1.0)
    time_nll = amortized_nll_loss(Lam, lam, mask, Lam_tail) * Lam.size(0) / n_events
    type_ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), batch["types"][:, 1:].reshape(-1),
                              ignore_index=0)
    return time_nll + type_weight * type_ce, time_nll.item(), type_ce.item()


# =============================================================================
# Model and training
# =============================================================================

def build_model(variant: str, train: List[Sequence], num_types: Optional[int] = None, **sizes) -> SurFModel:
    """A small :class:`SurFModel` with head ``variant`` ("moe", "csb" or "glq").

    ``num_types`` is the size of the type vocabulary including the null type 0 (default: one
    more than the largest type id in ``train``). ``sizes`` overrides the layer sizes. The
    time normalization is one global log1p statistic over all of ``train``.
    """
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
    if num_types is None:
        num_types = 1 + max(int(np.max(s.type_ids, initial=0)) for s in train)
    config = dict(time_embedding_dim=32, type_embedding_dim=16, pred_net_hidden_dim=64,
                  transformer_ff_dim=64, transformer_layers=2, transformer_heads=4, dropout=0.0,
                  num_mix_components=6, num_csb_basis=12, num_glq_points=8)
    config.update(sizes)
    model = SurFModel(num_types=num_types, intensity_variant=variant, **config)
    model.set_time_statistics(torch.tensor(np.concatenate([s.times for s in train]), dtype=torch.float32),
                              torch.tensor(np.concatenate([s.gaps for s in train]), dtype=torch.float32))
    return model


def train(model: SurFModel, seqs: List[Sequence], epochs=80, batch_size=64, lr=1e-3, type_weight=0.5,
          null_mark_prob=0.5, seed=0, verbose=True) -> SurFModel:
    """Train with AdamW (one-cycle schedule) on the SurF loss; returns the model in eval mode.

    ``null_mark_prob``: share of training sequences shown with all types hidden (null type),
    so that the model also works on datasets whose types it has never seen.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = _device(model)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * int(np.ceil(len(seqs) / batch_size))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(seqs))
        running = np.zeros(3)
        for i in range(0, len(order), batch_size):
            batch = make_batch([seqs[j] for j in order[i:i + batch_size]], dev)
            total, nll, ce = loss(model, batch, type_weight, null_mark_prob)
            opt.zero_grad(set_to_none=True)
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            running += [total.item(), nll, ce]
        if verbose and (epoch == 1 or epoch % 20 == 0):
            n = int(np.ceil(len(seqs) / batch_size))
            print(f"  epoch {epoch:3d}/{epochs}  loss {running[0] / n:6.3f}  time NLL/event {running[1] / n:6.3f}  "
                  f"type CE {running[2] / n:5.3f}  ({time.time() - t0:4.0f}s)")
    return model.eval()


# =============================================================================
# Encoding (noising) and decoding (denoising)
# =============================================================================

@torch.no_grad()
def encode(model: SurFModel, seqs: List[Sequence], chunk=128) -> List[np.ndarray]:
    """Noising: the rescaled gaps z_i = Lambda_theta(tau_i | h_{i-1}) of every event of every
    sequence. For a well-fitted model they are i.i.d. Exp(1), whatever the event types."""
    out = []
    for i in range(0, len(seqs), chunk):
        part = seqs[i:i + chunk]
        Lam = _forward(model, make_batch(part, _device(model)))[0].cpu()
        out.extend(Lam[b, :len(s)].numpy() for b, s in enumerate(part))
    return out


@torch.no_grad()
def invert_cumulative(model: SurFModel, head, z, n_iter=40, return_path=False):
    """Solve Lambda_theta(dt | h) = z with a safeguarded Newton method.

    Newton steps are kept while they stay inside the bracket [lo, hi] and bisection is
    used otherwise, so the solver cannot diverge, even when lambda_theta(0 | h) ~ 0.
    ``head`` is a gathered head (B, P, ...); ``z`` is (B, P).
    """
    lo = torch.zeros_like(z)
    hi = torch.full_like(z, float(torch.expm1(model.inter_time_mean).clamp(min=1e-6)))
    # Gaps beyond max_dt (far above any training gap) are cut there: a head whose
    # Lambda_theta(inf | h) < z (e.g. MoE) puts that noise level at "no event soon".
    max_dt = float(torch.expm1(model.inter_time_mean + 5 * model.inter_time_std))
    for _ in range(80):                                     # grow hi until Lambda(hi) >= z
        below = (_cumulative_and_intensity(model, head, hi)[0] < z) & (hi < max_dt)
        if not below.any():
            break
        lo, hi = torch.where(below, hi, lo), torch.where(below, (2.0 * hi).clamp(max=max_dt), hi)
    dt = 0.5 * (lo + hi)
    path = [dt.clone()]
    for _ in range(n_iter):
        Lam, lam = _cumulative_and_intensity(model, head, dt)
        f = Lam - z
        lo, hi = torch.where(f < 0, dt, lo), torch.where(f >= 0, dt, hi)
        newton = dt - f / lam.clamp(min=1e-12)
        dt = torch.where((newton > lo) & (newton < hi), newton, 0.5 * (lo + hi))
        path.append(dt.clone())
    return (dt, torch.stack(path)) if return_path else dt


def _head_after_last(model: SurFModel, seq: Sequence, n: int):
    """The intensity head after the last event of ``seq``, repeated ``n`` times: (1, n, ...)."""
    dev = _device(model)
    _, head_out, rates, types = _encode_history(model, make_batch([seq], dev))
    return _gather_head(model, head_out, rates, types, torch.full((1, n), len(seq), device=dev))


@torch.no_grad()
def decode(model: SurFModel, seq: Sequence, z) -> np.ndarray:
    """Denoising: the gaps dt after the last event of ``seq`` with Lambda_theta(dt | h) = z,
    one for each noise value in ``z`` (draw z ~ Exp(1) to sample the next event time)."""
    z = np.atleast_1d(np.asarray(z, dtype=float))
    head = _head_after_last(model, seq, len(z))
    zt = torch.tensor(np.array([z]), dtype=torch.float32, device=_device(model))
    return invert_cumulative(model, head, zt)[0].cpu().numpy()


@torch.no_grad()
def cumulative_intensity(model: SurFModel, seq: Sequence, dt, return_intensity=False):
    """Lambda_theta(dt | h) after the last event of ``seq`` for each gap in ``dt``, and
    lambda_theta(dt | h) too with ``return_intensity``. 1 - exp(-Lambda) is the CDF of the next gap."""
    dt = np.atleast_1d(np.asarray(dt, dtype=float))
    head = _head_after_last(model, seq, len(dt))
    tau = torch.tensor(np.array([dt]), dtype=torch.float32, device=_device(model)).clamp(min=1e-6)
    Lam, lam = _cumulative_and_intensity(model, head, tau)
    Lam = Lam[0].cpu().numpy()
    return (Lam, lam[0].cpu().numpy()) if return_intensity else Lam


@torch.no_grad()
def next_type_probs(model: SurFModel, seq: Sequence, dt) -> np.ndarray:
    """p_theta(type of the next event | history of ``seq``, gap dt), one row per value of dt,
    over the sequence's own types (``seq.type_range``)."""
    if seq.type_range is None:
        raise ValueError("the model does not predict this sequence's types (type_range is None)")
    dev = _device(model)
    type_input = _encode_history(model, make_batch([seq], dev))[0]
    tau = torch.as_tensor(np.atleast_1d(dt), dtype=torch.float32, device=dev)[None]
    idx = torch.full_like(tau, len(seq), dtype=torch.long)
    return torch.softmax(_type_logits(model, type_input, idx, tau)[0, :, seq.type_range], -1).cpu().numpy()


@torch.no_grad()
def predict_next(model: SurFModel, seqs: List[Sequence], n_samples=20, chunk=16):
    """Next-event prediction after every event j >= 1, from ``n_samples`` decoded gaps.

    The noise levels are the evenly spaced quantiles z_k = -log(1 - (k - 1/2) / n_samples)
    of Exp(1) rather than random draws, which gives a lower-variance estimate of the mean.
    Returns, per sequence, the predicted gaps (mean of the decoded gaps; entry j - 1 is the
    gap after event j) and the type probabilities p_theta(k | h, dt) averaged over them
    (None when the model does not predict the sequence's types).
    """
    dev = _device(model)
    u = (torch.arange(n_samples, dtype=torch.float32) + 0.5) / n_samples
    z_levels = -torch.log1p(-u)
    gaps, probs = [], []
    for i in range(0, len(seqs), chunk):
        part = seqs[i:i + chunk]
        batch = make_batch(part, dev)
        type_input, head_out, rates, head_types = _encode_history(model, batch)
        B, S = batch["types"].shape
        idx = torch.arange(1, S - 1, device=dev).repeat_interleave(n_samples)[None].expand(B, -1)
        z = z_levels.repeat(S - 2)[None].expand(B, -1).contiguous().to(dev)
        dt = invert_cumulative(model, _gather_head(model, head_out, rates, head_types, idx), z)
        logits = _type_logits(model, type_input, idx, dt)
        mean = dt.view(B, S - 2, n_samples).mean(-1).cpu()
        for b, s in enumerate(part):
            gaps.append(mean[b, :len(s) - 1].numpy())
            if s.has_types:
                p = torch.softmax(logits[b, :, s.type_range], -1).view(S - 2, n_samples, -1).mean(1)
                probs.append(p[:len(s) - 1].cpu().numpy())
            else:
                probs.append(None)
    return gaps, probs


@torch.no_grad()
def intensity_path(model: SurFModel, seq: Sequence, n_grid=40, until=None):
    """lambda_theta(t | H_t) between events (and after the last one up to ``until``).

    Returns times, intensities and, when the model predicts the sequence's types, the type
    probabilities p_theta(k | h, t - t_last) at those times (else None).
    """
    dev = _device(model)
    batch = make_batch([seq], dev)
    type_input, head_out, rates, types = _encode_history(model, batch)
    edges = np.concatenate([[0.0], seq.times] + ([[until]] if until is not None else []))
    n_int = len(edges) - 1
    pos = torch.arange(n_int, device=dev)[None]
    head = _gather_head(model, head_out, rates, types, pos)
    head = tuple(x[0][:, None].expand(-1, n_grid, *x.shape[2:]) for x in head)
    dt = (torch.tensor(np.diff(edges), dtype=torch.float32)[:, None] * torch.linspace(0, 1, n_grid)[None]).to(dev)
    _, lam = _cumulative_and_intensity(model, head, dt.clamp(min=1e-6))
    t = (edges[:-1, None] + dt.cpu().numpy()).ravel()
    probs = None
    if seq.has_types:
        idx = pos.repeat_interleave(n_grid, dim=1)
        logits = _type_logits(model, type_input, idx, dt.reshape(1, -1).clamp(min=1e-6))
        probs = torch.softmax(logits[0, :, seq.type_range], -1).cpu().numpy()
    return t, lam.cpu().numpy().ravel(), probs


@torch.no_grad()
def generate(model: SurFModel, history: Sequence, horizon: int, n_samples=1, seed=0):
    """Generation: sample ``n_samples`` futures of ``horizon`` events after ``history``.

    Each step draws z ~ Exp(1), decodes the gap with Lambda_theta(dt | h) = z, draws the type
    from p_theta(k | h, dt) and feeds the new event back in. Returns event times and types,
    each (n_samples, horizon). Types are indices into ``history.type_range`` (0, 1, ...), or
    -1 when the model does not know the sequence's types (time only).
    """
    gen = torch.Generator().manual_seed(seed)
    dev = _device(model)
    batch = make_batch([history] * n_samples, dev)
    abs_t, inter, types = batch["abs"], batch["inter"], batch["types"]
    lo = history.type_range.start if history.type_range is not None else 0
    marks = []
    for _ in range(horizon):
        S = abs_t.size(1)
        causal = torch.triu(torch.ones(S, S, device=dev), diagonal=1).bool()
        type_input, head_out, rates = model.encode(abs_t[..., None], inter[..., None], types, causal_mask=causal)
        last = torch.full((n_samples, 1), S - 1, device=dev)
        z = -torch.log(torch.rand(n_samples, 1, generator=gen).clamp(min=1e-12)).to(dev)
        dt = invert_cumulative(model, _gather_head(model, head_out, rates, types, last), z)
        if history.has_types:
            p = torch.softmax(_type_logits(model, type_input, last, dt)[:, 0, history.type_range], -1).cpu()
            k = torch.multinomial(p, 1, generator=gen)
            new_type, mark = (k + lo).to(dev), k[:, 0]
        elif history.type_range is not None:                   # a single known type
            new_type, mark = torch.full((n_samples, 1), lo, device=dev), torch.zeros(n_samples, dtype=torch.long)
        else:                                                  # unknown types: null type, time only
            new_type, mark = torch.zeros(n_samples, 1, dtype=torch.long, device=dev), torch.full((n_samples,), -1)
        abs_t = torch.cat([abs_t, abs_t[:, -1:] + dt], 1)
        inter = torch.cat([inter, dt], 1)
        types = torch.cat([types, new_type], 1)
        marks.append(mark.numpy())
    return abs_t[:, -horizon:].cpu().numpy(), np.stack(marks, 1)
