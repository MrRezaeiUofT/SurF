"""Synthetic event streams with a known ground truth: the data generator of the SurF examples.

Six datasets, each a point process recorded in its own time unit. The first five are used
for pre-training; each is a *family* of processes (every sequence draws its own parameters,
like related datasets from many sources). The sixth is held out (zero-shot).

    dataset    process (parameters drawn per sequence)       types  time unit  role
    ---------  --------------------------------------------  -----  ---------  ---------------------
    bursty     Hawkes, each type triggers the next one         3      x1        train + test
    coupled    2-type Hawkes, self- and cross-excitation       2      x5        train + test
    regular    Weibull renewal, shape 1.3-3.5                  1      x0.2      train + test
    gamma      Gamma renewal, shape 0.6-4                      1      x0.5      train + test
    switching  2-regime Markov renewal (type = regime)         2      x20       train + test
    unseen     Weibull renewal, shape 1.8 (fixed)              1 *    x1        test only (zero-shot)

    * A new dataset's types are not in the model's vocabulary, so they are fed as the null
      type and only event times are predicted (as in the paper's leave-one-out protocol).

Example::

    import surf
    from surf import synthetic

    train = synthetic.simulate(synthetic.N_TRAIN, seed=0, datasets=synthetic.SEEN,
                               unit_jitter=synthetic.UNIT_JITTER)
    test = synthetic.simulate(100, seed=1)
    model = surf.train(surf.build_model("glq", train, num_types=synthetic.NUM_TYPES), train)
    print(synthetic.results_table({"glq": synthetic.evaluate(model, test)}))
"""

from typing import Dict, List

import numpy as np
from scipy import stats

from . import api

_trapezoid = getattr(np, "trapezoid", None) or np.trapz

# =============================================================================
# Processes with known intensity and compensator
# =============================================================================
# Each process runs on its own "native" clock and is observed in a time unit
# ``scale`` (t_observed = scale * t_native). The compensator Lambda is unit-free.

class Hawkes:
    """Multi-type Hawkes process with an exponential kernel: bursts of activity.

    ``a[k, m]`` is the total excitation that one event of type m adds to type k.
    """

    def __init__(self, mu, a, beta, label):
        self.mu, self.a, self.beta, self.label = np.array(mu, float), np.array(a, float), beta, label
        self.n_marks = len(self.mu)
        self.A = self.a.sum(axis=0)              # total excitation caused by one event of type m

    def sample(self, rng, T):
        times, marks, t = [], [], 0.0
        while True:
            tt, mm = np.array(times), np.array(marks, dtype=int)
            lam_bar = self.intensity(tt, mm, np.array([t]), right=True)[0]
            t += rng.exponential(1.0 / lam_bar)
            if t > T:
                return tt, mm
            lam_k = self.mu + (self.a[:, mm] * self.beta * np.exp(-self.beta * (t - tt))).sum(axis=1)
            if rng.uniform() * lam_bar <= lam_k.sum():
                times.append(t)
                marks.append(int(rng.choice(self.n_marks, p=lam_k / lam_k.sum())))

    def intensity(self, times, marks, tq, right=False):
        out = np.empty(len(tq))
        for q, t in enumerate(tq):
            past = (times <= t) if right else (times < t)
            out[q] = self.mu.sum() + (self.A[marks[past]] * self.beta * np.exp(-self.beta * (t - times[past]))).sum()
        return out

    def compensator(self, times, marks, starts, ends):
        out = np.empty(len(starts))
        for i, (u, v) in enumerate(zip(starts, ends)):
            past = times <= u
            decay = np.exp(-self.beta * (u - times[past])) - np.exp(-self.beta * (v - times[past]))
            out[i] = self.mu.sum() * (v - u) + (self.A[marks[past]] * decay).sum()
        return out

    def _next_event(self, times, marks):
        """Exact E[next gap] and P(next type = k), given the history up to each event j."""
        u = np.concatenate([[0.0], np.geomspace(1e-5, 60.0 / self.mu.sum(), 4000)])
        decay = np.exp(-self.beta * u)
        E, prev, gaps, probs = np.zeros(self.n_marks), None, [], []
        for t, m in zip(times, marks):
            E = (E * np.exp(-self.beta * (t - prev)) if prev is not None else E) + self.a[:, m]
            prev = t
            surv = np.exp(-self.mu.sum() * u - E.sum() * (1.0 - decay))
            lam_k = self.mu[:, None] + self.beta * E[:, None] * decay[None]
            gaps.append(_trapezoid(surv, u))
            p = _trapezoid(lam_k * surv[None], u, axis=1)
            probs.append(p / p.sum())
        return np.array(gaps), np.array(probs)

    def mean_next_gap(self, times, marks):
        return self._next_event(times, marks)[0]

    def next_type_probs(self, times, marks):
        return self._next_event(times, marks)[1]


class Renewal:
    """Renewal process: i.i.d. gaps, hazard depends only on the time since the last event."""

    n_marks = 1

    def __init__(self, dist, label):
        self.dist, self.label = dist, label

    def sample(self, rng, T):
        times, t = [], 0.0
        while True:
            t += self.dist.rvs(random_state=rng)
            if t > T:
                return np.array(times), np.zeros(len(times), dtype=int)
            times.append(t)

    def intensity(self, times, marks, tq):
        prev = np.concatenate([[0.0], times])
        age = np.maximum(tq - prev[np.searchsorted(times, tq, side="left")], 1e-12)
        return self.dist.pdf(age) / np.maximum(self.dist.sf(age), 1e-300)

    def compensator(self, times, marks, starts, ends):
        return -self.dist.logsf(ends - starts)

    def mean_next_gap(self, times, marks):
        return np.full(len(times), self.dist.mean())

    def next_type_probs(self, times, marks):
        return np.ones((len(times), 1))


class MarkovSwitching:
    """The type of the last event (its regime) sets the rate until the next event;
    the regime persists with probability ``stay``."""

    label, n_marks = "2-regime Markov renewal", 2

    def __init__(self, rates=(2.0, 0.25), r_init=0.6, stay=0.85):
        self.rates, self.r_init, self.stay = np.array(rates), r_init, stay

    def sample(self, rng, T):
        times, marks, t, m, rate = [], [], 0.0, int(rng.integers(2)), self.r_init
        while True:
            t += rng.exponential(1.0 / rate)
            if t > T:
                return np.array(times), np.array(marks, dtype=int)
            times.append(t)
            marks.append(m)
            rate = self.rates[m]
            m = m if rng.uniform() < self.stay else 1 - m

    def _rate_before(self, times, marks, tq):
        idx = np.searchsorted(times, tq, side="left") - 1
        if len(marks) == 0:
            return np.full(len(tq), self.r_init)
        return np.where(idx >= 0, self.rates[marks[np.maximum(idx, 0)]], self.r_init)

    def intensity(self, times, marks, tq):
        return self._rate_before(times, marks, tq)

    def compensator(self, times, marks, starts, ends):
        return self._rate_before(times, marks, starts + 1e-12) * (ends - starts)

    def mean_next_gap(self, times, marks):
        return 1.0 / self.rates[marks]

    def next_type_probs(self, times, marks):
        p = np.full((len(marks), 2), 1.0 - self.stay)
        p[np.arange(len(marks)), marks] = self.stay
        return p


class Family:
    """A family of processes: every sequence gets its own parameters from ``draw(rng)``,
    like many related datasets recorded by different sources."""

    def __init__(self, label, n_marks, draw):
        self.label, self.n_marks, self._draw = label, n_marks, draw

    def draw(self, rng):
        return self._draw(rng)


class Dataset:
    def __init__(self, name, process, scale, window=40.0, seen=True):
        self.name, self.process, self.scale, self.window, self.seen = name, process, scale, window, seen


def _log_uniform(rng, lo, hi):
    return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))


# Cascade: type A triggers B, B triggers C and C triggers A, so the next type depends on the
# last one and on how soon the next event comes (soon: the triggered type; late: background).
CASCADE = np.array([[0.0, 0.0, 1.0],
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0]])


def cascade_hawkes(rng):
    rho, beta, mu, own = rng.uniform(0.35, 0.8), _log_uniform(rng, 0.7, 3.0), _log_uniform(rng, 0.15, 0.6), \
        rng.uniform(0.0, 0.3)
    return Hawkes(mu * np.array([0.5, 0.25, 0.25]), rho * ((1 - own) * CASCADE + own * np.eye(3)), beta,
                  "Hawkes, A → B → C → A")


def coupled_hawkes(rng):
    rho, beta, mu, cross = rng.uniform(0.3, 0.8), _log_uniform(rng, 0.5, 3.0), _log_uniform(rng, 0.15, 0.6), \
        rng.uniform(0.0, 0.5)
    return Hawkes(mu * np.array([0.6, 0.4]), rho * np.array([[1 - cross, cross], [cross, 1 - cross]]), beta,
                  "2-type Hawkes")


def weibull_renewal(rng):
    k = rng.uniform(1.3, 3.5)
    return Renewal(stats.weibull_min(k), f"Weibull renewal (shape {k:.1f})")


def gamma_renewal(rng):
    k = _log_uniform(rng, 0.6, 4.0)
    return Renewal(stats.gamma(k, scale=1.0 / k), f"Gamma renewal (shape {k:.1f})")


def markov_switching(rng):
    return MarkovSwitching(rates=(_log_uniform(rng, 1.0, 4.0), _log_uniform(rng, 0.1, 0.5)),
                           stay=rng.uniform(0.7, 0.95))


# Pre-training data: five families of processes, each recorded in its own time unit, with
# new parameters for every sequence. The unseen dataset is held out of training: a new
# process (a Weibull renewal of shape 1.8) recorded in a new time unit (x1, five times
# the unit of the "regular" dataset).
DATASETS = [
    Dataset("bursty", Family("Hawkes family, A → B → C → A", 3, cascade_hawkes), scale=1.0),
    Dataset("coupled", Family("2-type Hawkes family", 2, coupled_hawkes), scale=5.0),
    Dataset("regular", Family("Weibull renewal family", 1, weibull_renewal), scale=0.2),
    Dataset("gamma", Family("Gamma renewal family", 1, gamma_renewal), scale=0.5),
    Dataset("switching", Family("2-regime Markov renewal family", 2, markov_switching), scale=20.0),
    Dataset("unseen", Renewal(stats.weibull_min(1.8), "Weibull renewal (shape 1.8)"), scale=1.0, seen=False),
]
SEEN = [d for d in DATASETS if d.seen]
BY_NAME = {d.name: d for d in DATASETS}

# Training regime of the examples: sequences per seen dataset and the spread (in decades) of
# each training sequence's time unit (epochs and learning rate are surf.train's defaults).
N_TRAIN, UNIT_JITTER = 500, 1.0
# Test metrics score the events after the first CONTEXT events of each sequence.
CONTEXT = 5

# Global type vocabulary over the training datasets. Id 0 is reserved (BOS / padding /
# null type, as in surf/data.py); the unseen dataset is fed with null types only.
TYPE_OFFSET = {}
_next = 1
for _d in SEEN:
    TYPE_OFFSET[_d.name] = _next
    _next += _d.process.n_marks
NUM_TYPES = _next
TYPE_NAMES = "ABC"                       # display names of a dataset's types 0, 1, 2


class Sequence(api.Sequence):
    """One simulated sequence in observed units, with ground-truth helpers.

    ``marks`` are the dataset's own types (0, 1, ...); ``type_ids`` are the model's ids."""

    def __init__(self, dataset: Dataset, times_native, marks, T_native, scale=None, process=None):
        self.dataset, self.process = dataset, (process or dataset.process)
        self.scale = dataset.scale if scale is None else scale
        self.times_native, self.marks, self.T_native = np.asarray(times_native), np.asarray(marks), T_native
        if dataset.seen:
            lo = TYPE_OFFSET[dataset.name]
            type_ids, type_range = self.marks + lo, slice(lo, lo + self.process.n_marks)
        else:
            type_ids, type_range = np.zeros_like(self.marks), None
        super().__init__(self.times_native * self.scale, type_ids, T_native * self.scale, type_range)

    def true_rescaled_gaps(self):
        starts = np.concatenate([[0.0], self.times_native[:-1]])
        return self.process.compensator(self.times_native, self.marks, starts, self.times_native)

    def true_mean_next_gap(self):
        return self.process.mean_next_gap(self.times_native, self.marks) * self.scale

    def true_next_type_probs(self):
        return self.process.next_type_probs(self.times_native, self.marks)

    def true_intensity(self, t):
        """lambda*(t) in observed units."""
        return self.process.intensity(self.times_native, self.marks, np.asarray(t) / self.scale) / self.scale

    def prefix(self, n):
        return Sequence(self.dataset, self.times_native[:n], self.marks[:n], self.times_native[n - 1], self.scale,
                        self.process)

    def extend(self, dt, mark):
        """A copy with one more event ``dt`` (observed units) after the last one."""
        tn = np.append(self.times_native, self.times_native[-1] + dt / self.scale)
        return Sequence(self.dataset, tn, np.append(self.marks, mark), tn[-1], self.scale, self.process)


def simulate(n_per_dataset: int, seed: int, datasets=None, unit_jitter=0.0, min_len=8,
             max_len=120) -> List[Sequence]:
    """Sample sequences; ``unit_jitter`` > 0 records each one in a random unit within
    10**(+-unit_jitter) of its dataset's unit."""
    rng = np.random.default_rng(seed)
    out = []
    for ds in datasets or DATASETS:
        made = 0
        while made < n_per_dataset:
            proc = ds.process.draw(rng) if isinstance(ds.process, Family) else ds.process
            times, marks = proc.sample(rng, ds.window)
            if len(times) < min_len:
                continue
            T = ds.window
            if len(times) > max_len:
                times, marks, T = times[:max_len], marks[:max_len], times[max_len - 1]
            scale = ds.scale * 10 ** rng.uniform(-unit_jitter, unit_jitter) if unit_jitter else None
            out.append(Sequence(ds, times, marks, T, scale, proc))
            made += 1
    return out

# =============================================================================
# Evaluation against the true process
# =============================================================================

def evaluate(model, test: List[Sequence], context=CONTEXT) -> Dict[str, Dict[str, float]]:
    """D, next-event RMSE and type accuracy per dataset, for SurF and for the true process.

    Only the events after the first ``context`` events of each sequence are scored: the
    model reads those first to pick up the sequence's time unit, as a forecaster would.
    """
    results = {}
    for ds in DATASETS:
        seqs = [s for s in test if s.dataset is ds]
        if not seqs:
            continue
        z = np.concatenate([x[context:] for x in api.encode(model, seqs)])
        z_true = np.concatenate([s.true_rescaled_gaps()[context:] for s in seqs])
        gaps, probs = api.predict_next(model, seqs)            # gaps[i][j - 1]: next gap after j events
        pred = np.concatenate([g[context - 1:] for g in gaps])
        target = np.concatenate([s.gaps[context:] for s in seqs])
        oracle = np.concatenate([s.true_mean_next_gap()[context - 1:len(s) - 1] for s in seqs])
        r = {
            "seen_in_training": ds.seen,
            "time_unit": ds.scale,
            "n_types": ds.process.n_marks,
            "ks_D_surf": float(stats.kstest(z, "expon").statistic),
            "ks_D_true_process": float(stats.kstest(z_true, "expon").statistic),
            "rmse_surf": float(np.sqrt(np.mean((pred - target) ** 2))),
            "rmse_true_process": float(np.sqrt(np.mean((oracle - target) ** 2))),
            "type_acc_surf": None,
            "type_acc_true_process": None,
        }
        if seqs[0].has_types:
            y = np.concatenate([s.marks[context:] for s in seqs])
            r["type_acc_surf"] = float(np.mean(np.concatenate([p[context - 1:] for p in probs]).argmax(1) == y))
            r["type_acc_true_process"] = float(np.mean(np.concatenate(
                [s.true_next_type_probs()[context - 1:len(s) - 1] for s in seqs]).argmax(1) == y))
        results[ds.name] = r
    return results


def results_table(metrics: Dict[str, Dict[str, Dict]]) -> str:
    """Plain-text table of ``{variant: evaluate(...)}``, with the true process as a last row."""
    names = list(next(iter(metrics.values())).keys())
    lines = ["D (KS distance from Exp(1), lower is better)",
             "next-event time RMSE (lower is better)",
             "next-event type accuracy % (higher is better)"]
    keys = [("ks_D_surf", "ks_D_true_process", "{:.3f}"),
            ("rmse_surf", "rmse_true_process", "{:.4g}"),
            ("type_acc_surf", "type_acc_true_process", "{:.1f}")]
    out = []
    for title, (k_surf, k_true, fmt) in zip(lines, keys):
        out.append(title)
        out.append(f"  {'':12s}" + "".join(f"{n + ('*' if not m['seen_in_training'] else ''):>12s}"
                                           for n, m in next(iter(metrics.values())).items()))
        rows = [(f"SurF-{v.upper()}", {n: m[n][k_surf] for n in names}) for v, m in metrics.items()]
        rows.append(("true process", {n: next(iter(metrics.values()))[n][k_true] for n in names}))
        for label, vals in rows:
            cells = []
            for n in names:
                v = vals[n]
                cells.append("–" if v is None else fmt.format(100 * v if k_surf.startswith("type") else v))
            out.append(f"  {label:12s}" + "".join(f"{c:>12s}" for c in cells))
        out.append("")
    out.append("* unseen: never in training (zero-shot); its types are unknown to the model, so time only.")
    return "\n".join(out)
