#!/usr/bin/env python
"""Render the README animation (assets/surf_overview.gif) from the synthetic-data SurF model.

Three short animated scenes (about 17 frames per second), all drawn from the SurF-GLQ model
trained by examples/synthetic_example.py (it is trained first if no checkpoint exists).
Data time has one lane per event type:

  1. Encoding    z = Lambda_theta(t): events of every type land on one unit-free noise axis,
                 where the gaps are Exp(1); each z keeps its type.
  2. Generation  multi-dimensional event streams, autoregressively: draw z ~ Exp(1),
                 Lambda_theta^{-1} gives the time of the next event, p_theta(type | h, dt) picks
                 its lane, and the new event conditions the next step.
  3. Zero-shot   in-context learning and forecasting: the same model on a dataset it has never
                 seen (a new process in a new time unit, fed as times only), with no retraining.

Uses the surf package (pip install -e . in the repository root).

    python examples/make_readme_gif.py [--ckpt examples/outputs/surf_glq.pt]
    python examples/make_readme_gif.py --split docs/static/img    # also one GIF per scene (project page)
"""

import argparse
import os

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402
from PIL import Image  # noqa: E402

import surf  # noqa: E402
from surf import plotting, synthetic  # noqa: E402

EXAMPLES = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(EXAMPLES)

INK, GOLD, GREY, MUTED = "#2b2d42", "#f4a72a", "#b8bcc6", "#555b6e"
CDF_COLOR, UNSEEN = plotting.HEAD_COLORS["glq"], "#8e5ccf"
N_CONTEXT = 16
LANE_Y = (1.2, 1.7, 2.2)               # data-time lanes for types A, B, C (an unknown type uses the first)
LANE_TOP = 2.2 + 0.34
# Draws shown on screen: fixed quantiles of Exp(1) for the noise z and fixed uniforms for the
# type (inverse-CDF sampling), so the frames are reproducible and the new events are easy to
# tell apart. Any z ~ Exp(1) and any uniform are handled the same way.
Z_SHOW = [float(-np.log(1 - q)) for q in (0.5, 0.8, 0.65)]
U_SHOW = [0.5, 0.3, 0.7]
ZERO_SHOT_Z = [float(-np.log(1 - q)) for q in (0.5, 0.85)]
FRAME = 60                              # milliseconds per animation frame


def ease(u):
    """Smooth start and stop for a motion that runs from u = 0 to u = 1."""
    return 0.5 - 0.5 * np.cos(np.pi * np.clip(u, 0.0, 1.0))


def tween(seconds):
    """Eased progress values, one per frame, for a motion lasting ``seconds``."""
    n = max(2, int(round(seconds * 1000 / FRAME)))
    return [float(ease((i + 1) / n)) for i in range(n)]


def draw_type(p, u):
    """Inverse-CDF draw of a type from probabilities ``p`` with the uniform ``u``."""
    return int(min(np.searchsorted(np.cumsum(p), u), len(p) - 1))


# ----------------------------------------------------------------------------- model helpers

def load_model(ckpt):
    train = synthetic.simulate(synthetic.N_TRAIN, seed=0, datasets=synthetic.SEEN, unit_jitter=synthetic.UNIT_JITTER)
    model = surf.build_model("glq", train, num_types=synthetic.NUM_TYPES)
    if os.path.exists(ckpt):
        model.load_state_dict(torch.load(ckpt, map_location="cpu")["state_dict"])
    else:
        print(f"No checkpoint at {ckpt}; training SurF-GLQ first ...")
        surf.train(model, train, seed=0)
        os.makedirs(os.path.dirname(ckpt), exist_ok=True)
        torch.save({"state_dict": model.state_dict(), "variant": "glq"}, ckpt)
    return model.eval()


def next_gap_cdf(model, seq, grid):
    """CDF of the next gap after the last event of ``seq``: 1 - exp(-Lambda_theta(dt | h))."""
    return 1.0 - np.exp(-surf.cumulative_intensity(model, seq, grid))


def kinds(seq):
    """Type index per event, or -1 when the model does not know the dataset's types."""
    return np.asarray(seq.marks) if seq.has_types else np.full(len(seq), -1)


# ----------------------------------------------------------------------------- drawing

class Canvas:
    def __init__(self, dpi):
        self.fig = plt.figure(figsize=(10.0, 6.0), dpi=dpi)
        self.ax = self.fig.add_axes([0.02, 0.02, 0.64, 0.82])
        self.cdf = self.fig.add_axes([0.73, 0.12, 0.25, 0.62])
        self.fig.patches.append(FancyBboxPatch((0.02, 0.865), 0.96, 0.12,
                                               boxstyle="round,pad=0.005,rounding_size=0.03",
                                               transform=self.fig.transFigure, fc="#eef1f8", ec="none", zorder=-1))
        self.frames = []                                   # (image, milliseconds)
        self.typed = True

    def clear(self, title, subtitle, typed, scale):
        fig, ax = self.fig, self.ax
        self.typed = typed
        for t in list(fig.texts):
            t.remove()
        fig.text(0.04, 0.947, title, fontsize=17, weight="bold", color=INK, va="center")
        fig.text(0.04, 0.897, subtitle, fontsize=12, color=MUTED, va="center")
        ax.clear()
        ax.set_xlim(-0.1, 1.07)
        ax.set_ylim(-0.62, 2.8)
        ax.axis("off")
        lanes = range(3) if typed else [-1]
        for k in lanes:
            y = LANE_Y[max(k, 0)]
            ax.add_patch(FancyBboxPatch((-0.02, y - 0.1), 1.07, 0.44, boxstyle="round,pad=0,rounding_size=0.04",
                                        fc="#f7f7fa", ec="none", zorder=0))
            ax.annotate("", xy=(1.04, y), xytext=(0.0, y),
                        arrowprops=dict(arrowstyle="-|>", lw=1.6, color=INK, mutation_scale=12), zorder=1)
            if k >= 0:
                ax.scatter([-0.065], [y + 0.06], s=120, marker=plotting.TYPE_MARKERS[k], c=plotting.TYPE_COLORS[k],
                           edgecolors=INK, linewidths=1.0, zorder=3)
                ax.text(-0.035, y + 0.06, synthetic.TYPE_NAMES[k], fontsize=13, weight="bold", color=INK, va="center")
        top = LANE_TOP if typed else LANE_Y[0] + 0.34
        header = (f"data time  t   ·   time unit x{scale:g}" if typed
                  else "data time  t   ·   types unknown, a new time unit")
        ax.text(1.04, top + 0.1, header, fontsize=11, color=INK, ha="right", va="center")
        ax.add_patch(FancyBboxPatch((-0.02, -0.13), 1.07, 0.26, boxstyle="round,pad=0,rounding_size=0.06",
                                    fc="#f7f7fa", ec="none", zorder=0))
        ax.annotate("", xy=(1.04, 0), xytext=(0.0, 0),
                    arrowprops=dict(arrowstyle="-|>", lw=2.2, color=INK, mutation_scale=16), zorder=1)
        ax.text(0.0, -0.27, r"noise  $z=\Lambda_\theta(t)$:  one unit-free axis for all event types", fontsize=11.5,
                color=INK, va="center")
        ax.text(1.04, -0.45, "no unit", fontsize=10, color=MUTED, ha="right", va="center")

    def lane_y(self, k):
        return LANE_Y[k] if (self.typed and k >= 0) else LANE_Y[0]

    def _points(self, x, y, ks, size, edge, lw, zorder):
        for xi, yi, k in zip(np.atleast_1d(x), np.atleast_1d(y), np.atleast_1d(ks)):
            color = plotting.TYPE_COLORS[k] if k >= 0 else UNSEEN
            marker = plotting.TYPE_MARKERS[k] if k >= 0 else "o"
            self.ax.scatter([xi], [yi], s=size, c=color, marker=marker, edgecolors=edge, linewidths=lw, zorder=zorder)

    def events(self, x_t, x_z, ks, links=True, size=105, edge=INK, lw=1.2, zorder=4, on_noise=True):
        ys = [self.lane_y(k) for k in np.atleast_1d(ks)]
        if links:
            for a, b, y in zip(np.atleast_1d(x_t), np.atleast_1d(x_z), ys):
                self.ax.plot([a, b], [y - 0.07, 0.07], color=GREY, lw=1.0, zorder=2)
        self._points(x_t, ys, ks, size, edge, lw, zorder)
        if on_noise:
            self._points(x_z, np.zeros(len(ys)), ks, size, edge, lw, zorder)

    def falling(self, x_t, x_z, k, frac, size=105, edge=INK, lw=1.2, zorder=4):
        """An event in its lane whose noise value slides down its link to the noise axis:
        ``frac`` = 0 at the lane, 1 on the noise axis."""
        y = self.lane_y(k)
        if frac > 0:
            xm, ym = x_t + (x_z - x_t) * frac, (y - 0.07) * (1 - frac) + 0.07 * frac
            self.ax.plot([x_t, xm], [y - 0.07, ym], color=GREY, lw=1.0, zorder=2)
            self._points([xm], [ym - 0.07 * frac], [k], size, edge, lw, zorder)
        self._points([x_t], [y], [k], size, edge, lw, zorder)

    def cursor(self, x):
        """Thin line marking the current data time during a sweep."""
        self.ax.plot([x, x], [LANE_Y[0] - 0.1, (LANE_TOP if self.typed else LANE_Y[0] + 0.3)], color=GOLD,
                     lw=1.4, alpha=0.7, zorder=2)

    def rising(self, x_from, x_to, frac):
        """A gold arrow from the noise axis up to data time, drawn ``frac`` of the way."""
        if frac <= 0:
            return
        x = x_from + (x_to - x_from) * frac
        y = 0.12 + (LANE_Y[0] - 0.12 - 0.12) * frac
        self.ax.annotate("", xy=(x, y), xytext=(x_from, 0.12),
                         arrowprops=dict(arrowstyle="-|>", lw=2.4, color=GOLD), zorder=5)

    def star(self, x, y, size=230):
        self.ax.scatter([x], [y], s=size, c=GOLD, edgecolors=INK, linewidths=1.3, marker="*", zorder=7)

    def intensity(self, x, lam, probs, lam_max):
        """Per-lane intensity lambda_theta(t) p_theta(type | h, t) (square-root scale);
        a single lane with lambda_theta(t) when the types are unknown."""
        def height(v):
            return 0.3 * np.clip(np.sqrt(np.maximum(v, 0) / lam_max), 0, 1.15)
        if probs is None:
            y = LANE_Y[0] + 0.03
            self.ax.fill_between(x, y, y + height(lam), color=UNSEEN, alpha=0.35, lw=0, zorder=1)
            self.ax.plot(x, y + height(lam), color=UNSEEN, lw=1.3, zorder=1)
            return
        for k in range(probs.shape[1]):
            y = LANE_Y[k] + 0.03
            h = height(lam * probs[:, k])
            self.ax.fill_between(x, y, y + h, color=plotting.TYPE_COLORS[k], alpha=0.4, lw=0, zorder=1)
            self.ax.plot(x, y + h, color=plotting.TYPE_COLORS[k], lw=1.3, zorder=1)

    def type_bar(self, x, probs, label, y=2.5, width=0.22, height=0.1):
        """A small stacked bar of type probabilities above the lanes at data-time position ``x``."""
        ax = self.ax
        left = float(np.clip(x - width / 2, 0.0, 1.04 - width))
        ax.add_patch(FancyBboxPatch((left - 0.008, y - 0.02), width + 0.016, height + 0.04,
                                    boxstyle="round,pad=0,rounding_size=0.02", fc="white", ec=INK, lw=1, zorder=8))
        cum = left
        for k, p in enumerate(probs):
            ax.add_patch(Rectangle((cum, y), width * p, height, fc=plotting.TYPE_COLORS[k], ec="white", lw=0.8, zorder=9))
            if p > 0.15:
                ax.text(cum + width * p / 2, y + height / 2, synthetic.TYPE_NAMES[k], ha="center", va="center",
                        fontsize=9.5, color="white", weight="bold", zorder=10)
            cum += width * p
        ax.text(left + width / 2, y + height + 0.045, label, ha="center", va="bottom", fontsize=10.5, color=INK,
                zorder=10, bbox=dict(fc="white", ec="none", pad=0.5))

    def time_line(self, x, alpha=1.0):
        """Gold dashed line across the lanes: the time is known, the lane (type) is not yet."""
        self.ax.plot([x, x], [LANE_Y[0] - 0.08, (LANE_TOP if self.typed else LANE_Y[0] + 0.3)], color=GOLD,
                     lw=2, ls="--", alpha=alpha, zorder=3)

    def gap_cdf(self, z, color, d=None):
        ax = self.cdf
        ax.clear()
        zz = np.linspace(0, 4.5, 200)
        ax.plot(zz, 1 - np.exp(-zz), "--", color=INK, lw=2.2, label="Exp(1)")
        if len(z):
            zs = np.sort(z)
            ax.step(zs, np.arange(1, len(zs) + 1) / len(zs), where="post", color=color, lw=3, label="rescaled gaps")
        ax.set_xlim(0, 4.5)
        ax.set_ylim(0, 1.03)
        ax.set_title("gap CDF (all types)", fontsize=12.5, color=INK, weight="bold")
        ax.set_xlabel("rescaled gap z", fontsize=11)
        ax.legend(fontsize=9.5, loc="lower right", frameon=False)
        if d is not None:
            ax.text(0.96, 0.42, f"D = {d:.3f}", transform=ax.transAxes, ha="right", fontsize=13, color=color,
                    weight="bold")
        self._style(ax)

    def next_cdf(self, grid, F, color, samples=(), mean=None, true=None, partial=None):
        """Next-gap CDF with the inverse-CDF path of each sample; ``partial`` = (dt, frac)
        draws one more path ``frac`` of the way (across to the curve, then down to dt)."""
        ax = self.cdf
        ax.clear()
        ax.plot(grid, F, color=color, lw=3)
        for dt in samples:
            u = np.interp(dt, grid, F)
            ax.plot([0, dt], [u, u], color=GOLD, lw=1.2, alpha=0.85)
            ax.plot([dt, dt], [0, u], color=GOLD, lw=1.2, alpha=0.85)
            ax.scatter([dt], [u], s=35, c=GOLD, edgecolors=INK, linewidths=0.8, zorder=5)
        if partial is not None:
            dt, frac = partial
            u = np.interp(dt, grid, F)
            ax.plot([0, dt * min(1.0, 2 * frac)], [u, u], color=GOLD, lw=1.6)
            if frac > 0.5:
                ax.plot([dt, dt], [u, u * (1 - min(1.0, 2 * frac - 1))], color=GOLD, lw=1.6)
                ax.scatter([dt], [u], s=35, c=GOLD, edgecolors=INK, linewidths=0.8, zorder=5)
        if mean is not None:
            ax.axvline(mean, color=INK, lw=2.2)
            ax.text(mean, 1.0, " mean", fontsize=10, color=INK, va="top")
        if true is not None:
            ax.axvline(true, color=INK, lw=1.6, ls=":")
            ax.text(true, 0.08, " true", fontsize=10, color=INK)
        ax.set_xlim(0, grid[-1])
        ax.set_ylim(0, 1.03)
        ax.set_title(r"next-gap CDF  $1-e^{-\Lambda_\theta(\Delta t\mid h)}$", fontsize=12, color=INK, weight="bold")
        ax.set_xlabel("Δt", fontsize=11)
        self._style(ax)

    @staticmethod
    def _style(ax):
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_linewidth(1.6)
            ax.spines[s].set_color(INK)
        ax.tick_params(labelsize=9, colors=INK)

    def snap(self, ms):
        self.fig.canvas.draw()
        img = Image.fromarray(np.asarray(self.fig.canvas.buffer_rgba())[..., :3].copy())
        self.frames.append((img, int(ms)))


# ----------------------------------------------------------------------------- scenes

def scene_encode(cv, model, seq, pooled_z, d, title, subtitles, color, sweep_s=5.0, drop_s=0.6):
    """A cursor sweeps data time: the intensities grow, each event appears in its lane and its
    noise value slides down onto the noise axis; the gap CDF fills in."""
    z_cum = np.cumsum(surf.encode(model, [seq])[0])
    t_end, z_end = seq.times[-1] * 1.04, z_cum[-1] * 1.04
    x_t, x_z = seq.times / t_end, z_cum / z_end
    tl, lam, probs = surf.intensity_path(model, seq)
    lam_max = np.quantile(lam, 0.98)
    ks, typed = kinds(seq), seq.has_types
    appear = x_t / x_t[-1] * sweep_s                       # when the cursor reaches each event

    def frame(t_sec, subtitle, show_d=False):
        cv.clear(title, subtitle, typed, seq.scale)
        c = x_t[-1] * min(1.0, t_sec / sweep_s)
        m = tl / t_end <= c
        if m.sum() > 1:
            cv.intensity(tl[m] / t_end, lam[m], None if probs is None else probs[m], lam_max)
        if t_sec < sweep_s:
            cv.cursor(c)
        for i in np.flatnonzero(appear <= t_sec + 1e-9):
            cv.falling(x_t[i], x_z[i], ks[i], float(ease((t_sec - appear[i]) / drop_s)))
        n = int(len(pooled_z) * min(1.0, t_sec / (sweep_s + drop_s)))
        cv.gap_cdf(pooled_z[:n] if n > 1 else [], color, d if show_d else None)

    frame(0.0, subtitles[0])
    cv.snap(1400)
    for f in range(int((sweep_s + drop_s) * 1000 / FRAME)):
        frame((f + 1) * FRAME / 1000, subtitles[0])
        cv.snap(FRAME)
    frame(sweep_s + drop_s, subtitles[1], show_d=True)
    cv.snap(3400)


def scene_generate(cv, model, seq, title, subtitle, color, zs, n_show=6):
    """Zoom on the last ``n_show`` events; each new event is a draw z ~ Exp(1) on the noise
    axis mapped back to data time, given a type (lane), and fed back into the history."""
    typed = seq.has_types
    z_cum = np.cumsum(surf.encode(model, [seq])[0])
    states, new_dt, new_k, new_p = [seq], [], [], []
    for j, z in enumerate(zs):                              # repeated decoding
        cur = states[-1]
        dt = float(surf.decode(model, cur, z)[0])
        p = surf.next_type_probs(model, cur, dt)[0] if typed else None
        k = draw_type(p, U_SHOW[j % len(U_SHOW)]) if typed else 0
        states.append(cur.extend(dt, k))
        new_dt.append(dt)
        new_k.append(k if typed else -1)
        new_p.append(p)
    n_obs, full = len(seq), states[-1]
    k0 = n_obs - n_show
    t0, z0 = seq.times[k0], z_cum[k0]
    new_t = full.times[n_obs:]
    new_z = z_cum[-1] + np.cumsum(zs)
    t1 = t0 + (new_t[-1] - t0) * 1.08
    zz1 = z0 + (new_z[-1] - z0) * 1.06
    x_t, x_z = (seq.times[k0:] - t0) / (t1 - t0), (z_cum[k0:] - z0) / (zz1 - z0)
    g_t, g_z = (new_t - t0) / (t1 - t0), (new_z - z0) / (zz1 - z0)
    prev_z = np.concatenate([[x_z[-1]], g_z[:-1]])
    ks = kinds(seq)[k0:]
    paths = [surf.intensity_path(model, st) for st in states]   # paths[j + 1] runs up to new event j
    lam_max = np.quantile(paths[-1][1], 0.98)
    cdfs = []
    for j, cur in enumerate(states[:-1]):
        grid = np.linspace(0, 1.3 * max(float(surf.decode(model, cur, 3.0)[0]), new_dt[j]), 200)
        cdfs.append((grid, next_gap_cdf(model, cur, grid)))

    def base(path_index, until=None):
        cv.clear(title, subtitle, typed, seq.scale)
        tl, lam, probs = paths[path_index]
        keep = (tl >= t0) & (tl <= (np.inf if until is None else until))
        cv.intensity((tl[keep] - t0) / (t1 - t0), lam[keep], None if probs is None else probs[keep], lam_max)
        cv.events(x_t, x_z, ks)

    base(0)
    cv.next_cdf(*cdfs[0], color)
    cv.snap(1000)
    top = (LANE_TOP if typed else LANE_Y[0] + 0.3) - 0.05
    for j in range(len(zs)):
        grid, F = cdfs[j]
        t_prev = states[j].times[-1]

        def done():
            if j:
                cv.events(g_t[:j], g_z[:j], new_k[:j], size=150, edge=GOLD, lw=2.4, zorder=6)

        for u in tween(0.6):                                 # draw z: slide along the noise axis
            base(j)
            done()
            cv.star(prev_z[j] + (g_z[j] - prev_z[j]) * u, 0)
            cv.next_cdf(grid, F, color)
            cv.snap(FRAME)
        for u in tween(0.8):                                 # map it to data time; the intensity runs on
            base(j + 1, until=t_prev + (new_t[j] - t_prev) * u)
            done()
            cv.star(g_z[j], 0)
            cv.rising(g_z[j], g_t[j], u)
            cv.next_cdf(grid, F, color, partial=(new_dt[j], u))
            cv.snap(FRAME)
        for u in tween(0.5 if typed else 0.3):               # the type picks the lane
            base(j + 1)
            done()
            cv.rising(g_z[j], g_t[j], 1.0)
            cv.time_line(g_t[j], alpha=0.35)
            y = top + (cv.lane_y(new_k[j]) - top) * u
            cv._points([g_t[j]], [y], [new_k[j]], 170, GOLD, 2.6, 7)
            cv._points([g_z[j]], [0], [new_k[j]], 170, GOLD, 2.6, 7)
            if typed:
                cv.type_bar(g_t[j], new_p[j], "pθ(type | h, Δt)")
            cv.next_cdf(grid, F, color, samples=[new_dt[j]])
            cv.snap(FRAME)
        cv.snap(800)
    base(len(zs))
    cv.events(g_t, g_z, new_k, size=150, edge=GOLD, lw=2.4, zorder=6)
    cv.snap(2400)


def build(model, out, dpi, seed, split_dir=None):
    from scipy import stats

    test = synthetic.simulate(100, seed=seed + 1)
    pick = {d.name: [s for s in test if s.dataset is d and len(s) >= N_CONTEXT + 8][0] for d in synthetic.DATASETS}
    pooled = {d.name: np.concatenate([x[synthetic.CONTEXT:] for x in surf.encode(model, [s for s in test
                                                                                    if s.dataset is d])])
              for d in synthetic.DATASETS}
    D = {k: float(stats.kstest(v, "expon").statistic) for k, v in pooled.items()}
    bursty, unseen = pick["bursty"], pick["unseen"].prefix(N_CONTEXT)
    cv = Canvas(dpi)
    cuts = {}                                               # scene name -> (first frame, end frame)

    def mark(name, start):
        cuts[name] = (start, len(cv.frames))
        return len(cv.frames)

    start = 0
    scene_encode(cv, model, bursty.prefix(N_CONTEXT), pooled["bursty"], D["bursty"],
                 "Encoding (noising): events → Exp(1) noise",
                 ("The shaded curve in each row: how likely an event of that type is at each moment.",
                  "Events of every type land on one noise axis, keeping their type; the gaps are Exp(1)."),
                 CDF_COLOR)
    start = mark("encoding", start)
    scene_generate(cv, model, bursty.prefix(N_CONTEXT), "Generation: multi-dimensional event streams, autoregressively",
                   "Each step: draw z ~ Exp(1), map it to a time, draw its type; the new event (gold) conditions the next.",
                   CDF_COLOR, Z_SHOW)
    start = mark("generation", start)
    scene_encode(cv, model, unseen, pooled["unseen"], D["unseen"], "Zero-shot in-context learning & forecasting",
                 ("A dataset the model never saw: a new process in a new time unit, fed as times only.",
                  "Same Λθ, same Exp(1) target: its rescaled gaps are still Exp(1)."), UNSEEN)
    scene_generate(cv, model, unseen, "Zero-shot in-context learning & forecasting",
                   "In context: it reads the observed events, then forecasts the future (no retraining).", UNSEEN,
                   ZERO_SHOT_Z, n_show=8)
    mark("zeroshot", start)
    plt.close(cv.fig)

    frames, durations = [f for f, _ in cv.frames], [ms for _, ms in cv.frames]
    w, h = frames[0].size
    picks = np.linspace(0, len(frames) - 1, 12).astype(int)
    sheet = Image.new("RGB", (w, len(picks) * h))           # one palette shared by all scenes
    for i, k in enumerate(picks):
        sheet.paste(frames[k], (0, i * h))
    palette = sheet.quantize(colors=160, method=Image.Quantize.MEDIANCUT)
    pal = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]

    def save(path, idx):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        pal[idx[0]].save(path, save_all=True, append_images=[pal[i] for i in idx[1:]],
                         duration=[durations[i] for i in idx], loop=0, optimize=True, disposal=1)
        print(f"Saved {path}: {len(idx)} frames, {sum(durations[i] for i in idx) / 1000:.1f} s, {w}x{h} px, "
              f"{os.path.getsize(path) / 1e6:.2f} MB")

    save(out, list(range(len(frames))))
    if split_dir:
        for name, (a, b) in cuts.items():
            save(os.path.join(split_dir, f"scene_{name}.gif"), list(range(a, b)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default=os.path.join(os.path.join(EXAMPLES, "outputs"), "surf_glq.pt"))
    ap.add_argument("--out", default=os.path.join(REPO_ROOT, "assets", "surf_overview.gif"))
    ap.add_argument("--dpi", type=int, default=80)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split", default=None, metavar="DIR",
                    help="also save each scene as its own GIF in DIR (used by the project page in docs/)")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    build(load_model(args.ckpt), args.out, args.dpi, args.seed, args.split)


if __name__ == "__main__":
    main()
