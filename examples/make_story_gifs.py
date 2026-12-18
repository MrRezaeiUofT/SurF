#!/usr/bin/env python
"""Render the four story GIFs at the top of the project page (docs/static/img/).

  story_data.gif        event data: insurance claims, stock trades and neural spikes, first as
                        plain time stamps, then with event types, then the forecasting question
  story_challenges.gif  what makes these streams hard to forecast: irregular times, very
                        different time scales, many interacting event types, and no zero-shot
                        forecasting for a new dataset
  story_naive.gif       why a plain Transformer falls short: token positions count events, raw gaps
                        carry each dataset's unit, and held-out results from the paper
  story_surf.gif        what SurF does about each of these

These are illustrations. The processes are simulated and rescaled with their exact intensities,
so the script needs only numpy, matplotlib and Pillow (no trained model). The bar chart in
story_naive.gif shows the leave-one-out results reported in the paper. The clips that use the
trained model come from examples/make_readme_gif.py.

    python examples/make_story_gifs.py [--out docs/static/img]
"""

import argparse
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402
from PIL import Image  # noqa: E402

EXAMPLES = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(EXAMPLES)

INK, GOLD, GREY, MUTED, FAINT = "#2b2d42", "#f4a72a", "#b8bcc6", "#555b6e", "#9a9fae"
TEAL, UNSEEN, BAD = "#2a9d8f", "#8e5ccf", "#c44536"
BG, LANE_BG, HEAD_BG, SIDE_BG = "#fcfcfc", "#f3f4f7", "#eef1f8", "#f4f5f9"
TYPE_COLORS = ("#d1495b", "#2e86ab", "#59a14f")
TYPE_MARKERS = ("o", "s", "^")
FRAME = 60                                   # milliseconds per animation frame


def ease(u):
    """Smooth start and stop for a motion that runs from u = 0 to u = 1."""
    return float(0.5 - 0.5 * np.cos(np.pi * np.clip(u, 0.0, 1.0)))


def steps(seconds):
    """Linear progress values in (0, 1], one per frame, for a motion lasting ``seconds``."""
    n = max(2, int(round(seconds * 1000 / FRAME)))
    return [(i + 1) / n for i in range(n)]


def mix(a, b, u):
    a, b = np.array(to_rgb(a)), np.array(to_rgb(b))
    return tuple(a + (b - a) * float(np.clip(u, 0.0, 1.0)))


def pop(age, grow=0.3):
    """Size factor of a marker that appeared ``age`` seconds ago: grows with a small overshoot."""
    g = float(np.clip(age / grow, 0.0, 1.0))
    return g * (1 + 0.45 * np.sin(np.pi * g))


# ----------------------------------------------------------------------------- processes

def hawkes(rng, mu, alpha, beta, T):
    """Multivariate Hawkes process with exponential kernels on [0, T], simulated through its
    cluster representation. ``alpha[k, m]`` is the expected number of type-k events triggered
    by one type-m event. Returns times, types and the index of each event's parent (-1 for a
    background event)."""
    mu, alpha = np.asarray(mu, float), np.asarray(alpha, float)
    ev = [[t, k, -1] for k in range(len(mu)) for t in rng.uniform(0, T, rng.poisson(mu[k] * T))]
    i = 0
    while i < len(ev):
        t, m, _ = ev[i]
        for k in range(len(mu)):
            for _ in range(rng.poisson(alpha[k, m])):
                tc = t + rng.exponential(1 / beta)
                if tc < T:
                    ev.append([tc, k, i])
        i += 1
    order = np.argsort([e[0] for e in ev], kind="stable")
    rank = np.empty(len(ev), int)
    rank[order] = np.arange(len(ev))
    times = np.array([ev[j][0] for j in order])
    types = np.array([ev[j][1] for j in order], int)
    parents = np.array([rank[ev[j][2]] if ev[j][2] >= 0 else -1 for j in order], int)
    return times, types, parents


def hawkes_Lambda(times, types, mu, alpha, beta):
    """Cumulative intensity of all types together, Lambda(t) = int_0^t sum_k lambda_k(s) ds."""
    w = np.asarray(alpha, float).sum(axis=0)[np.asarray(types, int)]

    def Lam(t):
        t = np.atleast_1d(np.asarray(t, float))
        out = np.sum(mu) * t
        for tj, wj in zip(times, w):
            out = out + np.where(t > tj, wj * (1 - np.exp(-beta * (t - tj))), 0.0)
        return out
    return Lam


def weibull_neurons(rng, scales, shape, T):
    """Independent Weibull renewal spike trains, one per neuron (the type)."""
    times, types = [], []
    for n, s in enumerate(scales):
        t = 0.0
        while True:
            t += s * rng.weibull(shape)
            if t >= T:
                break
            times.append(t)
            types.append(n)
    order = np.argsort(times)
    return np.array(times)[order], np.array(types, int)[order]


def weibull_Lambda(times, types, scales, shape):
    def Lam(t):
        t = np.atleast_1d(np.asarray(t, float))
        out = np.zeros_like(t)
        for n, s in enumerate(scales):
            tn = np.concatenate([[0.0], times[types == n]])
            done = np.concatenate([[0.0], np.cumsum((np.diff(tn) / s) ** shape)])
            i = np.searchsorted(tn, t, side="left") - 1
            out += done[i] + ((t - tn[i]) / s) ** shape
        return out
    return Lam


class Stream:
    def __init__(self, name, short, unit, unit_long, to_sec, T, times, types, type_names, icon, Lam,
                 parents=None):
        self.name, self.short, self.unit, self.unit_long = name, short, unit, unit_long
        self.to_sec, self.T, self.times, self.types = to_sec, T, times, types
        self.type_names, self.icon, self.Lam, self.parents = type_names, icon, Lam, parents
        self.z = Lam(times)                                 # cumulative intensity at each event
        self.zgaps = np.diff(np.concatenate([[0.0], self.z]))
        self.gaps = np.diff(np.concatenate([[0.0], times]))[1:]

    def __len__(self):
        return len(self.times)


def first_seed(make, ok, start=0):
    for seed in range(start, start + 5000):
        out = make(np.random.default_rng(seed))
        if ok(out):
            return out
    raise RuntimeError("no seed found")


def build_streams():
    S = {}
    # Insurance claims, in days: a storm brings home claims, which bring auto claims.
    mu, al, be, T = [0.03, 0.025, 0.02], [[0.35, 0.05, 0.0], [0.2, 0.25, 0.0], [0.0, 0.05, 0.2]], 0.35, 180.0
    t, k, _ = first_seed(lambda r: hawkes(r, mu, al, be, T),
                         lambda o: 22 <= len(o[0]) <= 28 and min(np.bincount(o[1], minlength=3)) >= 4, 11)
    S["claims"] = Stream("Insurance claims", "claims", "days", "days", 86400.0, T, t, k, ("home", "auto", "health"),
                         "shield", hawkes_Lambda(t, k, mu, al, be))
    # Stock trades, in seconds: bursty order flow.
    mu, al, be, T = [0.06, 0.06, 0.015], [[0.4, 0.15, 0.05], [0.15, 0.4, 0.05], [0.1, 0.1, 0.05]], 0.8, 80.0
    t, k, _ = first_seed(lambda r: hawkes(r, mu, al, be, T),
                         lambda o: 24 <= len(o[0]) <= 30 and min(np.bincount(o[1], minlength=3)) >= 4
                         and np.diff(o[0]).max() > 9, 3)
    S["trades"] = Stream("Stock trades", "trades", "s", "seconds", 1.0, T, t, k, ("buy", "sell", "cancel"),
                         "chart", hawkes_Lambda(t, k, mu, al, be))
    # Neural spikes, in milliseconds: three neurons with fairly regular firing.
    sc, sh, T = [30.0, 38.0, 24.0], 3.0, 150.0
    t, k = first_seed(lambda r: weibull_neurons(r, sc, sh, T), lambda o: 16 <= len(o[0]) <= 20, 5)
    S["spikes"] = Stream("Neural spikes", "spikes", "ms", "milliseconds", 1e-3, T, t, k,
                         ("neuron 1", "neuron 2", "neuron 3"), "spike", weibull_Lambda(t, k, sc, sh))
    # A dataset left out of training: earthquakes, in hours, one type (aftershocks).
    mu, al, be, T = [0.1], [[0.6]], 0.3, 90.0
    t, k, _ = first_seed(lambda r: hawkes(r, mu, al, be, T), lambda o: 20 <= len(o[0]) <= 26
                         and T - o[0][-1] < 8 and mu[0] + np.sum(0.6 * be * np.exp(-be * (T - o[0]))) < 0.15, 2)
    S["unseen"] = Stream("Earthquakes", "earthquakes", "h", "hours", 3600.0, T, t, k, ("quake",), "quake",
                         hawkes_Lambda(t, k, mu, al, be))
    S["unseen"].hawkes = (mu, al, be)
    # Three generic types that trigger each other in a cycle: A -> B -> C -> A.
    al3 = np.zeros((3, 3))
    al3[1, 0], al3[2, 1], al3[0, 2] = 0.8, 0.8, 0.5
    out = first_seed(lambda r: hawkes(r, [0.1, 0.02, 0.02], al3, 0.8, 40.0),
                     lambda o: 15 <= len(o[0]) <= 20 and (o[2] >= 0).sum() >= 9
                     and min(np.bincount(o[1], minlength=3)) >= 4, 1)
    S["cycle"] = Stream("Cycle", "cycle", "", "", 1.0, 40.0, out[0], out[1], ("A", "B", "C"), None,
                        hawkes_Lambda(out[0], out[1], [0.1, 0.02, 0.02], al3, 0.8), parents=out[2])
    return S


def forecast(stream, zs):
    """Autoregressive forecast after time T from the exact intensity: each draw z solves
    Lambda(t) - Lambda(t_prev) = z, and the new event joins the history."""
    mu, al, be = stream.hawkes
    times, types, t_prev, out = list(stream.times), list(stream.types), stream.T, []
    for z in zs:
        Lam = hawkes_Lambda(np.array(times), np.array(types), mu, al, be)
        target = Lam(t_prev)[0] + z
        lo, hi = t_prev, t_prev + 1.0
        while Lam(hi)[0] < target:
            hi = t_prev + 2 * (hi - t_prev)
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if Lam(mid)[0] < target else (lo, mid)
        t_prev = 0.5 * (lo + hi)
        out.append(t_prev)
        times.append(t_prev)
        types.append(0)
    return np.array(out)


# ----------------------------------------------------------------------------- drawing

class Stage:
    def __init__(self, dpi):
        self.fig = plt.figure(figsize=(10.0, 6.0), dpi=dpi, facecolor=BG)
        self.frames = []
        self.title, self.sub = "", ""

    def begin(self, side=True):
        fig = self.fig
        fig.clf()
        fig.patches.append(FancyBboxPatch((0.02, 0.865), 0.96, 0.12, boxstyle="round,pad=0.005,rounding_size=0.03",
                                          transform=fig.transFigure, fc=HEAD_BG, ec="none", zorder=-1))
        fig.text(0.04, 0.947, self.title, fontsize=17, weight="bold", color=INK, va="center")
        fig.text(0.04, 0.897, self.sub, fontsize=12, color=MUTED, va="center")
        self.ax = fig.add_axes([0.02, 0.02, 0.64 if side else 0.96, 0.82])
        self.ax.set_xlim(0, 1)
        self.ax.set_ylim(0, 1)
        self.ax.axis("off")
        return self.ax

    def snap(self, ms):
        self.fig.canvas.draw()
        img = Image.fromarray(np.asarray(self.fig.canvas.buffer_rgba())[..., :3].copy())
        self.frames.append((img, int(ms)))

    def hold(self, ms):
        img, d = self.frames[-1]
        self.frames[-1] = (img, d + int(ms))


def icon(st, kind, x, y, px=16, color=INK, alpha=1.0):
    """Small line-art icon centred on the point (x, y) of the main axes, ``px`` pixels wide."""
    fig, ax = st.fig, st.ax
    fx, fy = fig.transFigure.inverted().transform(ax.transData.transform((x, y)))
    W, H = fig.get_size_inches() * fig.dpi
    w, h = px / W, px / H
    ia = fig.add_axes([fx - w / 2, fy - h / 2, w, h])
    ia.set_xlim(0, 1)
    ia.set_ylim(0, 1)
    ia.axis("off")
    kw = dict(color=color, lw=1.6, alpha=alpha, solid_capstyle="round", solid_joinstyle="round", clip_on=False)
    if kind == "shield":
        p = np.array([(0.5, 1.0), (0.93, 0.84), (0.87, 0.4), (0.5, 0.0), (0.13, 0.4), (0.07, 0.84), (0.5, 1.0)])
        ia.fill(p[:, 0], p[:, 1], color=color, alpha=0.18 * alpha, lw=0)
        ia.plot(p[:, 0], p[:, 1], **kw)
    elif kind == "chart":
        ia.plot([0.04, 0.04, 0.98], [0.98, 0.04, 0.04], **kw)
        ia.plot([0.16, 0.4, 0.6, 0.92], [0.22, 0.58, 0.4, 0.9], **kw)
    elif kind == "spike":
        ia.plot([0, 0.3, 0.42, 0.54, 0.64, 1], [0.35, 0.35, 1.0, 0.0, 0.35, 0.35], **kw)
    elif kind == "quake":
        ia.plot([0, 0.16, 0.25, 0.35, 0.45, 0.55, 0.65, 0.76, 1], [0.5, 0.5, 0.8, 0.14, 0.98, 0.04, 0.72, 0.5, 0.5],
                **kw)


def lane(ax, x0, x1, y, color=INK, alpha=1.0, lw=1.4, arrow=True):
    if alpha <= 0:
        return
    if arrow:
        ax.annotate("", xy=(x1, y), xytext=(x0, y), zorder=1,
                    arrowprops=dict(arrowstyle="-|>", lw=lw, color=color, mutation_scale=10, alpha=alpha))
    else:
        ax.plot([x0, x1], [y, y], color=color, lw=lw, alpha=alpha, zorder=1)


def band(ax, x0, x1, y0, y1, fc=LANE_BG, alpha=1.0):
    if alpha > 0:
        ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.012",
                                    fc=fc, ec="none", alpha=alpha, zorder=0))


def dot(ax, x, y, color, marker="o", size=50, edge=INK, lw=0.9, alpha=1.0, zorder=4):
    if size > 0 and alpha > 0:
        ax.scatter([x], [y], s=size, c=[color], marker=marker, edgecolors=edge, linewidths=lw, alpha=alpha,
                   zorder=zorder, clip_on=False)


def checklist(st, title, items, mode, active=(), done=()):
    """Side panel with the four challenges. ``mode`` 'problem' highlights the ``active`` ones;
    'fix' shows a tick and SurF's answer for each item in ``done``."""
    ax = st.fig.add_axes([0.685, 0.03, 0.295, 0.80])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0,rounding_size=0.04", fc=SIDE_BG, ec="none"))
    ax.text(0.07, 0.925, title, fontsize=12.5, weight="bold", color=INK, va="center")
    for i, (name, problem, fix) in enumerate(items):
        y = 0.75 - i * 0.2
        if mode == "problem":
            on = i in active
            if on:
                ax.add_patch(FancyBboxPatch((0.04, y - 0.085), 0.92, 0.165, boxstyle="round,pad=0,rounding_size=0.03",
                                            fc="#fdf0d8", ec="none"))
                ax.add_patch(Rectangle((0.04, y - 0.085), 0.018, 0.165, fc=GOLD, ec="none"))
            ax.scatter([0.15], [y + 0.022], s=330, c=[INK if on else "#d5d8e0"], zorder=3)
            ax.text(0.15, y + 0.022, str(i + 1), color="white", fontsize=10.5, weight="bold", ha="center",
                    va="center", zorder=4)
            ax.text(0.25, y + 0.022, name, fontsize=11.5, weight="bold", color=INK if on else FAINT, va="center")
            ax.text(0.25, y - 0.042, problem, fontsize=9.5, color=MUTED if on else "#b3b7c3", va="center")
        else:
            ok = i in done
            if i in active:
                ax.add_patch(FancyBboxPatch((0.04, y - 0.085), 0.92, 0.165, boxstyle="round,pad=0,rounding_size=0.03",
                                            fc="#dff1ee", ec="none"))
            ax.scatter([0.15], [y + 0.022], s=330, c=[TEAL if ok else "#d5d8e0"], zorder=3)
            ax.text(0.15, y + 0.022, "✓" if ok else str(i + 1), color="white", fontsize=11 if ok else 10.5,
                    weight="bold", ha="center", va="center", zorder=4)
            ax.text(0.25, y + 0.022, name, fontsize=11.5, weight="bold", color=INK if ok else FAINT, va="center")
            ax.text(0.25, y - 0.042, fix if ok else problem, fontsize=9.5, color="#1f7a6f" if ok else "#b3b7c3",
                    va="center")


ITEMS = [
    ("Irregular times", "no fixed grid to sample on", "uses the exact event times"),
    ("Different time scales", "units from ms to months", "all gaps become Exp(1)"),
    ("Many event types", "one type triggers another", "each event keeps its type"),
    ("New datasets", "no zero-shot forecasting", "forecasts without retraining"),
]


def fmt_gap(x, unit):
    return f"{x:.0f} {unit}" if x >= 10 else f"{x:.1f} {unit}"


# ----------------------------------------------------------------------------- GIF 1: the data

def gif_data(st, S):
    doms = [S["claims"], S["trades"], S["spikes"]]
    X0, NOW, X1 = 0.17, 0.80, 0.985
    TOPS = (0.985, 0.655, 0.325)
    SUB = (0.105, 0.18, 0.255)                       # type lanes, measured down from the band top
    SWEEP = 4.5
    st.title = "Events that arrive at irregular times"
    subs = ("Each record is a time stamp and the gaps between records vary a lot.",
            "Most streams also record a type. Here every type gets its own row.",
            "From the history we want to know when the next event comes and what type it is.")

    def xpos(s, t):
        return X0 + (NOW - X0) * t / s.T

    def draw(clock, split, future, sub):
        st.sub = sub
        ax = st.begin(side=False)
        for s, top in zip(doms, TOPS):
            icon(st, s.icon, 0.012, top - 0.032, px=18)
            ax.text(0.034, top - 0.032, s.name, fontsize=12, weight="bold", color=INK, va="center")
            ax.text(X1, top - 0.032, f"recorded in {s.unit_long}", fontsize=10.5, color=MUTED, va="center",
                    ha="right")
            band(ax, X0 - 0.012, X1 + 0.005, top - SUB[2] - 0.04, top - SUB[0] + 0.04)
            if future > 0:
                band(ax, NOW, X1 + 0.005, top - SUB[2] - 0.04, top - SUB[0] + 0.04, fc="#fdefd6", alpha=future)
            ys = [top - SUB[1] + (SUB[1] - SUB[k]) * split for k in range(3)]
            for k in range(3):
                lane(ax, X0, X1, ys[k])
                if split > 0:
                    ax.text(X0 - 0.03, ys[k], s.type_names[k], fontsize=9.5, ha="right", va="center",
                            color=mix(BG, TYPE_COLORS[k], split))
                    dot(ax, X0 - 0.016, ys[k], TYPE_COLORS[k], TYPE_MARKERS[k], 30, lw=0.6, alpha=split)
            ax.text(X0, top - SUB[2] - 0.062, "0", fontsize=9, color=FAINT, ha="center", va="center")
            ax.text(NOW, top - SUB[2] - 0.062, f"{s.T:g} {s.unit}", fontsize=9, color=FAINT, ha="center",
                    va="center")
            c = min(1.0, clock / SWEEP)
            if c < 1.0:
                xc = X0 + (NOW - X0) * c
                ax.plot([xc, xc], [top - SUB[2] - 0.03, top - SUB[0] + 0.03], color=GOLD, lw=1.6, alpha=0.8,
                        zorder=2)
            for t, k in zip(s.times, s.types):
                age = clock - SWEEP * t / s.T
                if age < 0:
                    continue
                y = top - SUB[1] + (SUB[1] - SUB[k]) * split
                dot(ax, xpos(s, t), y, mix(INK, TYPE_COLORS[k], split), "o" if split < 0.5 else TYPE_MARKERS[k],
                    55 * pop(age), lw=0.8)
            if future > 0:
                ax.plot([NOW, NOW], [top - SUB[2] - 0.035, top - SUB[0] + 0.035], color=GOLD, lw=2, ls="--",
                        alpha=future, zorder=3)
                ax.text(NOW + 0.008, top - SUB[0] + 0.022, "now", fontsize=9, color="#c98410", weight="bold",
                        alpha=future, va="center")
                ax.text((NOW + X1) / 2 + 0.005, top - SUB[1], "when?\nwhich type?", fontsize=10.5, color="#c98410",
                        weight="bold", ha="center", va="center", alpha=future, linespacing=1.5)

    draw(0, 0, 0, subs[0])
    st.snap(700)
    for u in steps(SWEEP + 0.3):
        draw(u * (SWEEP + 0.3), 0, 0, subs[0])
        st.snap(FRAME)
    st.hold(1300)
    for u in steps(1.4):
        draw(99, ease(u), 0, subs[1])
        st.snap(FRAME)
    st.hold(1800)
    for u in steps(0.8):
        draw(99, 1, ease(u), subs[2])
        st.snap(FRAME)
    st.hold(3600)


# ----------------------------------------------------------------------------- GIF 2: the challenges

def gif_challenges(st, S):
    st.title = "Why these streams are hard to forecast"
    side_title = "What makes it hard"

    # 1. irregular times: binning a bursty stream
    s = S["trades"]
    X0, X1, LY, BASE, NB, SQ = 0.03, 0.97, 0.79, 0.17, 20, 0.04
    edges = np.linspace(0, s.T, NB + 1)
    b = np.clip(np.searchsorted(edges, s.times, side="right") - 1, 0, NB - 1)
    counts = np.bincount(b, minlength=NB)
    slot = np.array([(b[:i] == b[i]).sum() for i in range(len(b))])
    bx = X0 + (X1 - X0) * (edges[:-1] + edges[1:]) / 2 / s.T
    bw = (X1 - X0) / NB
    ex = X0 + (X1 - X0) * s.times / s.T
    n_empty, top_bin = int((counts == 0).sum()), int(np.argmax(counts))
    drop_at = 1.6 * (ex - X0) / (X1 - X0)

    def irregular(grid, drop, notes, sub):
        st.sub = sub
        ax = st.begin()
        checklist(st, side_title, ITEMS, "problem", active=(0,))
        icon(st, "chart", 0.015, 0.93, px=16)
        ax.text(0.04, 0.93, s.name, fontsize=11.5, weight="bold", color=INK, va="center")
        ax.text(X1, 0.93, "recorded in seconds", fontsize=10, color=MUTED, ha="right", va="center")
        band(ax, X0 - 0.01, X1 + 0.01, LY - 0.045, LY + 0.045)
        lane(ax, X0, X1, LY)
        if grid > 0:
            for e in edges:
                x = X0 + (X1 - X0) * e / s.T
                ax.plot([x, x], [BASE - 0.01, LY + 0.05], color=GREY, lw=0.9, ls=(0, (3, 3)), alpha=grid, zorder=0)
            ax.plot([X0, X1], [BASE, BASE], color=INK, lw=1.4, alpha=grid)
            ax.text(X0, 0.56, "trades per bin", fontsize=10, color=MUTED, alpha=grid, va="center")
        for i in range(len(s)):
            dot(ax, ex[i], LY, INK, "o", 40, lw=0.6, alpha=0.35 if drop > drop_at[i] else 1.0)
            if drop > drop_at[i]:
                u = ease((drop - drop_at[i]) / 0.5)
                yt = BASE + (slot[i] + 0.5) * SQ
                x, y = ex[i] + (bx[b[i]] - ex[i]) * u, LY + (yt - LY) * u
                if u < 1:
                    dot(ax, x, y, INK, "o", 40, lw=0.6, zorder=5)
                else:
                    ax.add_patch(Rectangle((bx[b[i]] - 0.3 * bw, BASE + slot[i] * SQ + 0.003), 0.6 * bw, SQ - 0.006,
                                           fc="#6b7089", ec="none", zorder=3))
        if drop > 2.2:
            a = min(1.0, (drop - 2.2) / 0.4)
            for j in range(NB):
                ax.text(bx[j], BASE - 0.045, str(counts[j]), fontsize=9, ha="center", va="center", alpha=a,
                        color=BAD if counts[j] == 0 else MUTED, weight="bold" if counts[j] == 0 else "normal")
        if notes > 0:
            xt = bx[top_bin]
            ha = "left" if xt < 0.6 else "right"
            ax.annotate(f"{counts[top_bin]} trades share one bin", xy=(xt, BASE + counts[top_bin] * SQ + 0.012),
                        xytext=(xt + (0.06 if ha == "left" else -0.06), 0.63), fontsize=10.5, color=INK, ha=ha,
                        va="center", alpha=notes, weight="bold",
                        arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.2, alpha=notes, mutation_scale=10))
            ax.text(X1, 0.06, f"{n_empty} of {NB} bins are empty", fontsize=10.5, color=BAD, ha="right",
                    va="center", alpha=notes, weight="bold")

    subs1 = ("Models for regular time series expect a value at every tick. Events don't come that way.",
             "Binning them squashes bursts into one count and leaves many bins empty.")
    irregular(0, 0, 0, subs1[0])
    st.snap(900)
    for u in steps(0.7):
        irregular(ease(u), 0, 0, subs1[0])
        st.snap(FRAME)
    for u in steps(2.6):
        irregular(1, u * 2.6, 0, subs1[0])
        st.snap(FRAME)
    for u in steps(0.6):
        irregular(1, 2.6, ease(u), subs1[1])
        st.snap(FRAME)
    st.hold(2600)

    # 2. time scales: three units, one log axis of gaps
    doms = [S["spikes"], S["trades"], S["claims"]]
    LYS = (0.87, 0.73, 0.59)
    gaps = [d.gaps * d.to_sec for d in doms]
    lo = np.floor(np.log10(min(g.min() for g in gaps)) * 2) / 2 - 0.2
    hi = np.ceil(np.log10(max(g.max() for g in gaps)) * 2) / 2 + 0.2
    span = int(np.floor(np.log10(max(g.max() for g in gaps) / min(g.min() for g in gaps))))
    AX0, AX1, AY = 0.03, 0.97, 0.15

    def lx(v):
        return AX0 + (AX1 - AX0) * (np.log10(v) - lo) / (hi - lo)
    rng = np.random.default_rng(3)
    flights = []
    for j, (d, g) in enumerate(zip(doms, gaps)):
        mid = (d.times[1:] + d.times[:-1]) / 2
        for m, v in zip(mid, g):
            flights.append((0.03 + 0.94 * m / d.T, LYS[j], lx(v), AY + 0.07 + rng.uniform(-0.025, 0.025),
                            rng.uniform(0, 0.9)))
    ticks = [(1e-3, "1 ms"), (1.0, "1 s"), (60.0, "1 min"), (3600.0, "1 hour"), (86400.0, "1 day"),
             (2.63e6, "1 month")]

    def scales(fly, notes, sub):
        st.sub = sub
        ax = st.begin()
        checklist(st, side_title, ITEMS, "problem", active=(1,))
        for d, y in zip(doms, LYS):
            icon(st, d.icon, 0.015, y + 0.055, px=14)
            ax.text(0.04, y + 0.055, d.name, fontsize=10.5, weight="bold", color=INK, va="center")
            ax.text(0.97, y + 0.055, f"0 to {d.T:g} {d.unit}", fontsize=9.5, color=MUTED, ha="right", va="center")
            band(ax, 0.02, 0.98, y - 0.03, y + 0.03)
            lane(ax, 0.03, 0.97, y)
            for t in d.times:
                dot(ax, 0.03 + 0.94 * t / d.T, y, INK, "o", 26, lw=0.5)
        ax.plot([AX0, AX1], [AY, AY], color=INK, lw=1.4)
        for v, lab in ticks:
            if lo <= np.log10(v) <= hi:
                ax.plot([lx(v)] * 2, [AY - 0.012, AY], color=INK, lw=1.2)
                ax.text(lx(v), AY - 0.045, lab, fontsize=9, color=MUTED, ha="center", va="center")
        ax.text(AX0, AY - 0.11, "time between events, log scale", fontsize=10, color=MUTED, va="center")
        for x0, y0, x1, y1, delay in flights:
            u = ease((fly - delay) / 0.9)
            if u > 0:
                dot(ax, x0 + (x1 - x0) * u, y0 + (y1 - y0) * u, INK, "o", 20, lw=0.3, alpha=0.65)
        if notes > 0:
            for d, g in zip(doms, gaps):
                ax.text(lx(np.exp(np.mean(np.log(g)))), AY + 0.145, d.short, fontsize=10.5, weight="bold",
                        color=INK, ha="center", va="center", alpha=notes)
            gx0, gx1 = lx(min(g.min() for g in gaps)), lx(max(g.max() for g in gaps))
            ax.annotate("", xy=(gx1, 0.425), xytext=(gx0, 0.425), alpha=notes,
                        arrowprops=dict(arrowstyle="<|-|>", color="#c98410", lw=1.6, mutation_scale=11, alpha=notes))
            ax.text((gx0 + gx1) / 2, 0.47, f"gaps span more than {span} orders of magnitude", fontsize=10.5,
                    color="#c98410", weight="bold", ha="center", va="center", alpha=notes)

    subs2 = ("Spikes come milliseconds apart while trades come seconds apart and claims days apart.",
             "A model trained in one unit has never seen gaps on the scale of the others.")
    scales(0, 0, subs2[0])
    st.snap(1500)
    for u in steps(1.9):
        scales(u * 1.9, 0, subs2[0])
        st.snap(FRAME)
    for u in steps(0.6):
        scales(9, ease(u), subs2[1])
        st.snap(FRAME)
    st.hold(2800)

    # 3. many event types that trigger each other
    c = S["cycle"]
    LY3 = (0.78, 0.57, 0.36)
    CX0, CX1, SW3 = 0.2, 0.97, 4.0

    def cx(t):
        return CX0 + (CX1 - CX0) * t / c.T

    def types(clock, sub):
        st.sub = sub
        ax = st.begin()
        checklist(st, side_title, ITEMS, "problem", active=(2,))
        for k in range(3):
            band(ax, CX0 - 0.012, CX1 + 0.01, LY3[k] - 0.05, LY3[k] + 0.05)
            lane(ax, CX0, CX1, LY3[k])
            dot(ax, 0.03, LY3[k], TYPE_COLORS[k], TYPE_MARKERS[k], 90, lw=0.9)
            ax.text(0.06, LY3[k], f"type {c.type_names[k]}", fontsize=11.5, weight="bold", color=INK, va="center")
        cc = min(1.0, clock / SW3)
        if cc < 1:
            xc = CX0 + (CX1 - CX0) * cc
            ax.plot([xc, xc], [LY3[2] - 0.06, LY3[0] + 0.06], color=GOLD, lw=1.6, alpha=0.8, zorder=2)
        for i, (t, k, p) in enumerate(zip(c.times, c.types, c.parents)):
            age = clock - SW3 * t / c.T
            if age < 0:
                continue
            if p >= 0:
                a = min(1.0, age / 0.3)
                rad = -0.35 if LY3[k] < LY3[c.types[p]] else 0.35
                ax.add_patch(FancyArrowPatch((cx(c.times[p]), LY3[c.types[p]]), (cx(t), LY3[k]),
                                             connectionstyle=f"arc3,rad={rad}", arrowstyle="-|>", mutation_scale=10,
                                             color=TYPE_COLORS[c.types[p]], lw=1.5,
                                             alpha=a * (1 - 0.35 * min(1, age / 1.5)),
                                             shrinkA=5, shrinkB=6, zorder=3))
            dot(ax, cx(t), LY3[k], TYPE_COLORS[k], TYPE_MARKERS[k], 85 * pop(age), lw=0.9, zorder=5)
        ax.text(0.03, 0.17, "Each arrow goes from an event to an event it triggered.", fontsize=10.5, color=MUTED,
                va="center")
        ax.text(0.03, 0.10, "Here A triggers B, B triggers C and C triggers A.", fontsize=10.5, color=MUTED,
                va="center")

    subs3 = ("Most streams have several event types and one type can trigger another.",
             "So a forecast has to say which type comes next and not only when.")
    types(0, subs3[0])
    st.snap(900)
    for u in steps(SW3 + 0.5):
        types(u * (SW3 + 0.5), subs3[0])
        st.snap(FRAME)
    types(99, subs3[1])
    st.snap(3000)

    # 4. new datasets: one model per dataset
    rows = [S["claims"], S["trades"], S["spikes"], S["unseen"]]
    RY = (0.83, 0.63, 0.43, 0.19)

    def per_dataset(show, new, verdict, final, sub):
        st.sub = sub
        ax = st.begin()
        checklist(st, side_title, ITEMS, "problem", active=(0, 1, 2, 3) if final else (3,))
        for j, (d, y) in enumerate(zip(rows, RY)):
            a = float(np.clip(show - j, 0, 1)) if j < 3 else new
            if a <= 0:
                continue
            col = UNSEEN if j == 3 else INK
            icon(st, d.icon, 0.02, y + 0.055, px=14, color=col, alpha=a)
            label = d.name + ("  (new)" if j == 3 else "")
            ax.text(0.045, y + 0.055, label, fontsize=10.5, weight="bold", color=col, va="center", alpha=a)
            lane(ax, 0.03, 0.46, y, alpha=a, color=col)
            for t, k in zip(d.times, d.types):
                dot(ax, 0.03 + 0.42 * t / d.T, y, UNSEEN if j == 3 else TYPE_COLORS[k],
                    "o" if j == 3 else TYPE_MARKERS[k], 18, lw=0.4, alpha=a)
            ax.annotate("", xy=(0.585, y), xytext=(0.49, y), alpha=a,
                        arrowprops=dict(arrowstyle="-|>", color=col, lw=1.5, mutation_scale=11, alpha=a))
            if j < 3:
                ax.add_patch(FancyBboxPatch((0.6, y - 0.055), 0.38, 0.11, boxstyle="round,pad=0,rounding_size=0.02",
                                            fc=HEAD_BG, ec=GREY, lw=1.0, alpha=a))
                ax.text(0.79, y, f"model {j + 1}, trained on {d.short}", fontsize=10, color=INK, ha="center",
                        va="center", alpha=a)
            else:
                ax.add_patch(FancyBboxPatch((0.6, y - 0.055), 0.38, 0.11, boxstyle="round,pad=0,rounding_size=0.02",
                                            fc="#fbecea", ec=BAD, lw=1.3, ls="--", alpha=a))
                ax.text(0.79, y, "no model for this yet", fontsize=10, color=BAD, ha="center", va="center",
                        alpha=a, weight="bold")
                if verdict > 0:
                    ax.text(0.79, y - 0.1, "train a new one from scratch", fontsize=10, color=BAD, ha="center",
                            va="center", alpha=verdict)

    subs4 = ("Point-process models are trained on one dataset in that dataset's time unit.",
             "A new dataset means a new model. No zero-shot or in-context forecasting.",
             "Time-series models need a grid and drop types. Point-process models fit one dataset each.")
    per_dataset(0, 0, 0, False, subs4[0])
    st.snap(500)
    for u in steps(1.8):
        per_dataset(u * 3, 0, 0, False, subs4[0])
        st.snap(FRAME)
    st.hold(800)
    for u in steps(0.7):
        per_dataset(3, ease(u), 0, False, subs4[0])
        st.snap(FRAME)
    for u in steps(0.5):
        per_dataset(3, 1, ease(u), False, subs4[1])
        st.snap(FRAME)
    st.hold(2800)
    per_dataset(3, 1, 1, True, subs4[2])
    st.snap(3800)


# ----------------------------------------------------------------------------- GIF 3: plain Transformers

# Leave-one-out results from the paper (multi-horizon time RMSE, the target dataset held out of training).
HELD_OUT = {
    "datasets": ("Amazon", "Retweet", "Taxi", "Earthquake", "StackOverflow", "Taobao"),
    "AttNHP": (1.975, 19.79, 0.698, 1.482, 1.007, 0.771),
    "THP": (0.913, 19.23, 2.759, 1.447, 3.676, 1.922),
    "SurF-GLQ": (0.332, 19.10, 0.310, 1.241, 0.893, 0.200),
}


def fsec(v):
    """A gap in seconds, written the way it would be fed to a model."""
    if v >= 1000:
        return f"{v:,.0f}"
    if v >= 10:
        return f"{v:.0f}"
    if v >= 1:
        return f"{v:.1f}"
    r = float(f"{v:.2g}")                                     # two significant digits
    return f"{r:.{1 - int(np.floor(np.log10(r)))}f}"


def token(ax, x, y, w, h, color, text=None, alpha=1.0, dashed=False, fs=9.5):
    if alpha <= 0:
        return
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.012",
                                fc=mix("#ffffff", color, 0.0 if dashed else 0.2), ec=GREY if dashed else color,
                                lw=1.1 if dashed else 1.4, ls=(0, (3, 2)) if dashed else "-", alpha=alpha, zorder=3))
    if text:
        ax.text(x, y, text, fontsize=fs, color=INK, ha="center", va="center", alpha=alpha, zorder=4,
                family="DejaVu Sans Mono")


def gif_naive(st, S):
    st.title = "Why a plain Transformer falls short"

    # 1. tokens count events, not time; the gap goes in as a raw number
    s, K = S["trades"], 12
    score = [np.log(np.diff(s.times[i:i + K]).max() / np.diff(s.times[i:i + K]).min()) for i in range(1, len(s) - K)]
    a = 1 + int(np.argmax(score))
    tw, kw = s.times[a:a + K], s.types[a:a + K]
    dts = tw - s.times[a - 1:a + K - 1]
    X0, X1, TY, KY = 0.13, 0.98, 0.80, 0.45
    pad = 0.03 * (tw[-1] - tw[0])
    xt = X0 + (X1 - X0) * (tw - tw[0] + pad) / (tw[-1] - tw[0] + 2 * pad)
    W = (X1 - X0) / K
    xk = X0 + W * (np.arange(K) + 0.5)
    drop_at = np.linspace(0, 1.0, K)

    def tokens(drop, dt_alpha, sub):
        st.sub = sub
        ax = st.begin(side=False)
        icon(st, s.icon, 0.012, 0.93, px=16)
        ax.text(0.035, 0.93, f"{s.name} in seconds", fontsize=11.5, weight="bold", color=INK, va="center")
        ax.text(0.0, TY, "time", fontsize=11, color=MUTED, va="center")
        ax.text(0.0, KY, "tokens", fontsize=11, color=MUTED, va="center")
        band(ax, X0 - 0.01, X1 + 0.005, TY - 0.045, TY + 0.045)
        lane(ax, X0, X1, TY)
        for i in range(K):
            u = ease((drop - drop_at[i]) / 0.6)
            token(ax, xk[i], KY, 0.82 * W, 0.13, TYPE_COLORS[kw[i]], dashed=u < 1)
            if u > 0:
                ax.plot([xt[i], xt[i] + (xk[i] - xt[i]) * u], [TY - 0.03, TY - 0.03 + (KY + 0.065 - TY + 0.03) * u],
                        color=GREY, lw=0.9, zorder=1)
            if u >= 1:
                ax.text(xk[i], KY - 0.105, str(i + 1), fontsize=10, color=MUTED, ha="center", va="center")
                if dt_alpha > 0:
                    ax.text(xk[i], KY, fsec(dts[i]), fontsize=9.5, color=INK, ha="center", va="center",
                            alpha=dt_alpha, zorder=5, family="DejaVu Sans Mono")
            x = xt[i] + (xk[i] - xt[i]) * u
            y = TY + (KY - TY) * u
            dot(ax, x, y, TYPE_COLORS[kw[i]], TYPE_MARKERS[kw[i]], 55 if u < 1 else 0, lw=0.7, zorder=6)
            dot(ax, xt[i], TY, TYPE_COLORS[kw[i]], TYPE_MARKERS[kw[i]], 55, lw=0.7, alpha=0.35 if u > 0 else 1)
        if drop >= 1.6:
            ax.text(0.0, KY - 0.105, "position", fontsize=11, color=MUTED, va="center")
            ax.text(X0, 0.17, "Evenly spaced tokens. The bursts and the long pauses are gone.", fontsize=11,
                    color=INK, va="center")
        if dt_alpha > 0:
            ax.text(X0, 0.08, "Δt goes into each token in seconds because that is the unit of this dataset.", fontsize=11,
                    color="#c98410", weight="bold", va="center", alpha=dt_alpha)

    subs1 = ("A Transformer reads one token per event. Its positions count tokens and not time.",
             "So each token also gets its gap Δt as a raw number in the dataset's own unit.")
    tokens(0, 0, subs1[0])
    st.snap(1100)
    for u in steps(1.7):
        tokens(u * 1.7, 0, subs1[0])
        st.snap(FRAME)
    st.hold(2000)
    for u in steps(0.6):
        tokens(9, ease(u), subs1[1])
        st.snap(FRAME)
    st.hold(2600)

    # 2. one model, three units: the raw numbers and the loss
    doms = [S["spikes"], S["trades"], S["claims"]]
    RY, N2 = (0.85, 0.69, 0.53), 8
    T0, T1 = 0.27, 0.98
    W2 = (T1 - T0) / N2
    every = np.concatenate([d.gaps * d.to_sec for d in doms])
    lo_v, hi_v = every.min(), every.max()
    hi_round = 10 ** np.floor(np.log10(hi_v)) * np.floor(hi_v / 10 ** np.floor(np.log10(hi_v)))
    part = np.array([len(d.gaps) * np.var(d.gaps * d.to_sec) for d in doms])     # squared error of a constant forecast
    share = part / part.sum()
    BY = 0.24

    def units(show, bar, notes, sub):
        st.sub = sub
        ax = st.begin(side=False)
        ax.text(T1, 0.955, "Δt fed to the model in seconds", fontsize=10.5, color=MUTED, ha="right", va="center")
        for j, (d, y) in enumerate(zip(doms, RY)):
            al = float(np.clip(show - j, 0, 1))
            if al <= 0:
                continue
            icon(st, d.icon, 0.015, y, px=16, alpha=al)
            ax.text(0.04, y, d.name, fontsize=11, weight="bold", color=INK, va="center", alpha=al)
            for i in range(N2):
                token(ax, T0 + W2 * (i + 0.5), y, 0.88 * W2, 0.1, TYPE_COLORS[d.types[i + 1]],
                      fsec(d.gaps[i] * d.to_sec), alpha=al, fs=9)
        if bar > 0:
            ax.text(0.0, BY + 0.1, "share of a squared-error loss on the raw gaps", fontsize=10.5, color=MUTED,
                    va="center")
            ax.add_patch(Rectangle((0.0, BY - 0.035), 0.98, 0.07, fc=LANE_BG, ec="none", zorder=1))
            ax.add_patch(Rectangle((0.0, BY - 0.035), 0.98 * bar * share[2], 0.07, fc="#6b7089", ec="none", zorder=2))
            if bar >= 1:
                ax.text(0.49, BY, f"insurance claims  {100 * share[2]:.8f}%", fontsize=10.5, color="white",
                        weight="bold", ha="center", va="center", zorder=3)
        if notes > 0:
            for j, (d, y) in enumerate(zip(doms[:2], (BY - 0.09, BY - 0.15))):
                k = int(np.round(np.log10(1 / share[j])))
                ax.text(0.0, y, rf"{d.name.lower()}, about 1 part in $10^{{{k}}}$", fontsize=10.5, color=BAD,
                        va="center", alpha=notes)

    subs2 = (f"In one model that number runs from {lo_v:.4f} to over {hi_round:,.0f} seconds.",
             "Under a squared-error loss the claims account for nearly all of it.")
    units(0, 0, 0, subs2[0])
    st.snap(500)
    for u in steps(1.5):
        units(u * 3, 0, 0, subs2[0])
        st.snap(FRAME)
    st.hold(1800)
    for u in steps(0.9):
        units(3, ease(u), 0, subs2[1])
        st.snap(FRAME)
    for u in steps(0.5):
        units(3, 1, ease(u), subs2[1])
        st.snap(FRAME)
    st.hold(3000)

    # 3. what happens on a held-out dataset (numbers from the paper)
    models = (("AttNHP", "#c3c7d1"), ("THP", "#7d8297"), ("SurF-GLQ", TEAL))
    vals = np.array([HELD_OUT[m] for m, _ in models])          # (model, dataset)
    # Only the datasets where even the better Transformer has at least SHOW_RATIO times SurF-GLQ's error
    # (Amazon, Taxi, Taobao); the page's zero-shot table has all six.
    SHOW_RATIO = 1.5
    keep = vals[:2].min(axis=0) / vals[2] >= SHOW_RATIO
    names = [d for d, k in zip(HELD_OUT["datasets"], keep) if k]
    vals = vals[:, keep]
    worst = float(np.max(vals[:2] / vals[2]))                    # largest error ratio to SurF-GLQ
    GX0, GX1, B0, BH = 0.02, 0.98, 0.22, 0.5
    GW = (GX1 - GX0) / len(names)
    bw = min(0.22 * GW, 0.06)

    def bars(grow, sub):
        st.sub = sub
        ax = st.begin(side=False)
        for m, (name, col) in enumerate(models):
            x = 0.02 + m * 0.17
            ax.add_patch(Rectangle((x, 0.905), 0.022, 0.04, fc=col, ec="none"))
            ax.text(x + 0.03, 0.925, name, fontsize=11, color=INK, va="center",
                    weight="bold" if name.startswith("SurF") else "normal")
        ax.text(0.98, 0.925, "target dataset held out of training", fontsize=10.5, color=MUTED, ha="right",
                va="center")
        ax.text(0.02, 0.83, "Three of the six datasets. Lower time RMSE is better and each group is scaled to its tallest bar.",
                fontsize=10, color=MUTED, va="center")
        ax.plot([GX0, GX1], [B0, B0], color=INK, lw=1.4)
        for g, ds in enumerate(names):
            cx = GX0 + GW * (g + 0.5)
            top = vals[:, g].max()
            ax.text(cx, B0 - 0.055, ds, fontsize=11.5, color=INK, ha="center", va="center")
            for m, (name, col) in enumerate(models):
                u = ease((grow - 0.12 * g) / 0.9)
                h = BH * vals[m, g] / top * u
                x = cx + (m - 1) * (bw + 0.008)
                ax.add_patch(Rectangle((x - bw / 2, B0), bw, h, fc=col, ec="none", zorder=2))
        if grow >= 2:
            ax.text(0.02, 0.08, "THP and AttNHP were trained on the other five datasets like SurF. The table below has all six.",
                    fontsize=10.5, color=MUTED, va="center")

    subs3 = ("In the paper Transformer models were trained on five datasets and tested on the sixth.",
             f"Their errors were up to {worst:.1f} times SurF-GLQ's. SurF predicts unit-free noise instead.")
    bars(0, subs3[0])
    st.snap(600)
    for u in steps(1.8):
        bars(u * 1.8, subs3[0])
        st.snap(FRAME)
    bars(2, subs3[0])
    st.snap(1600)
    bars(2, subs3[1])
    st.snap(4200)


# ----------------------------------------------------------------------------- GIF 4: what SurF does

def gif_surf(st, S):
    st.title = "What SurF does about it"
    side_title = "How SurF handles it"
    doms = [S["spikes"], S["trades"], S["claims"]]
    new = S["unseen"]
    DY, NY = (0.895, 0.765, 0.635), (0.315, 0.215, 0.115)
    BOX = (0.425, 0.53)
    LX0, LX1 = 0.06, 0.975
    fz = forecast(new, [float(-np.log(1 - q)) for q in (0.5, 0.75, 0.4)])
    z_now = float(new.Lam(new.T)[0])
    new_all = np.concatenate([new.times, fz])
    z_fc = hawkes_Lambda(new_all, np.zeros(len(new_all), int), *new.hawkes)(fz)   # history includes the forecasts
    ZMAX = 1.04 * max(max(d.z[-1] for d in doms), z_fc[-1])
    T_VIEW = new.T / 0.7

    def nx(z):
        return LX0 + (LX1 - LX0) * np.asarray(z) / ZMAX

    def dx(d, t, T=None):
        return LX0 + (LX1 - LX0) * np.asarray(t) / (T or d.T)

    fall_at = [1.9 * (dx(d, d.times) - LX0) / (LX1 - LX0) for d in doms]
    new_at = 1.3 * (dx(new, new.times, T_VIEW) - LX0) / (LX1 - LX0)

    def mean_gap(d):
        return fmt_gap(float(np.mean(np.diff(d.times))), d.unit)

    def draw(fall, pulse, swap, nfall, fc, done, active, sub):
        st.sub = sub
        ax = st.begin()
        checklist(st, side_title, ITEMS, "fix", active=active, done=done)
        # SurF box
        ax.add_patch(FancyBboxPatch((0.0, BOX[0]), 1.0, BOX[1] - BOX[0], boxstyle="round,pad=0,rounding_size=0.02",
                                    fc="#e3f3f0", ec=TEAL, lw=1.6, alpha=0.95, zorder=2))
        ax.text(0.5, (BOX[0] + BOX[1]) / 2, r"SurF    $z=\Lambda_\theta(t\mid \mathrm{history})$", fontsize=12.5,
                color="#1f7a6f", weight="bold", ha="center", va="center", zorder=8)
        ax.text(0.0, NY[2] - 0.075, "noise z on one unit-free scale for every stream", fontsize=10, color=INK,
                va="center")
        ax.text(1.0, NY[2] - 0.075, "gaps follow Exp(1)", fontsize=10, color="#1f7a6f", weight="bold",
                ha="right", va="center")
        a3 = 1 - swap
        for j, d in enumerate(doms):
            if a3 <= 0:
                break
            icon(st, d.icon, 0.022, DY[j], px=15, alpha=a3)
            ax.text(LX0, DY[j] + 0.047, f"{d.name} in {d.unit_long}", fontsize=9.5, weight="bold", color=INK,
                    va="center", alpha=a3)
            ax.text(LX1, DY[j] + 0.047, f"mean gap {mean_gap(d)}", fontsize=9.5, color=MUTED, ha="right",
                    va="center", alpha=a3)
            lane(ax, LX0 - 0.01, LX1, DY[j], alpha=a3)
            icon(st, d.icon, 0.022, NY[j], px=15, alpha=a3)
            lane(ax, LX0 - 0.01, LX1, NY[j], alpha=a3)
            landed = fall - fall_at[j] >= 0.55
            if landed.all():
                ax.text(LX1, NY[j] + 0.042, f"mean gap {np.mean(d.zgaps[1:]):.2f}", fontsize=9.5, color="#1f7a6f",
                        ha="right", va="center", alpha=a3 * min(1, (fall - fall_at[j].max() - 0.55) / 0.4 + 0.01))
            xs, xz = dx(d, d.times), nx(d.z)
            for i, k in enumerate(d.types):
                u = ease((fall - fall_at[j][i]) / 0.55)
                if u > 0:
                    x, y = xs[i] + (xz[i] - xs[i]) * u, DY[j] + (NY[j] - DY[j]) * u
                    ax.plot([xs[i], x], [DY[j], y], color=GREY, lw=0.7, alpha=0.55 * a3, zorder=1)
                    size = 34 * (1 + 0.5 * np.sin(np.pi * pulse)) if u >= 1 else 34
                    dot(ax, x, y, TYPE_COLORS[k], TYPE_MARKERS[k], size, lw=0.5, alpha=a3, zorder=6)
                dot(ax, xs[i], DY[j], TYPE_COLORS[k], TYPE_MARKERS[k], 34, lw=0.5, alpha=a3, zorder=6)
        if swap > 0:
            a = swap
            y, yn = DY[1], NY[1]
            icon(st, new.icon, 0.022, y, px=15, color=UNSEEN, alpha=a)
            ax.text(LX0, y + 0.047, "Earthquakes in hours (never seen in training)", fontsize=9.5, weight="bold",
                    color=UNSEEN, va="center", alpha=a)
            lane(ax, LX0 - 0.01, LX1, y, alpha=a)
            icon(st, new.icon, 0.022, yn, px=15, color=UNSEEN, alpha=a)
            lane(ax, LX0 - 0.01, LX1, yn, alpha=a)
            xs, xz = dx(new, new.times, T_VIEW), nx(new.z)
            for i in range(len(new)):
                u = ease((nfall - new_at[i]) / 0.5)
                if u > 0:
                    xx, yy = xs[i] + (xz[i] - xs[i]) * u, y + (yn - y) * u
                    ax.plot([xs[i], xx], [y, yy], color=GREY, lw=0.7, alpha=0.55 * a, zorder=1)
                    dot(ax, xx, yy, UNSEEN, "o", 34, lw=0.5, alpha=a, zorder=6)
                dot(ax, xs[i], y, UNSEEN, "o", 34, lw=0.5, alpha=a, zorder=6)
            if fc > 0:
                xn_d, xn_z = dx(new, new.T, T_VIEW), nx(z_now)
                for xv, yv in ((xn_d, y), (xn_z, yn)):
                    ax.plot([xv, xv], [yv - 0.045, yv + 0.045], color="#c98410", lw=1.6, ls="--", zorder=3)
                ax.text(xn_d, y + 0.065, "now", fontsize=9, color="#c98410", weight="bold", ha="center",
                        va="center")
                prev = z_now
                for j in range(len(fz)):
                    p = fc - j
                    if p <= 0:
                        break
                    s1, s2, s3 = (ease(p / 0.35), ease((p - 0.35) / 0.45), ease((p - 0.8) / 0.2))
                    zx = nx(prev) + (nx(z_fc[j]) - nx(prev)) * s1
                    ax.scatter([zx], [yn], s=170, c=GOLD, marker="*", edgecolors=INK, linewidths=0.9, zorder=9)
                    if s2 > 0:
                        tx = dx(new, fz[j], T_VIEW)
                        ax.annotate("", xy=(zx + (tx - zx) * s2, yn + 0.03 + (y - 0.035 - yn - 0.03) * s2),
                                    xytext=(zx, yn + 0.03),
                                    arrowprops=dict(arrowstyle="-|>", color=GOLD, lw=2.0, mutation_scale=11),
                                    zorder=9)
                    if s3 > 0:
                        dot(ax, dx(new, fz[j], T_VIEW), y, UNSEEN, "o", 70 * s3, edge=GOLD, lw=2.2, zorder=9)
                    prev = z_fc[j]
                if fc >= len(fz):
                    ax.text(dx(new, fz[-1], T_VIEW) + 0.02, y + 0.065, "forecast", fontsize=9.5,
                            color="#c98410", weight="bold", ha="center", va="center")

    subs = ("SurF takes the raw event times in whatever unit they were recorded.",
            "It maps every stream onto one noise scale where all gaps follow Exp(1).",
            "Each event keeps its type and a type head predicts the type of the next one.",
            "Next is a dataset in hours that it never saw. The same weights map it to the same noise.",
            "From that history it forecasts the next events without retraining.",
            "One set of weights for all of these datasets and for new ones too.")
    draw(0, 0, 0, 0, 0, (), (0,), subs[0])
    st.snap(1300)
    for u in steps(2.6):
        draw(u * 2.6, 0, 0, 0, 0, (), (0,), subs[0])
        st.snap(FRAME)
    draw(2.6, 0, 0, 0, 0, (0,), (0,), subs[0])
    st.snap(900)
    for u in steps(0.5):
        draw(2.6 + u, 0, 0, 0, 0, (0, 1), (1,), subs[1])
        st.snap(FRAME)
    st.hold(2600)
    for u in steps(0.9):
        draw(9, u, 0, 0, 0, (0, 1, 2), (2,), subs[2])
        st.snap(FRAME)
    st.hold(2200)
    for u in steps(0.9):
        draw(9, 0, ease(u), 0, 0, (0, 1, 2), (3,), subs[3])
        st.snap(FRAME)
    for u in steps(1.9):
        draw(9, 0, 1, u * 1.9, 0, (0, 1, 2), (3,), subs[3])
        st.snap(FRAME)
    st.hold(900)
    for u in steps(3.9):
        draw(9, 0, 1, 9, u * len(fz), (0, 1, 2), (3,), subs[4])
        st.snap(FRAME)
    draw(9, 0, 1, 9, len(fz), (0, 1, 2, 3), (3,), subs[4])
    st.snap(1800)
    draw(9, 0, 1, 9, len(fz), (0, 1, 2, 3), (), subs[5])
    st.snap(3600)


# ----------------------------------------------------------------------------- output

def save(frames, path, colors=200):
    imgs, durations = [f for f, _ in frames], [ms for _, ms in frames]
    w, h = imgs[0].size
    picks = np.linspace(0, len(imgs) - 1, 40).astype(int)
    swatch = [INK, GOLD, GREY, MUTED, FAINT, TEAL, UNSEEN, BAD, BG, LANE_BG, HEAD_BG, SIDE_BG, *TYPE_COLORS,
              "#c98410", "#1f7a6f", "#6b7089", "#7d8297", "#c3c7d1", "#fdf0d8", "#dff1ee", "#e3f3f0", "#fbecea",
              "#fdefd6", "#ffffff"]                       # theme colours keep their own palette entries
    sheet = Image.new("RGB", (w, len(picks) * h + 60), BG)
    for i, k in enumerate(picks):
        sheet.paste(imgs[k], (0, i * h))
    bw = w // len(swatch)
    for i, c in enumerate(swatch):
        sheet.paste(tuple(int(255 * x) for x in to_rgb(c)), (i * bw, len(picks) * h, (i + 1) * bw, len(picks) * h + 60))
    palette = sheet.quantize(colors=colors, method=Image.Quantize.MEDIANCUT)
    pal = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in imgs]
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    pal[0].save(path, save_all=True, append_images=pal[1:], duration=durations, loop=0, optimize=True, disposal=1)
    print(f"Saved {path}: {len(imgs)} frames, {sum(durations) / 1000:.1f} s, {w}x{h} px, "
          f"{os.path.getsize(path) / 1e6:.2f} MB")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(REPO_ROOT, "docs", "static", "img"))
    ap.add_argument("--dpi", type=int, default=80)
    ap.add_argument("--only", choices=("data", "challenges", "naive", "surf"), default=None)
    args = ap.parse_args()
    S = build_streams()
    for name, fn in (("data", gif_data), ("challenges", gif_challenges), ("naive", gif_naive),
                     ("surf", gif_surf)):
        if args.only and args.only != name:
            continue
        st = Stage(args.dpi)
        fn(st, S)
        plt.close(st.fig)
        save(st.frames, os.path.join(args.out, f"story_{name}.gif"))


if __name__ == "__main__":
    main()
