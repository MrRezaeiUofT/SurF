"""Figures for SurF on the synthetic datasets of :mod:`surf.synthetic` (needs matplotlib).

``models`` and ``metrics`` are dicts keyed by head ("moe", "csb", "glq"); ``metrics`` comes
from :func:`surf.synthetic.evaluate`.
"""

import numpy as np

from . import api, synthetic

HEAD_COLORS = {"moe": "#e07b39", "csb": "#3a6ea5", "glq": "#2a9d8f"}
TYPE_COLORS = ("#d1495b", "#2e86ab", "#59a14f")          # types A, B, C
TYPE_MARKERS = ("o", "s", "^")


def _title(ds):
    tag = "held out, zero-shot" if not ds.seen else "seen in training"
    return f"{ds.name} ({tag})\n{ds.process.label}, time unit x{ds.scale:g}"


def plot_cdfs(axes, models, test, metrics):
    """Noising check: CDF of z = Lambda_theta(tau | h) against Exp(1), one panel per dataset,
    one curve per head. ``models`` and ``metrics`` are dicts keyed by variant."""
    zz = np.linspace(0, 5, 300)
    for ax, ds in zip(axes, synthetic.DATASETS):
        seqs = [s for s in test if s.dataset is ds]
        ax.plot(zz, 1 - np.exp(-zz), "k--", lw=2, label="Exp(1)")
        for v, model in models.items():
            z = np.sort(np.concatenate([x[synthetic.CONTEXT:] for x in api.encode(model, seqs)]))
            ax.step(z, np.arange(1, len(z) + 1) / len(z), where="post", color=HEAD_COLORS[v], lw=1.8,
                    label=f"{v.upper()}  D={metrics[v][ds.name]['ks_D_surf']:.3f}")
        ax.set_xlim(0, 5)
        ax.set_ylim(0, 1.02)
        ax.set_title(_title(ds), fontsize=10.5)
        ax.set_xlabel(r"rescaled gap $z=\Lambda_\theta(\tau\mid h)$")
        ax.legend(fontsize=8, loc="lower right")
    axes[0].set_ylabel("CDF")


def plot_intensities(axes, models, test, names=("bursty", "regular"), n_gaps=8):
    """The learned intensity lambda_theta of each head next to the true intensity, over the
    last ``n_gaps`` mean gaps of one sequence per dataset (grey lines: events)."""
    for ax, name in zip(axes, names):
        seq = max([s for s in test if s.dataset.name == name][:40], key=len).prefix(30)
        t0 = max(seq.times[0], seq.times[-1] - n_gaps * seq.gaps.mean())
        tg = np.linspace(t0, seq.times[-1], 800)
        ax.plot(tg, seq.true_intensity(tg), color="k", lw=2.2, ls="--", label="true λ*")
        for v, model in models.items():
            t, lam, _ = api.intensity_path(model, seq, n_grid=80)
            keep = t >= t0
            ax.plot(t[keep], lam[keep], color=HEAD_COLORS[v], lw=1.8, label=f"SurF-{v.upper()}")
        for t_ev in seq.times[seq.times >= t0]:
            ax.axvline(t_ev, color="#bbbbbb", lw=0.8, zorder=0)
        ax.set_ylim(0, 1.15 * np.quantile(seq.true_intensity(tg), 0.995))
        ax.set_xlim(t0, seq.times[-1])
        ax.set_title(f"{name}: {seq.process.label}", fontsize=10.5)
        ax.set_xlabel(f"time [unit x{seq.scale:g}]")
        ax.legend(fontsize=8, loc="upper right")
    axes[0].set_ylabel(r"intensity $\lambda(t)$")


def plot_generation(ax, model, seq, n_context=20, horizon=8, n_samples=10, seed=0, show_history=8):
    """Raster of sampled futures: each row is one sample, each marker one event, coloured by
    type (grey: type not predicted). The top rows show the history and the true future."""
    times, marks = api.generate(model, seq.prefix(n_context), horizon, n_samples, seed)
    t_now = seq.times[n_context - 1]

    def row(y, ts, ms, alpha=1.0, size=40):
        for t, m in zip(ts, ms):
            ok = m >= 0 and seq.has_types
            ax.scatter(t, y, s=size, marker=TYPE_MARKERS[m] if ok else "o", alpha=alpha,
                       color=TYPE_COLORS[m] if ok else "#9a9a9a", edgecolors="k", linewidths=0.4, zorder=3)

    h0 = max(0, n_context - show_history)
    row(n_samples + 1.5, seq.times[h0:n_context], seq.marks[h0:n_context])
    row(n_samples + 0.5, seq.times[n_context:n_context + horizon], seq.marks[n_context:n_context + horizon])
    for i in range(n_samples):
        row(n_samples - 1 - i, times[i], marks[i])
    ax.axvline(t_now, color="k", lw=1, ls=":")
    ax.set_yticks([n_samples + 1.5, n_samples + 0.5, n_samples - 1, 0])
    ax.set_yticklabels(["history", "true future", "sample 1", f"sample {n_samples}"], fontsize=8.5)
    t_end = np.quantile(times[:, -1], 0.8)
    ax.set_xlim(seq.times[h0] - 0.02 * (t_end - seq.times[h0]), t_end)
    ax.set_xlabel(f"time [unit x{seq.scale:g}]")
    if seq.has_types:
        for k in range(seq.process.n_marks):
            ax.scatter([], [], marker=TYPE_MARKERS[k], color=TYPE_COLORS[k], edgecolors="k", linewidths=0.4,
                       label=f"type {synthetic.TYPE_NAMES[k]}")
        ax.legend(fontsize=8, loc="upper right", ncol=seq.process.n_marks, framealpha=0.95)


def plot_results(models, test, metrics, path, seed=0):
    """The figure of examples/synthetic_example.py: CDFs, intensities and generated futures."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(18, 12.5))
    grid = fig.add_gridspec(3, 4)
    cdf_axes = [fig.add_subplot(grid[i // 4, i % 4]) for i in range(len(synthetic.DATASETS))]
    plot_cdfs(cdf_axes, models, test, metrics)
    plot_intensities([fig.add_subplot(grid[1, 2]), fig.add_subplot(grid[1, 3])], models, test)
    model = models.get("glq", next(iter(models.values())))
    v = model.intensity_variant.upper()
    for col, name in enumerate(("bursty", "unseen")):
        ax = fig.add_subplot(grid[2, 2 * col:2 * col + 2])
        seq = max([s for s in test if s.dataset.name == name][:40], key=len)
        plot_generation(ax, model, seq, seed=seed)
        ax.set_title(f"SurF-{v} samples: {name}" + (" (zero-shot, time only)" if name == "unseen" else ""),
                     fontsize=10.5)
    fig.suptitle("SurF on synthetic data: noising (CDFs), heads (intensities) and generation", fontsize=14,
                 weight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)
