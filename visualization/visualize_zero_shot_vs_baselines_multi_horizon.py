#!/usr/bin/env python3
"""
Multi-horizon forecasting comparison: zero-shot (leave-one-out) SurF vs baseline models.

2×N grid: top row = RMSE (inter-arrival) vs horizon; bottom row = type accuracy vs horizon.
Each dataset gets one column.  Models overlaid as line plots.

Data sources
------------
SurF (zero-shot / leave-one-out):
  {masked_training_root}/{arch}/leave_one_out_{dataset}/
  forecasting_results/multi_horizon/pretrained/{dataset}/
  surf_forecasting_evaluation_separate_{dataset}.json

DTPP (leave-one-out):
  {dtpp_loo_root}/fold_{dataset}/multistep_metrics.json
  key: rmse_inter_time_per_horizon  (no type_acc — only time metrics)

EasyTPP baselines (leave-one-out):
  {easytpp_loo_root}/{model_id}/fold_{dataset}/multistep_metrics.json
  key: rmse_inter_time_per_horizon  (no type_acc — UNK masking, type not meaningful)

Usage
-----
python visualize_zero_shot_vs_baselines_multi_horizon.py \\
    --surf-archs moe csb glq \\
    --baselines RMTPP NHP THP AttNHP SAHP \\
    --output ../Figures/zero_shot_vs_baselines_multi_horizon.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
FOUNDATION_ROOT = SCRIPT_DIR.parent.parent  # foundation_modeling/

DEFAULT_DATASETS = ("amazon", "earthquake", "retweet", "stackoverflow", "taobao", "taxi")

AVAILABLE_BASELINES = ("RMTPP", "NHP", "THP", "AttNHP", "SAHP", "IntensityFree", "FullyNN", "ODETPP", "DTPP")

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["font.size"] = 14
plt.rcParams["axes.titlesize"] = 16
plt.rcParams["axes.labelsize"] = 14
plt.rcParams["xtick.labelsize"] = 15
plt.rcParams["ytick.labelsize"] = 15
plt.rcParams["legend.fontsize"] = 15

# SurF zero-shot: warm dashed lines
SURF_STYLES: dict[str, tuple[str, str]] = {
    "moe": ("#c0392b", "s"),
    "csb": ("#e67e22", "^"),
    "glq": ("#8e44ad", "D"),
}
SURF_FALLBACK: tuple[tuple[str, str], ...] = (
    ("#922b21", "v"), ("#d35400", "P"), ("#6c3483", "X"), ("#117a65", "p"),
)

# EasyTPP baselines
BASELINE_STYLES: dict[str, tuple[str, str]] = {
    "RMTPP":        ("#2471a3", "o"),
    "NHP":          ("#148f77", "h"),
    "THP":          ("#1a5276", "D"),
    "AttNHP":       ("#117a65", "p"),
    "SAHP":         ("#5499c7", "v"),
    "IntensityFree": ("#5dade2", "P"),
    "FullyNN":      ("#f39c12", "X"),
    "ODETPP":       ("#1abc9c", "s"),
}
BASELINE_FALLBACK: tuple[tuple[str, str], ...] = (
    ("#2874a6", "o"), ("#1e8449", "h"), ("#7d3c98", "D"), ("#d68910", "p"),
)

DTPP_COLOR    = "#1e8449"
DTPP_MARKER   = "*"
DTPP_LINESTYLE = "-."


def _surf_style(arch: str, idx: int) -> tuple[str, str]:
    return SURF_STYLES.get(arch, SURF_FALLBACK[idx % len(SURF_FALLBACK)])


def _baseline_style(model: str, idx: int) -> tuple[str, str]:
    return BASELINE_STYLES.get(model, BASELINE_FALLBACK[idx % len(BASELINE_FALLBACK)])


def load_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return None


def series(data: dict | None, key: str) -> np.ndarray:
    if not data:
        return np.array([])
    raw = data.get(key)
    if not raw:
        return np.array([])
    return np.asarray(raw, dtype=float)


def surf_zero_shot_path(masked_root: Path, arch: str, dataset: str) -> Path:
    return (
        masked_root / arch / f"leave_one_out_{dataset}"
        / "forecasting_results" / "multi_horizon" / "pretrained" / dataset
        / f"surf_forecasting_evaluation_separate_{dataset}.json"
    )


def dtpp_loo_path(dtpp_loo_root: Path, dataset: str) -> Path:
    return dtpp_loo_root / f"fold_{dataset}" / "multistep_metrics.json"


def easytpp_loo_path(easytpp_loo_root: Path, model_id: str, dataset: str) -> Path:
    return easytpp_loo_root / model_id / f"fold_{dataset}" / "multistep_metrics.json"


def _robust_ylim(all_series: list[np.ndarray], percentile: float = 95, margin: float = 0.1) -> float | None:
    """Return a y-axis cap at `percentile` of all values across all series, plus a margin.

    Some LOO models (e.g. DTPP without type info) collapse and produce RMSE values
    orders of magnitude larger than the well-behaved curves.  Capping the y-axis at a
    high percentile keeps the interesting curves readable while the outlier lines simply
    run off the top of the plot.  Returns None if there is no data.
    """
    all_vals = np.concatenate([s for s in all_series if len(s) > 0]) if all_series else np.array([])
    if len(all_vals) == 0:
        return None
    cap = float(np.percentile(all_vals, percentile))
    return cap * (1 + margin)


def plot_grid(
    datasets: tuple[str, ...],
    surf_archs: list[str],
    baselines: list[str],
    masked_root: Path,
    dtpp_loo_root: Path | None,
    easytpp_loo_root: Path,
    out_path: Path,
) -> None:
    n = len(datasets)
    fig, axes = plt.subplots(1, n, figsize=(3.2 * n, 3.2), sharex=False, sharey=False)
    if n == 1:
        axes = np.array([axes])

    fill_color = "#f1948a"

    for col, ds in enumerate(datasets):
        ax0 = axes[col]

        # Collect all RMSE series so we can set a robust y-limit after plotting
        all_rmse_series: list[np.ndarray] = []

        # ── SurF zero-shot ────────────────────────────────────────────────
        for fi, arch in enumerate(surf_archs):
            data = load_json(surf_zero_shot_path(masked_root, arch, ds))
            if data is None:
                print(f"  [warn] SurF zero-shot ({arch}) missing for {ds}")
            color, marker = _surf_style(arch, fi)
            y_rmse = series(data, "rmse_inter_time_per_horizon")
            label  = f"SurF-{arch}" if col == 0 else None
            if len(y_rmse):
                all_rmse_series.append(y_rmse)
                if len(surf_archs) == 1:
                    x = np.arange(1, len(y_rmse) + 1)
                    ax0.fill_between(x, 0, y_rmse, color=fill_color, alpha=0.35, linewidth=0)
                ax0.plot(
                    np.arange(1, len(y_rmse) + 1), y_rmse,
                    color=color, marker=marker, markersize=7, linewidth=2.4,
                    linestyle="--", label=label,
                )

        # ── DTPP LOO ─────────────────────────────────────────────────────
        if dtpp_loo_root is not None:
            data = load_json(dtpp_loo_path(dtpp_loo_root, ds))
            if data is None:
                print(f"  [warn] DTPP LOO missing for {ds}")
            y_rmse = series(data, "rmse_inter_time_per_horizon")
            label  = "DTPP" if col == 0 else None
            if len(y_rmse):
                all_rmse_series.append(y_rmse)
                ax0.plot(
                    np.arange(1, len(y_rmse) + 1), y_rmse,
                    color=DTPP_COLOR, marker=DTPP_MARKER, markersize=9, linewidth=2.4,
                    linestyle=DTPP_LINESTYLE, label=label,
                )

        # ── EasyTPP LOO baselines ─────────────────────────────────────────
        bi = 0
        for model in baselines:
            if model == "DTPP":
                continue  # handled above
            data = load_json(easytpp_loo_path(easytpp_loo_root, model, ds))
            if data is None:
                print(f"  [warn] EasyTPP LOO {model} missing for {ds}")
            color, marker = _baseline_style(model, bi)
            bi += 1
            y_rmse = series(data, "rmse_inter_time_per_horizon")
            label  = model if col == 0 else None
            if len(y_rmse):
                all_rmse_series.append(y_rmse)
                ax0.plot(
                    np.arange(1, len(y_rmse) + 1), y_rmse,
                    color=color, marker=marker, markersize=7, linewidth=2.0,
                    linestyle=":", label=label,
                )

        # Clamp y-axis so collapsed/outlier series don't squash the readable curves
        ylim = _robust_ylim(all_rmse_series)
        if ylim is not None:
            ax0.set_ylim(bottom=0, top=ylim)

        ax0.set_title(ds, fontweight="bold")
        ax0.set_xlabel("Forecasting horizon (step)")
        ax0.grid(True, axis="y", alpha=0.35, linestyle="-")
        ax0.spines["top"].set_visible(False)
        ax0.spines["right"].set_visible(False)

    axes[0].set_ylabel("RMSE (inter-arrival)")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="upper center", ncol=max(1, len(handles)),
        frameon=False, bbox_to_anchor=(0.5, 1.05),
        fontsize=plt.rcParams["legend.fontsize"],
    )

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path}")


def main() -> None:
    p = argparse.ArgumentParser(
        description=(
            "Line plots: zero-shot SurF (moe/csb/glq, leave-one-out) vs EasyTPP and DTPP LOO baselines, "
            "multi-horizon RMSE and type accuracy per horizon."
        )
    )
    p.add_argument(
        "--masked-training-root",
        type=Path,
        default=FOUNDATION_ROOT / "masked_training_v5_amortized",
        help="Parent folder of per-arch leave-one-out SurF runs (moe, csb, glq, ...).",
    )
    p.add_argument(
        "--surf-archs",
        nargs="*",
        default=["moe", "csb", "glq"],
        help="SurF architecture variants to include (default: moe csb glq).",
    )
    p.add_argument(
        "--dtpp-loo-root",
        type=Path,
        default=FOUNDATION_ROOT / "dtpp" / "leave_one_out_results",
        help=(
            "Folder containing fold_{dataset}/multistep_metrics.json. "
            "Set to a non-existent path or pass --no-dtpp to omit."
        ),
    )
    p.add_argument(
        "--no-dtpp",
        action="store_true",
        help="Omit DTPP LOO curves even if --dtpp-loo-root exists.",
    )
    p.add_argument(
        "--easytpp-loo-root",
        type=Path,
        default=FOUNDATION_ROOT / "baseline_leave_one_out",
        help="Root of baseline_leave_one_out/; results at {root}/{model_id}/fold_{dataset}/multistep_metrics.json",
    )
    p.add_argument(
        "--baselines",
        nargs="*",
        default=[],
        help=(
            f"EasyTPP baseline model IDs to include. "
            f"Available: {', '.join(AVAILABLE_BASELINES)}. "
            "DTPP is controlled separately via --no-dtpp."
        ),
    )
    p.add_argument(
        "--datasets",
        nargs="*",
        default=list(DEFAULT_DATASETS),
        help=f"Datasets and column order (default: {', '.join(DEFAULT_DATASETS)}).",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=SCRIPT_DIR.parent / "Figures" / "zero_shot_vs_baselines_multi_horizon.png",
        help="Output PNG path.",
    )
    args = p.parse_args()

    masked_root    = args.masked_training_root.resolve()
    easytpp_root   = args.easytpp_loo_root.resolve()

    dtpp_loo_root: Path | None = None
    if not args.no_dtpp:
        cand = args.dtpp_loo_root.resolve()
        if cand.is_dir():
            dtpp_loo_root = cand
        else:
            print(f"Note: DTPP LOO root not found ({cand}); skipping DTPP curves.")

    plot_grid(
        datasets=tuple(args.datasets),
        surf_archs=args.surf_archs,
        baselines=args.baselines,
        masked_root=masked_root,
        dtpp_loo_root=dtpp_loo_root,
        easytpp_loo_root=easytpp_root,
        out_path=args.output.resolve(),
    )


if __name__ == "__main__":
    main()
