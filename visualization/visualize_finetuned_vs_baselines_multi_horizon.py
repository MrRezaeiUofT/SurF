#!/usr/bin/env python3
"""
Multi-horizon forecasting comparison: finetuned SurF vs baseline models.

2×N grid: top row = RMSE (inter-arrival) vs horizon; bottom row = type accuracy vs horizon.
Each dataset gets one column.  Models overlaid as line plots.

Data sources
------------
SurF (finetuned):
  {dev_v5_amortized_root}/{arch}/combined_all/forecasting_results/
  multi_horizon/finetuned/{dataset}/
  surf_forecasting_evaluation_separate_finetuned_{dataset}.json

DTPP (finetuned, from dtpp/results/):
  {dtpp_results_root}/{dataset}/multistep_pred_surf_style/
  dtpp_surf_style_forecasting_evaluation.json

EasyTPP baselines (from baseline_multi_horizon/):
  {easytpp_root}/{model_id}/{dataset}/multistep_metrics.json

Usage
-----
python visualize_finetuned_vs_baselines_multi_horizon.py \\
    --surf-archs moe csb glq \\
    --baselines RMTPP NHP THP AttNHP SAHP \\
    --output ../Figures/finetuned_vs_baselines_multi_horizon.png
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

# SurF finetuned: cool solid lines
SURF_STYLES: dict[str, tuple[str, str]] = {
    "moe": ("#154360", "o"),
    "csb": ("#148f77", "P"),
    "glq": ("#2471a3", "X"),
}
SURF_FALLBACK: tuple[tuple[str, str], ...] = (
    ("#1a5276", "o"), ("#117a65", "h"), ("#5499c7", "D"), ("#5dade2", "v"),
)

# EasyTPP baselines: warm/distinct palette
BASELINE_STYLES: dict[str, tuple[str, str]] = {
    "RMTPP":        ("#c0392b", "s"),
    "NHP":          ("#e67e22", "^"),
    "THP":          ("#8e44ad", "D"),
    "AttNHP":       ("#d35400", "p"),
    "SAHP":         ("#922b21", "v"),
    "IntensityFree": ("#6c3483", "P"),
    "FullyNN":      ("#f39c12", "X"),
    "ODETPP":       ("#1abc9c", "h"),
}
BASELINE_FALLBACK: tuple[tuple[str, str], ...] = (
    ("#d9534f", "s"), ("#e6a817", "^"), ("#7b2fbe", "D"), ("#1e8449", "p"),
)

DTPP_COLOR   = "#1e8449"
DTPP_MARKER  = "*"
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


def surf_finetuned_path(dev_root: Path, arch: str, dataset: str) -> Path:
    return (
        dev_root / arch / "combined_all" / "forecasting_results"
        / "multi_horizon" / "finetuned" / dataset
        / f"surf_forecasting_evaluation_separate_finetuned_{dataset}.json"
    )


def dtpp_path(dtpp_root: Path, dataset: str) -> Path:
    return (
        dtpp_root / dataset / "multistep_pred_surf_style"
        / "dtpp_surf_style_forecasting_evaluation.json"
    )


def easytpp_path(easytpp_root: Path, model_id: str, dataset: str) -> Path:
    return easytpp_root / model_id / dataset / "multistep_metrics.json"


def plot_grid(
    datasets: tuple[str, ...],
    surf_archs: list[str],
    baselines: list[str],
    dev_root: Path,
    dtpp_root: Path | None,
    easytpp_root: Path,
    out_path: Path,
) -> None:
    n = len(datasets)
    fig, axes = plt.subplots(2, n, figsize=(3.2 * n, 5.2), sharex=False, sharey=False)
    if n == 1:
        axes = np.array([[axes[0]], [axes[1]]])

    fill_color = "#aed6f1"

    for col, ds in enumerate(datasets):
        ax0 = axes[0, col]
        ax1 = axes[1, col]

        # ── SurF finetuned ────────────────────────────────────────────────
        for fi, arch in enumerate(surf_archs):
            data = load_json(surf_finetuned_path(dev_root, arch, ds))
            if data is None:
                print(f"  [warn] SurF finetuned ({arch}) missing for {ds}")
            color, marker = _surf_style(arch, fi)
            y_rmse = series(data, "rmse_inter_time_per_horizon")
            y_acc  = series(data, "type_acc_per_horizon")
            label  = f"SurF-{arch}" if col == 0 else None
            if len(y_rmse):
                if len(surf_archs) == 1:
                    x = np.arange(1, len(y_rmse) + 1)
                    ax0.fill_between(x, 0, y_rmse, color=fill_color, alpha=0.35, linewidth=0)
                ax0.plot(
                    np.arange(1, len(y_rmse) + 1), y_rmse,
                    color=color, marker=marker, markersize=7, linewidth=2.4,
                    linestyle="-", label=label,
                )
            if len(y_acc):
                ax1.plot(
                    np.arange(1, len(y_acc) + 1), y_acc,
                    color=color, marker=marker, markersize=7, linewidth=2.4,
                    linestyle="-", label=label,
                )

        # ── DTPP ─────────────────────────────────────────────────────────
        if dtpp_root is not None:
            data = load_json(dtpp_path(dtpp_root, ds))
            if data is None:
                print(f"  [warn] DTPP missing for {ds}")
            y_rmse = series(data, "rmse_inter_time_per_horizon")
            y_acc  = series(data, "type_acc_per_horizon")
            label  = "DTPP" if col == 0 else None
            if len(y_rmse):
                ax0.plot(
                    np.arange(1, len(y_rmse) + 1), y_rmse,
                    color=DTPP_COLOR, marker=DTPP_MARKER, markersize=9, linewidth=2.4,
                    linestyle=DTPP_LINESTYLE, label=label,
                )
            if len(y_acc):
                ax1.plot(
                    np.arange(1, len(y_acc) + 1), y_acc,
                    color=DTPP_COLOR, marker=DTPP_MARKER, markersize=9, linewidth=2.4,
                    linestyle=DTPP_LINESTYLE, label=label,
                )

        # ── EasyTPP baselines ─────────────────────────────────────────────
        bi = 0
        for model in baselines:
            if model == "DTPP":
                continue  # handled above
            data = load_json(easytpp_path(easytpp_root, model, ds))
            if data is None:
                print(f"  [warn] EasyTPP {model} missing for {ds}")
            color, marker = _baseline_style(model, bi)
            bi += 1
            y_rmse = series(data, "rmse_inter_time_per_horizon")
            y_acc  = series(data, "type_acc_per_horizon")
            label  = model if col == 0 else None
            if len(y_rmse):
                ax0.plot(
                    np.arange(1, len(y_rmse) + 1), y_rmse,
                    color=color, marker=marker, markersize=7, linewidth=2.0,
                    linestyle="--", label=label,
                )
            if len(y_acc):
                ax1.plot(
                    np.arange(1, len(y_acc) + 1), y_acc,
                    color=color, marker=marker, markersize=7, linewidth=2.0,
                    linestyle="--", label=label,
                )

        ax0.set_title(ds, fontweight="bold")
        ax0.grid(True, axis="y", alpha=0.35, linestyle="-")
        ax0.spines["top"].set_visible(False)
        ax0.spines["right"].set_visible(False)
        ax1.grid(True, axis="y", alpha=0.35, linestyle="-")
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)
        ax1.set_xlabel("Forecasting horizon (step)")

    axes[0, 0].set_ylabel("RMSE (inter-arrival)")
    axes[1, 0].set_ylabel("Type accuracy")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    if not handles:
        handles, labels = axes[1, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="upper center", ncol=max(1, len(handles)),
        frameon=False, bbox_to_anchor=(0.5, 1.02),
        fontsize=plt.rcParams["legend.fontsize"],
    )

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path}")


def main() -> None:
    p = argparse.ArgumentParser(
        description=(
            "Line plots: finetuned SurF (moe/csb/glq) vs EasyTPP and DTPP baselines, "
            "multi-horizon RMSE and type accuracy per horizon."
        )
    )
    p.add_argument(
        "--dev-v5-amortized-root",
        type=Path,
        default=FOUNDATION_ROOT / "dev_v5_amortized",
        help="Parent of per-arch combined_all runs (moe, csb, glq, ...).",
    )
    p.add_argument(
        "--surf-archs",
        nargs="*",
        default=["moe", "csb", "glq"],
        help="SurF architecture variants to include (default: moe csb glq).",
    )
    p.add_argument(
        "--dtpp-results-root",
        type=Path,
        default=FOUNDATION_ROOT / "dtpp" / "results",
        help=(
            "Folder with per-dataset multistep_pred_surf_style/ subdirs. "
            "Set to a non-existent path or pass --no-dtpp to omit."
        ),
    )
    p.add_argument(
        "--no-dtpp",
        action="store_true",
        help="Omit DTPP curves even if --dtpp-results-root exists.",
    )
    p.add_argument(
        "--easytpp-root",
        type=Path,
        default=FOUNDATION_ROOT / "baseline_multi_horizon",
        help="Root of baseline_multi_horizon/; model results at {root}/{model_id}/{dataset}/multistep_metrics.json",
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
        default=SCRIPT_DIR.parent / "Figures" / "finetuned_vs_baselines_multi_horizon.png",
        help="Output PNG path.",
    )
    args = p.parse_args()

    dev_root    = args.dev_v5_amortized_root.resolve()
    easytpp_root = args.easytpp_root.resolve()

    dtpp_root: Path | None = None
    if not args.no_dtpp:
        cand = args.dtpp_results_root.resolve()
        if cand.is_dir():
            dtpp_root = cand
        else:
            print(f"Note: DTPP results root not found ({cand}); skipping DTPP curves.")

    plot_grid(
        datasets=tuple(args.datasets),
        surf_archs=args.surf_archs,
        baselines=args.baselines,
        dev_root=dev_root,
        dtpp_root=dtpp_root,
        easytpp_root=easytpp_root,
        out_path=args.output.resolve(),
    )


if __name__ == "__main__":
    main()
