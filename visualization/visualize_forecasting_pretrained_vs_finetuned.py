#!/usr/bin/env python3
"""
Visualize pretrained vs finetuned FORECASTING results across time horizons and datasets.

Uses only:
  - forecasting_results/pretrained/<dataset>/surf_forecasting_evaluation_separate_<dataset>.json
  - forecasting_results/finetuned/<dataset>/surf_forecasting_evaluation_separate_finetuned_<dataset>.json

Produces only:
  - RMSE (time): one figure, one subplot per dataset, bar chart vs forecasting horizon
    (Pretrained vs Finetuned).
  - Type accuracy: same layout.
  - Aggregated: one figure, one subplot per dataset, bar charts for RMSE and Type accuracy
    averaged over time horizons (Pretrained vs Finetuned).
"""

import argparse
import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

SCRIPT_DIR = Path(__file__).resolve().parent
EXPERIMENT_BASE = SCRIPT_DIR / "losses_experiment_dev1"
OUTPUT_SUBDIR = "forecasting_pretrained_vs_finetuned_plots"

# Global plotting style for publication-quality figures (larger for paper)
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["font.size"] = 12
plt.rcParams["axes.titlesize"] = 14
plt.rcParams["axes.labelsize"] = 12
plt.rcParams["legend.fontsize"] = 11
plt.rcParams["figure.titlesize"] = 16

# All per-horizon keys present in surf_forecasting_evaluation_separate_*.json
HORIZON_KEYS = [
    ("mae_time_per_horizon",       "MAE (cumulative abs time)"),
    ("rmse_time_per_horizon",      "RMSE (cumulative abs time)"),
    ("mae_inter_time_per_horizon", "MAE (inter-arrival)"),
    ("rmse_inter_time_per_horizon","RMSE (inter-arrival)"),
    ("type_acc_per_horizon",       "Type accuracy"),
]
# Metrics actually plotted:
#   rmse_inter_time_per_horizon  — per-step inter-arrival RMSE (most informative for model comparison)
#   rmse_time_per_horizon        — cumulative absolute-time RMSE (grows monotonically, shown for reference)
#   type_acc_per_horizon         — type prediction accuracy per step
PLOT_KEYS = [
    ("rmse_inter_time_per_horizon", "RMSE — inter-arrival time (per step)", "RMSE (inter-arrival)"),
    ("rmse_time_per_horizon",       "RMSE — cumulative absolute time",       "RMSE (cumulative)"),
    ("type_acc_per_horizon",        "Type accuracy",                          "Type accuracy"),
]


def _infer_forecast_results_subdir(exp_path: Path) -> str:
    """Infer one_step vs multi_horizon from experiment config (aligns with forecast.py)."""
    config_path = exp_path / "config.json"
    if not config_path.exists():
        return "one_step"
    try:
        with open(config_path, "r") as f:
            cfg = json.load(f)
        mode = cfg.get("forecast_mode", "one_step")
        fc_horizon = cfg.get("forecast_loss_horizon", 1)
        return "one_step" if (mode == "one_step" or fc_horizon == 1) else "multi_horizon"
    except (IOError, TypeError, KeyError):
        return "one_step"


def load_json_safe(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        with open(path, "r") as f:
            data = json.load(f)
        return data if data else None
    except (json.JSONDecodeError, IOError):
        return None


def load_separate_forecasting(
    exp_path: Path,
    dataset: str,
    finetuned: bool,
    finetuned_subdir: str = "finetuned",
    forecast_results_subdir: str = "",
) -> dict | None:
    base = exp_path / "forecasting_results"
    if forecast_results_subdir:
        base = base / forecast_results_subdir
    if finetuned:
        path = base / finetuned_subdir / dataset / f"surf_forecasting_evaluation_separate_{finetuned_subdir}_{dataset}.json"
    else:
        path = base / "pretrained" / dataset / f"surf_forecasting_evaluation_separate_{dataset}.json"
    return load_json_safe(path)


def get_datasets_with_both_results(
    exp_path: Path, finetuned_subdir: str = "finetuned", forecast_results_subdir: str = ""
) -> list[str]:
    """Return list of datasets that have both pretrained and finetuned separate evaluation."""
    base = exp_path / "forecasting_results"
    if forecast_results_subdir:
        base = base / forecast_results_subdir
    pre_dir = base / "pretrained"
    fin_dir = base / finetuned_subdir
    if not pre_dir.exists() or not fin_dir.exists():
        return []
    pre_datasets = {d.name for d in pre_dir.iterdir() if d.is_dir()}
    fin_datasets = {d.name for d in fin_dir.iterdir() if d.is_dir()}
    common = sorted(pre_datasets & fin_datasets)
    out = []
    for ds in common:
        pre_data = load_separate_forecasting(
            exp_path, ds, finetuned=False, finetuned_subdir=finetuned_subdir,
            forecast_results_subdir=forecast_results_subdir
        )
        fin_data = load_separate_forecasting(
            exp_path, ds, finetuned=True, finetuned_subdir=finetuned_subdir,
            forecast_results_subdir=forecast_results_subdir
        )
        # Accept a dataset if either the cumulative or inter-arrival RMSE key is present
        # (older result files may only have the cumulative key).
        has_pre = pre_data and (pre_data.get("mae_time_per_horizon") or pre_data.get("rmse_inter_time_per_horizon"))
        has_fin = fin_data and (fin_data.get("mae_time_per_horizon") or fin_data.get("rmse_inter_time_per_horizon"))
        if has_pre and has_fin:
            out.append(ds)
    return out


def plot_metric_by_horizon_per_dataset(
    datasets: list[str],
    pretrained_per_ds: dict[str, list],
    finetuned_per_ds: dict[str, list],
    metric_key: str,
    metric_title: str,
    ylabel: str,
    save_path: Path,
    experiment_name: str,
) -> None:
    """One figure per metric: one subplot per dataset. In each subplot, bar chart of
    metric vs forecasting horizon (grouped bars: Pretrained vs Finetuned)."""
    n_h = 0
    for ds in datasets:
        p = pretrained_per_ds.get(ds) or []
        f = finetuned_per_ds.get(ds) or []
        n_h = max(n_h, len(p), len(f))
    if n_h == 0:
        return

    def pad_to(vals: list, length: int) -> np.ndarray:
        a = np.array(vals[:length], dtype=float)
        if len(a) < length:
            a = np.resize(a, length)
            a[len(vals):] = np.nan
        return a

    n_ds = len(datasets)
    n_cols = 3
    n_rows = (n_ds + n_cols - 1) // n_cols
    # sharex so all subplots have aligned horizon axis
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4.5 * n_rows), sharex=True)
    if n_ds == 1:
        axes = np.array([axes])
    axes = axes.flatten()
    x_horizons = 1 + np.arange(n_h)
    width = 0.35

    # Color by horizon index (use a bright colormap).
    # matplotlib.colormaps is the modern API (3.5+); fall back to the
    # deprecated get_cmap for older versions to avoid ImportError.
    try:
        cmap = matplotlib.colormaps["plasma"].resampled(n_h)
    except AttributeError:
        cmap = matplotlib.cm.get_cmap("plasma", n_h)  # type: ignore[attr-defined]
    horizon_colors = [cmap(i) for i in range(n_h)]

    for idx, dataset in enumerate(datasets):
        ax = axes[idx]
        p_vals = pad_to(pretrained_per_ds.get(dataset) or [], n_h)
        f_vals = pad_to(finetuned_per_ds.get(dataset) or [], n_h)
        # Both models share the same horizon color; hatch differentiates Pretrained vs Finetuned.
        colors = horizon_colors
        bars1 = ax.bar(
            x_horizons - width / 2,
            p_vals,
            width,
            color=colors,
            hatch=None,
            edgecolor="black",
            linewidth=0.4,
            alpha=0.95,
        )
        bars2 = ax.bar(
            x_horizons + width / 2,
            f_vals,
            width,
            color=colors,
            hatch="///",
            edgecolor="black",
            linewidth=0.4,
            alpha=0.95,
        )
        # Only bottom-row axes show x-label; others hide to reduce clutter
        if idx // n_cols == n_rows - 1:
            ax.set_xlabel("Forecasting Horizon")
        # Only leftmost column shows y-label; others omit it
        if idx % n_cols == 0:
            ax.set_ylabel(ylabel)
        else:
            ax.set_ylabel("")
        ax.set_title(dataset)
        ax.set_xticks(x_horizons)
        ax.autoscale(axis="y")
        ax.grid(True, alpha=0.3, axis="y")
        # Annotate bar values above bars
        for b in bars1:
            v = b.get_height()
            if not np.isnan(v) and np.isfinite(v):
                ax.annotate(
                    f"{v:.2g}",
                    xy=(b.get_x() + b.get_width() / 2, v),
                    ha="center",
                    va="bottom",
                    fontsize=9,
                    rotation=0,
                )
        for b in bars2:
            v = b.get_height()
            if not np.isnan(v) and np.isfinite(v):
                ax.annotate(
                    f"{v:.2g}",
                    xy=(b.get_x() + b.get_width() / 2, v),
                    ha="center",
                    va="bottom",
                    fontsize=9,
                    rotation=0,
                )
    for j in range(n_ds, len(axes)):
        axes[j].set_visible(False)
    # Figure-level legend for models (Pretrained vs Finetuned)
    model_patches = [
        Patch(facecolor="grey", edgecolor="black", hatch=None, label="Pretrained"),
        Patch(facecolor="grey", edgecolor="black", hatch="///", label="Finetuned"),
    ]
    fig.legend(
        handles=model_patches,
        loc="upper center",
        ncol=2,
        frameon=False,
    )

    plt.tight_layout(rect=[0.02, 0.02, 1, 0.96])
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def _compute_metric_averages(
    datasets: list[str],
    by_metric: dict[str, tuple[dict[str, list], dict[str, list]]],
    metric_key: str,
) -> tuple[dict[str, float], dict[str, float]]:
    """Return per-dataset averages over horizons for a given metric key."""
    pre_avg: dict[str, float] = {}
    fin_avg: dict[str, float] = {}
    for dataset in datasets:
        pre_list = by_metric[metric_key][0].get(dataset) or []
        fin_list = by_metric[metric_key][1].get(dataset) or []
        pre_avg[dataset] = float(np.nanmean(pre_list)) if pre_list else np.nan
        fin_avg[dataset] = float(np.nanmean(fin_list)) if fin_list else np.nan
    return pre_avg, fin_avg


def plot_summary_averaged_over_horizons(
    datasets: list[str],
    by_metric: dict[str, tuple[dict[str, list], dict[str, list]]],
    save_dir: Path,
    experiment_name: str,
) -> None:
    """Single figure with 2×N subplots: top row RMSE(avg), bottom row type-accuracy(avg).

    Styling matches per-horizon plots: Pretrained = solid color, Finetuned = same color
    with hatch.
    """
    width = 0.35
    # Use per-step inter-arrival RMSE for the summary (more informative than cumulative);
    # fall back to cumulative rmse_time_per_horizon if the key is absent (older results).
    rmse_key = "rmse_inter_time_per_horizon"
    acc_key = "type_acc_per_horizon"
    rmse_pre, rmse_fin = _compute_metric_averages(datasets, by_metric, rmse_key)
    # If all values are NaN (key missing), fall back to cumulative metric
    if all(np.isnan(v) for v in rmse_pre.values()):
        rmse_key = "rmse_time_per_horizon"
        rmse_pre, rmse_fin = _compute_metric_averages(datasets, by_metric, rmse_key)
    acc_pre, acc_fin = _compute_metric_averages(datasets, by_metric, acc_key)

    n_ds = len(datasets)
    fig, axes = plt.subplots(2, n_ds, figsize=(3 * n_ds, 2 * 3.5))
    if n_ds == 1:
        axes = np.array([[axes[0]], [axes[1]]])
    x = np.arange(1)  # single category per subplot

    # Colors consistent with original per-horizon legend
    pre_color = "steelblue"
    fin_color = "coral"

    for col, dataset in enumerate(datasets):
        # Row 0: RMSE
        ax_rmse = axes[0, col]
        p_rmse = [rmse_pre.get(dataset, np.nan)]
        f_rmse = [rmse_fin.get(dataset, np.nan)]
        ax_rmse.bar(
            x - width / 2,
            p_rmse,
            width,
            label="Pretrained",
            color=pre_color,
            edgecolor="black",
            linewidth=0.4,
            alpha=0.95,
        )
        ax_rmse.bar(
            x + width / 2,
            f_rmse,
            width,
            label="Finetuned",
            color=fin_color,
            edgecolor="black",
            linewidth=0.4,
            hatch="///",
            alpha=0.95,
        )
        ax_rmse.set_xticks(x)
        ax_rmse.set_xticklabels(["RMSE\n(inter-arrival)"])
        if col == 0:
            ax_rmse.set_ylabel("Value (avg over horizons)")
        ax_rmse.set_title(dataset)
        ax_rmse.grid(True, alpha=0.3, axis="y")
        ax_rmse.autoscale(axis="y")

        # Row 1: Type accuracy
        ax_acc = axes[1, col]
        p_acc = [acc_pre.get(dataset, np.nan)]
        f_acc = [acc_fin.get(dataset, np.nan)]
        ax_acc.bar(
            x - width / 2,
            p_acc,
            width,
            label="Pretrained",
            color=pre_color,
            edgecolor="black",
            linewidth=0.4,
            alpha=0.95,
        )
        ax_acc.bar(
            x + width / 2,
            f_acc,
            width,
            label="Finetuned",
            color=fin_color,
            edgecolor="black",
            linewidth=0.4,
            hatch="///",
            alpha=0.95,
        )
        ax_acc.set_xticks(x)
        ax_acc.set_xticklabels(["Type accuracy"])
        if col == 0:
            ax_acc.set_ylabel("Value (avg over horizons)")
        ax_acc.grid(True, alpha=0.3, axis="y")
        ax_acc.autoscale(axis="y")

    # Hide any unused axes (in case grid > datasets)
    for row in range(2):
        for col in range(n_ds, axes.shape[1]):
            axes[row, col].set_visible(False)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False)
    plt.tight_layout(rect=[0.02, 0.02, 1, 0.96])
    out_path = save_dir / "comparison_averaged_over_horizons.png"
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def process_experiment_dir(
    exp_path: Path,
    finetuned_subdir: str = "finetuned",
    forecast_results_subdir: str = "",
    output_suffix: str = "",
) -> None:
    experiment_name = exp_path.name
    datasets = get_datasets_with_both_results(
        exp_path, finetuned_subdir=finetuned_subdir,
        forecast_results_subdir=forecast_results_subdir
    )
    if not datasets:
        print(f"  Skip {experiment_name}: no dataset with both pretrained and finetuned separate evaluation")
        return

    # Apply optional suffix so different comparison runs (e.g. finetuned_best_rmse vs
    # finetuned) land in separate output directories and don't overwrite each other.
    out_subdir = OUTPUT_SUBDIR + (f"_{output_suffix}" if output_suffix else "")
    out_dir = exp_path / out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    # Stale PNGs from a previous run are removed so the directory always reflects
    # the current data.  trajectory_* files are kept (they come from a separate script).
    keep = {
        "comparison_rmse_inter_time_per_horizon.png",
        "comparison_rmse_time_per_horizon.png",
        "comparison_type_acc_per_horizon.png",
        "comparison_averaged_over_horizons.png",
    }
    for f in out_dir.glob("*.png"):
        if f.name not in keep and not f.name.startswith("trajectories_"):
            try:
                f.unlink()
            except OSError:
                pass

    # Collect per-horizon arrays per dataset
    by_metric: dict[str, tuple[dict[str, list], dict[str, list]]] = {}
    for key, _ in HORIZON_KEYS:
        by_metric[key] = ({}, {})

    for dataset in datasets:
        pre_data = load_separate_forecasting(
            exp_path, dataset, finetuned=False, finetuned_subdir=finetuned_subdir,
            forecast_results_subdir=forecast_results_subdir
        )
        fin_data = load_separate_forecasting(
            exp_path, dataset, finetuned=True, finetuned_subdir=finetuned_subdir,
            forecast_results_subdir=forecast_results_subdir
        )
        if not pre_data or not fin_data:
            continue
        for key, _ in HORIZON_KEYS:
            by_metric[key][0][dataset] = pre_data.get(key) or []
            by_metric[key][1][dataset] = fin_data.get(key) or []

    # RMSE and Type accuracy: one subplot per dataset, bars = metric vs horizon (Pretrained vs Finetuned)
    for key, title, ylabel in PLOT_KEYS:
        plot_metric_by_horizon_per_dataset(
            datasets,
            by_metric[key][0],
            by_metric[key][1],
            key,
            title,
            ylabel,
            save_path=out_dir / f"comparison_{key}.png",
            experiment_name=experiment_name,
        )

    # Aggregated: two figures (RMSE and type accuracy) averaged over horizons
    plot_summary_averaged_over_horizons(
        datasets,
        by_metric,
        save_dir=out_dir,
        experiment_name=experiment_name,
    )

    print(f"  {experiment_name}: {len(datasets)} datasets -> {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize pretrained vs finetuned forecasting results.")
    parser.add_argument(
        "-p", "--path", "--experiment-dir",
        type=Path,
        dest="experiment_dir",
        default=None,
        help="Single experiment directory to process (e.g. results/moe_result_new_2). If not set, uses all subdirs of the default experiment base.",
    )
    parser.add_argument(
        "--finetuned-subdir",
        type=str,
        default="finetuned",
        help="Subdir under forecasting_results for finetuned results (default: finetuned). Options: finetuned, finetuned_best_rmse, finetuned_best_acc.",
    )
    parser.add_argument(
        "--forecast-results-subdir",
        type=str,
        default="auto",
        help="Subdir under forecasting_results: 'auto' (infer from config), 'one_step', 'multi_horizon', or '' for forecasting_results/pretrained/ directly.",
    )
    parser.add_argument(
        "--output-suffix",
        type=str,
        default="",
        help="Suffix for visualization output dir (e.g. finetuned_best_rmse -> forecasting_pretrained_vs_finetuned_plots_finetuned_best_rmse).",
    )
    args = parser.parse_args()

    if args.experiment_dir is not None:
        exp_dir = Path(args.experiment_dir).resolve()
        if not exp_dir.is_dir():
            print(f"Experiment dir not found or not a directory: {exp_dir}")
            return
        experiment_base = exp_dir.parent
        dirs = [exp_dir]
        print(f"Using single experiment dir: {exp_dir}")
    else:
        experiment_base = EXPERIMENT_BASE
        if not experiment_base.exists():
            print(f"Experiment base not found: {experiment_base}")
            return
        dirs = sorted([d for d in experiment_base.iterdir() if d.is_dir() and not d.name.startswith(".")])
        print(f"Found {len(dirs)} experiment dirs. Using forecasting_results (pretrained vs finetuned) by horizon and dataset.")

    for exp_path in dirs:
        subdir = args.forecast_results_subdir
        if subdir == "auto":
            subdir = _infer_forecast_results_subdir(exp_path)
        elif subdir:
            pass  # use as-is
        else:
            subdir = ""
        process_experiment_dir(
            exp_path,
            finetuned_subdir=args.finetuned_subdir,
            forecast_results_subdir=subdir,
            output_suffix=args.output_suffix,
        )
    print("Done.")


if __name__ == "__main__":
    main()
