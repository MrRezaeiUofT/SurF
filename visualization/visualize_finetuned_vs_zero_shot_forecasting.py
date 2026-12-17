#!/usr/bin/env python3
"""
Multi-horizon and one-step forecasting visualizations.

Multi-horizon (default):
  2×N grid: top row = RMSE (inter-arrival) vs horizon; bottom row = type accuracy vs horizon.
  Each subplot overlays finetuned vs zero-shot (pretrained on leave-one-out) trajectories,
  and optionally DTPP baselines from dev_v5_amortized/dtpp_results.

One-step:
  2×N grid of bar charts: top row = RMSE (inter); bottom row = type accuracy.
  One bar per model (finetuned, zero-shot, DTPP).

Default paths (SurF src/legacy layout):
  - Finetuned (multi_horizon):
    results/dev_v5_amortized/<arch>/combined_all/forecasting_results/
    multi_horizon/finetuned_best_rmse/<dataset>/
    surf_forecasting_evaluation_separate_finetuned_best_rmse_<dataset>.json
  - Finetuned (one_step):
    results/dev_v5_amortized/<arch>/combined_all/forecasting_results/
    one_step/finetuned_best_rmse/<dataset>/
    benchmark_surf_forecasting_evaluation_finetuned_<dataset>.json
  - Zero-shot (multi_horizon):
    results/masked_training_v5_amortized/<arch>/leave_one_out_<dataset>/
    forecasting_results/multi_horizon/pretrained/<dataset>/
    surf_forecasting_evaluation_separate_<dataset>.json
  - Zero-shot (one_step):
    results/masked_training_v5_amortized/<arch>/leave_one_out_<dataset>/
    forecasting_results/one_step/pretrained/<dataset>/
    benchmark_surf_forecasting_evaluation_<dataset>.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent

DEFAULT_DATASETS = (
    "amazon",
    "earthquake",
    "retweet",
    "stackoverflow",
    "taobao",
    "taxi",
)

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["font.size"] = 14
plt.rcParams["axes.titlesize"] = 16
plt.rcParams["axes.labelsize"] = 14
plt.rcParams["xtick.labelsize"] = 15
plt.rcParams["ytick.labelsize"] = 15
plt.rcParams["legend.fontsize"] = 15

# Finetuned: cool palette, solid lines; distinct marker per arch.
FINETUNED_VARIANT_STYLES: dict[str, tuple[str, str]] = {
    "moe": ("#154360", "o"),  # navy, circle
    "csb": ("#148f77", "P"),  # teal, plus (filled)
    "glq": ("#2471a3", "X"),  # blue, X
}
FINETUNED_FALLBACK_STYLES: tuple[tuple[str, str], ...] = (
    ("#1a5276", "o"),
    ("#117a65", "h"),
    ("#5499c7", "D"),
    ("#5dade2", "v"),
)


def finetuned_style(arch: str, index: int) -> tuple[str, str]:
    if arch in FINETUNED_VARIANT_STYLES:
        return FINETUNED_VARIANT_STYLES[arch]
    return FINETUNED_FALLBACK_STYLES[index % len(FINETUNED_FALLBACK_STYLES)]


# Zero-shot: warm palette, dashed lines; distinct marker per architecture.
ZERO_SHOT_VARIANT_STYLES: dict[str, tuple[str, str]] = {
    "moe": ("#c0392b", "s"),  # red, square
    "csb": ("#e67e22", "^"),  # orange, triangle up
    "glq": ("#8e44ad", "D"),  # purple, diamond
}
ZERO_SHOT_FALLBACK_STYLES: tuple[tuple[str, str], ...] = (
    ("#922b21", "v"),
    ("#d35400", "P"),
    ("#6c3483", "X"),
    ("#117a65", "p"),
)


def zero_shot_style(arch: str, index: int) -> tuple[str, str]:
    if arch in ZERO_SHOT_VARIANT_STYLES:
        return ZERO_SHOT_VARIANT_STYLES[arch]
    return ZERO_SHOT_FALLBACK_STYLES[index % len(ZERO_SHOT_FALLBACK_STYLES)]


# DTPP (single baseline): distinct from finetuned (cool solid) and zero-shot (warm dashed).
DTPP_COLOR = "#1e8449"
DTPP_MARKER = "*"
DTPP_LINESTYLE = "-."

# Baseline model colors (for one-step bar charts)
BASELINE_COLORS: dict[str, str] = {
    "MHP": "#d9534f",
    "RMTPP": "#d95450",
    "NHP": "#c9302c",
    "SAHP": "#ac2925",
    "AttNHP": "#933226",
    "THP": "#7a2620",
    "ODETPP": "#62201b",
    "FullyNN": "#ffc107",
    "IFTPP": "#f0ad4e",
    "DTPP": "#1e8449",
    "NJDTPP": "#159d7f",
    "GRUwE": "#0a7f59",
    "TimesFM": "#04493c",
}


def load_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        with open(path, "r") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return None


def finetuned_eval_path(finetuned_best_rmse_root: Path, dataset: str, forecast_type: str = "multi_horizon") -> Path:
    if forecast_type == "one_step":
        return (
            finetuned_best_rmse_root
            / dataset
            / f"benchmark_surf_forecasting_evaluation_finetuned_{dataset}.json"
        )
    else:
        return (
            finetuned_best_rmse_root
            / dataset
            / f"surf_forecasting_evaluation_separate_finetuned_best_rmse_{dataset}.json"
        )


def finetuned_best_rmse_root(dev_v5_amortized_root: Path, arch: str, forecast_type: str = "multi_horizon") -> Path:
    if forecast_type == "one_step":
        return (
            dev_v5_amortized_root
            / arch
            / "combined_all"
            / "forecasting_results"
            / forecast_type
            / "finetuned"
        )
    else:
        return (
            dev_v5_amortized_root
            / arch
            / "combined_all"
            / "forecasting_results"
            / forecast_type
            / "finetuned_best_rmse"
        )


def zero_shot_eval_path(zero_shot_arch_root: Path, dataset: str, forecast_type: str = "multi_horizon") -> Path:
    """Metrics from leave-one-out pretrained (zero-shot) eval."""
    if forecast_type == "one_step":
        fname = f"benchmark_surf_forecasting_evaluation_{dataset}.json"
    else:
        fname = f"surf_forecasting_evaluation_separate_{dataset}.json"
    return (
        zero_shot_arch_root
        / f"leave_one_out_{dataset}"
        / "forecasting_results"
        / forecast_type
        / "pretrained"
        / dataset
        / fname
    )


def dtpp_eval_path(dtpp_results_root: Path, dataset: str, forecast_type: str = "multi_horizon") -> Path:
    """Per-dataset DTPP surf-style eval under dev_v5_amortized/dtpp_results."""
    if forecast_type == "one_step":
        return (
            dtpp_results_root
            / dataset
            / "one_step_pred_surf_style"
            / "dtpp_surf_style_forecasting_evaluation.json"
        )
    else:
        return (
            dtpp_results_root
            / dataset
            / "multistep_pred_surf_style"
            / "dtpp_surf_style_forecasting_evaluation.json"
        )


def series(data: dict | None, key: str) -> np.ndarray:
    if not data:
        return np.array([])
    raw = data.get(key)
    if not raw:
        return np.array([])
    return np.asarray(raw, dtype=float)


def scalar_value(data: dict | None, key: str) -> float:
    """Extract a single scalar value from the data dict."""
    if not data:
        return 0.0
    val = data.get(key)
    if val is None:
        return 0.0
    return float(val)


def load_baselines_json(path: Path) -> dict[str, dict[str, dict[str, float]]] | None:
    """Load baseline data from JSON. Format: {dataset: {model: {rmse_inter, type_acc}}}."""
    if not path.exists():
        return None
    try:
        with open(path, "r") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return None


def parse_baselines_latex(path: Path) -> dict[str, dict[str, dict[str, float]]] | None:
    """Parse baseline data from LaTeX table. Format: {dataset: {model: {rmse_inter, type_acc}}}."""
    if not path.exists():
        return None
    try:
        with open(path, "r") as f:
            content = f.read()
        
        # Dataset columns in order
        dataset_cols = ["amazon", "retweet", "taxi", "earthquake", "stackoverflow", "taobao"]
        
        result: dict[str, dict[str, dict[str, float]]] = {ds: {} for ds in dataset_cols}
        
        lines = content.split("\n")
        
        in_baselines = False
        for line in lines:
            # Skip before first \midrule
            if "\\midrule" in line:
                in_baselines = True
                continue
            
            # Stop at \bottomrule
            if "\\bottomrule" in line:
                break
            
            # Skip non-data lines and SurF models
            if (not in_baselines or 
                not line.strip() or 
                line.startswith("\\") or
                "SurF" in line or
                "textsc" in line):
                continue
            
            # Parse model row: Model & value & value & ...
            parts = [p.strip() for p in line.split("&")]
            if len(parts) < 7:
                continue
            
            model_name = parts[0].strip()
            if not model_name or model_name.startswith("\\"):
                continue
            
            # Extract RMSE and accuracy from each column
            for col_idx, dataset in enumerate(dataset_cols):
                if col_idx + 1 >= len(parts):
                    continue
                    
                col_data = parts[col_idx + 1].strip()
                
                # Remove LaTeX formatting - be very careful with dagger notation
                # First remove dagger notation in all its forms
                col_data = col_data.replace("$^{\\dagger}$", "")
                col_data = col_data.replace("$^\\dagger$", "")
                col_data = col_data.replace("$^{\\dagger}", "")
                # Then remove textbf, underline, and remaining braces
                col_data = col_data.replace("\\textbf{", "").replace("\\underline{", "")
                col_data = col_data.replace("}", "").replace("{", "")
                col_data = col_data.replace("\\\\", "").strip()
                
                # Skip missing values (marked as --)
                if "--" in col_data:
                    continue
                
                # Parse "RMSE / accuracy" format
                if "/" in col_data:
                    try:
                        rmse_str, acc_str = col_data.split("/")
                        rmse_val = float(rmse_str.strip())
                        acc_val = float(acc_str.strip())
                        result[dataset][model_name] = {"rmse_inter": rmse_val, "type_acc": acc_val}
                    except (ValueError, IndexError):
                        pass
        
        # Debug output
        print(f"Parsed baseline models from LaTeX:")
        for dataset in dataset_cols:
            if result[dataset]:
                models = list(result[dataset].keys())
                print(f"  {dataset}: {models}")
        
        return result if any(result.values()) else None
    except (OSError, ValueError):
        return None


def plot_one_step_bars(
    datasets: tuple[str, ...],
    finetuned_arch_roots: list[tuple[str, Path]],
    zero_shot_arch_roots: list[tuple[str, Path]],
    out_path: Path,
    *,
    dtpp_results_root: Path | None = None,
    baselines_data: dict[str, dict[str, dict[str, float]]] | None = None,
    baseline_models: list[str] | None = None,
    include_zero_shot: bool = True,
) -> None:
    """Bar chart visualization for one-step forecasting predictions."""
    n = len(datasets)
    fig, axes = plt.subplots(2, n, figsize=(4 * n, 6), sharex=False, sharey=False)
    if n == 1:
        axes = np.array([[axes[0]], [axes[1]]])

    for col, ds in enumerate(datasets):
        ax0 = axes[0, col]
        ax1 = axes[1, col]

        # Collect all models and values for this dataset
        models_rmse = []
        rmse_values = []
        rmse_colors = []

        models_acc = []
        acc_values = []
        acc_colors = []

        # Finetuned models
        for fi, (arch, ft_root) in enumerate(finetuned_arch_roots):
            ft = load_json(finetuned_eval_path(ft_root, ds, "one_step"))
            color_ft, _ = finetuned_style(arch, fi)
            rmse_val = scalar_value(ft, "rmse_inter")
            acc_val = scalar_value(ft, "type_acc")
            # For one-step, SurF model accuracy values are 0-1 and need to be multiplied by 100
            if acc_val > 0 and acc_val < 1:
                acc_val *= 100
            if rmse_val > 0:
                models_rmse.append(f"FT-{arch}")
                rmse_values.append(rmse_val)
                rmse_colors.append(color_ft)
            if acc_val > 0:
                models_acc.append(f"FT-{arch}")
                acc_values.append(acc_val)
                acc_colors.append(color_ft)

        # Zero-shot models
        if include_zero_shot:
            for zi, (arch, zs_root) in enumerate(zero_shot_arch_roots):
                zs = load_json(zero_shot_eval_path(zs_root, ds, "one_step"))
                color_zs, _ = zero_shot_style(arch, zi)
                rmse_val = scalar_value(zs, "rmse_inter")
                acc_val = scalar_value(zs, "type_acc")
                if rmse_val > 0:
                    models_rmse.append(f"ZS-{arch}")
                    rmse_values.append(rmse_val)
                    rmse_colors.append(color_zs)
                if acc_val > 0:
                    models_acc.append(f"ZS-{arch}")
                    acc_values.append(acc_val)
                    acc_colors.append(color_zs)

        # DTPP baseline (for one_step, comes from baselines_data, not dtpp_results_root)
        # So we skip it here and let it be added with baseline models below
        
        # Add baseline models from JSON if provided
        if baselines_data and ds in baselines_data:
            ds_baselines = baselines_data[ds]
            models_to_plot = baseline_models if baseline_models else list(ds_baselines.keys())
            print(f"  Dataset {ds}: models_to_plot={models_to_plot}, available={list(ds_baselines.keys())}")
            for model_name in models_to_plot:
                if model_name in ds_baselines:
                    model_data = ds_baselines[model_name]
                    rmse_val = float(model_data.get("rmse_inter", 0))
                    acc_val = float(model_data.get("type_acc", 0))
                    color = BASELINE_COLORS.get(model_name, "#808080")
                    if rmse_val > 0:
                        models_rmse.append(model_name)
                        rmse_values.append(rmse_val)
                        rmse_colors.append(color)
                    if acc_val > 0:
                        models_acc.append(model_name)
                        acc_values.append(acc_val)
                        acc_colors.append(color)

        # Plot RMSE bars
        if models_rmse:
            x_pos = np.arange(len(models_rmse))
            ax0.bar(x_pos, rmse_values, color=rmse_colors, alpha=0.8, edgecolor="black", linewidth=1.5)
            ax0.set_xticks(x_pos)
            ax0.set_xticklabels(models_rmse, rotation=45, ha="right")
            ax0.set_ylabel("RMSE (inter-arrival)")
            ax0.grid(True, axis="y", alpha=0.35, linestyle="-")
            ax0.spines["top"].set_visible(False)
            ax0.spines["right"].set_visible(False)

        # Plot accuracy bars
        if models_acc:
            x_pos = np.arange(len(models_acc))
            ax1.bar(x_pos, acc_values, color=acc_colors, alpha=0.8, edgecolor="black", linewidth=1.5)
            ax1.set_xticks(x_pos)
            ax1.set_xticklabels(models_acc, rotation=45, ha="right")
            ax1.set_ylabel("Type accuracy")
            ax1.grid(True, axis="y", alpha=0.35, linestyle="-")
            ax1.spines["top"].set_visible(False)
            ax1.spines["right"].set_visible(False)

        ax0.set_title(ds, fontweight="bold")

    axes[0, 0].set_ylabel("RMSE (inter-arrival)")
    axes[1, 0].set_ylabel("Type accuracy")

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_grid(
    datasets: tuple[str, ...],
    finetuned_arch_roots: list[tuple[str, Path]],
    zero_shot_arch_roots: list[tuple[str, Path]],
    out_path: Path,
    *,
    dtpp_results_root: Path | None = None,
    forecast_type: str = "multi_horizon",
    rmse_key: str = "rmse_inter_time_per_horizon",
    acc_key: str = "type_acc_per_horizon",
) -> None:
    n = len(datasets)
    fig, axes = plt.subplots(2, n, figsize=(3.2 * n, 5.2), sharex=False, sharey=False)
    if n == 1:
        axes = np.array([[axes[0]], [axes[1]]])

    fill_ft = "#5dade2"
    n_ft = len(finetuned_arch_roots)

    for col, ds in enumerate(datasets):
        ax0 = axes[0, col]
        ax1 = axes[1, col]

        for fi, (arch, ft_root) in enumerate(finetuned_arch_roots):
            ft = load_json(finetuned_eval_path(ft_root, ds, forecast_type))
            color_ft, marker_ft = finetuned_style(arch, fi)
            y_ft_rmse = series(ft, rmse_key)
            y_ft_acc = series(ft, acc_key)
            x_ft = np.arange(1, len(y_ft_rmse) + 1)
            x_ft_a = np.arange(1, len(y_ft_acc) + 1)
            leg_ft = f"Finetuned ({arch})" if col == 0 else None
            if len(y_ft_rmse):
                if n_ft == 1:
                    ax0.fill_between(x_ft, 0, y_ft_rmse, color=fill_ft, alpha=0.35, linewidth=0)
                ax0.plot(
                    x_ft,
                    y_ft_rmse,
                    color=color_ft,
                    marker=marker_ft,
                    markersize=7,
                    linewidth=2.4,
                    linestyle="-",
                    label=leg_ft,
                )
            if len(y_ft_acc):
                ax1.plot(
                    x_ft_a,
                    y_ft_acc,
                    color=color_ft,
                    marker=marker_ft,
                    markersize=7,
                    linewidth=2.4,
                    linestyle="-",
                    label=leg_ft,
                )

        for zi, (arch, zs_root) in enumerate(zero_shot_arch_roots):
            zs = load_json(zero_shot_eval_path(zs_root, ds, forecast_type))
            color_zs, marker_zs = zero_shot_style(arch, zi)
            y_zs_rmse = series(zs, rmse_key)
            y_zs_acc = series(zs, acc_key)
            x_zs = np.arange(1, len(y_zs_rmse) + 1)
            x_zs_a = np.arange(1, len(y_zs_acc) + 1)
            leg = f"Zero-shot ({arch})" if col == 0 else None
            if len(y_zs_rmse):
                ax0.plot(
                    x_zs,
                    y_zs_rmse,
                    color=color_zs,
                    marker=marker_zs,
                    markersize=7,
                    linewidth=2.4,
                    linestyle="--",
                    label=leg,
                )
            # if len(y_zs_acc):
            #     ax1.plot(
            #         x_zs_a,
            #         y_zs_acc,
            #         color=color_zs,
            #         marker=marker_zs,
            #         markersize=7,
            #         linewidth=2.4,
            #         linestyle="--",
            #         label=leg,
            #     )

        if dtpp_results_root is not None:
            dtpp = load_json(dtpp_eval_path(dtpp_results_root, ds, forecast_type))
            y_d_rmse = series(dtpp, rmse_key)
            y_d_acc = series(dtpp, acc_key)
            x_d = np.arange(1, len(y_d_rmse) + 1)
            x_d_a = np.arange(1, len(y_d_acc) + 1)
            leg_d = "DTPP" if col == 0 else None
            if len(y_d_rmse):
                ax0.plot(
                    x_d,
                    y_d_rmse,
                    color=DTPP_COLOR,
                    marker=DTPP_MARKER,
                    markersize=9,
                    linewidth=2.4,
                    linestyle=DTPP_LINESTYLE,
                    label=leg_d,
                )
            if len(y_d_acc):
                ax1.plot(
                    x_d_a,
                    y_d_acc,
                    color=DTPP_COLOR,
                    marker=DTPP_MARKER,
                    markersize=9,
                    linewidth=2.4,
                    linestyle=DTPP_LINESTYLE,
                    label=leg_d,
                )

        ax0.set_title(ds, fontweight="bold")
        ax0.grid(True, axis="y", alpha=0.35, linestyle="-")
        ax0.spines["top"].set_visible(False)
        ax0.spines["right"].set_visible(False)

        ax1.grid(True, axis="y", alpha=0.35, linestyle="-")
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)
        ax1.set_xlabel("Forecasting horizon (step)")

    axes[0, 0].set_ylabel("RMSE")
    axes[1, 0].set_ylabel("Type accuracy")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    if not handles:
        handles, labels = axes[1, 0].get_legend_handles_labels()
    n_leg = max(1, len(handles))
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=n_leg,
        frameon=False,
        bbox_to_anchor=(0.5, 1.02),
        fontsize=plt.rcParams["legend.fontsize"],
    )

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(
        description=(
            "Line plots: finetuned (combined_all finetuned_best_rmse) vs zero-shot "
            "(masked_training leave-one-out multi_horizon/pretrained separate eval)."
        )
    )
    p.add_argument(
        "--forecast-type",
        choices=["multi_horizon", "one_step"],
        default="multi_horizon",
        help="Visualization type: multi_horizon (line plots) or one_step (bar charts) (default: multi_horizon).",
    )
    p.add_argument(
        "--dev-v5-amortized-root",
        type=Path,
        default=SCRIPT_DIR / "results/dev_v5_amortized",
        help="Parent of per-arch combined_all runs (moe, csb, glq, ...).",
    )
    p.add_argument(
        "--finetuned-archs",
        nargs="*",
        default=["moe", "csb", "glq"],
        help="Architectures under --dev-v5-amortized-root for finetuned curves (default: moe csb glq).",
    )
    p.add_argument(
        "--masked-training-root",
        type=Path,
        default=SCRIPT_DIR / "results/masked_training_v5_amortized",
        help="Parent folder containing per-architecture subdirs (moe, csb, glq, ...).",
    )
    p.add_argument(
        "--zero-shot-archs",
        nargs="*",
        default=["moe", "csb", "glq"],
        help="Subdirectory names under --masked-training-root for zero-shot curves (default: moe csb glq).",
    )
    p.add_argument(
        "--dtpp-results-root",
        type=Path,
        default=SCRIPT_DIR / "results/dev_v5_amortized/dtpp_results",
        help=(
            "Folder with per-dataset multistep_pred_surf_style/dtpp_surf_style_forecasting_evaluation.json; "
            "set to a non-existent path to omit DTPP curves."
        ),
    )
    p.add_argument(
        "--no-dtpp",
        action="store_true",
        help="Do not plot DTPP baselines even if --dtpp-results-root exists.",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=SCRIPT_DIR.parent
        / "Figures"
        / "comparison_finetuned_vs_zero_shot_rmse_and_type_acc_per_horizon.png",
        help="Output PNG path.",
    )
    p.add_argument(
        "--datasets",
        nargs="*",
        default=list(DEFAULT_DATASETS),
        help=f"Datasets and column order (default: {', '.join(DEFAULT_DATASETS)})",
    )
    p.add_argument(
        "--baselines-json",
        type=Path,
        default=None,
        help="(One-step only) JSON file with baseline model data: {dataset: {model: {rmse_inter, type_acc}}}.",
    )
    p.add_argument(
        "--baselines-latex",
        type=Path,
        default=SCRIPT_DIR.parent / "baselines" / "baselines_latex.txt",
        help="(One-step only) LaTeX file with baseline model table (default: baselines_latex.txt in SurF/baselines/).",
    )
    p.add_argument(
        "--baselines",
        nargs="*",
        default=None,
        help="(One-step only) Baseline models to include (e.g., RMTPP NHP DTPP). If omitted, all from JSON are included.",
    )
    p.add_argument(
        "--no-zero-shot",
        action="store_true",
        help="(One-step only) Exclude zero-shot models from the bar chart.",
    )
    args = p.parse_args()

    dev_root = args.dev_v5_amortized_root.resolve()
    masked_root = args.masked_training_root.resolve()
    out = args.output.resolve()

    finetuned_pairs: list[tuple[str, Path]] = [
        (arch, finetuned_best_rmse_root(dev_root, arch, args.forecast_type)) for arch in args.finetuned_archs
    ]
    zero_shot_pairs: list[tuple[str, Path]] = [
        (arch, (masked_root / arch).resolve()) for arch in args.zero_shot_archs
    ]

    for arch, ft_root in finetuned_pairs:
        missing_ft = [ds for ds in args.datasets if not finetuned_eval_path(ft_root, ds, args.forecast_type).exists()]
        if missing_ft:
            print(
                f"Warning: missing finetuned ({arch}) evaluation files for:",
                ", ".join(missing_ft),
            )
    for arch, zs_root in zero_shot_pairs:
        missing_zs = [ds for ds in args.datasets if not zero_shot_eval_path(zs_root, ds, args.forecast_type).exists()]
        if missing_zs:
            print(
                f"Warning: missing zero-shot ({arch}) evaluation files for:",
                ", ".join(missing_zs),
            )

    dtpp_root: Path | None = None
    # Only load DTPP from filesystem for multi_horizon; one_step gets it from baselines
    if not args.no_dtpp and args.forecast_type == "multi_horizon":
        cand = args.dtpp_results_root.resolve()
        if cand.is_dir():
            dtpp_root = cand
            missing_dtpp = [ds for ds in args.datasets if not dtpp_eval_path(dtpp_root, ds, args.forecast_type).exists()]
            if missing_dtpp:
                print("Warning: missing DTPP evaluation files for:", ", ".join(missing_dtpp))
        else:
            print(f"Note: DTPP results root not found ({cand}); skipping DTPP curves.")

    baselines_data = None
    if args.forecast_type == "one_step":
        # Try LaTeX file first
        if args.baselines_latex and args.baselines_latex.exists():
            baselines_data = parse_baselines_latex(args.baselines_latex)
            if baselines_data:
                print(f"Loaded baselines from {args.baselines_latex}")
        # Fall back to JSON if LaTeX not available
        elif args.baselines_json:
            baselines_data = load_baselines_json(args.baselines_json)
            if baselines_data:
                print(f"Loaded baselines from {args.baselines_json}")

    if args.forecast_type == "one_step":
        plot_one_step_bars(
            tuple(args.datasets),
            finetuned_pairs,
            zero_shot_pairs,
            out,
            dtpp_results_root=dtpp_root,
            baselines_data=baselines_data,
            baseline_models=args.baselines,
            include_zero_shot=not args.no_zero_shot,
        )
    else:
        plot_grid(
            tuple(args.datasets),
            finetuned_pairs,
            zero_shot_pairs,
            out,
            dtpp_results_root=dtpp_root,
            forecast_type=args.forecast_type,
        )
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()