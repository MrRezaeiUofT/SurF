#!/usr/bin/env python3
"""
Visualize pretrained vs finetuned ONE-STEP forecasting benchmark results.

Reads benchmark JSON files under paths like:
  - BASE_PATH/forecasting_results/one_step/pretrained/<dataset>/benchmark_surf_forecasting_evaluation_<dataset>.json
  - BASE_PATH/forecasting_results/one_step/<finetuned_subdir>/<dataset>/benchmark_surf_forecasting_evaluation_<finetuned_subdir>_<dataset>.json

Also supports compact legacy-like layouts such as:
  - BASE_PATH/forecasting_results/one_steppretrained/<dataset>/...
  - BASE_PATH/forecasting_results/one_stepfinetuned/<dataset>/...

Produces:
  - Per-metric figures (RMSE inter-arrival, MAE inter-arrival, type accuracy),
    one subplot per dataset with Pretrained vs Finetuned bars.
  - Aggregated weighted summary over datasets.
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
EXPERIMENT_BASE = SCRIPT_DIR / "losses_experiment_dev1"
OUTPUT_SUBDIR = "one_step_pretrained_vs_finetuned_plots"

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["font.size"] = 12
plt.rcParams["axes.titlesize"] = 14
plt.rcParams["axes.labelsize"] = 12
plt.rcParams["legend.fontsize"] = 11
plt.rcParams["figure.titlesize"] = 16

PLOT_KEYS = [
    ("rmse_inter", "RMSE (inter-arrival, one-step)", "RMSE"),
    ("mae_inter", "MAE (inter-arrival, one-step)", "MAE"),
    ("type_acc", "Type Accuracy (one-step)", "Type accuracy"),
]


def _infer_forecast_results_subdir(exp_path: Path) -> str:
    """Infer one_step vs multi_horizon from config; one-step script defaults to one_step."""
    config_path = exp_path / "config.json"
    if not config_path.exists():
        return "one_step"
    try:
        with open(config_path, "r") as f:
            cfg = json.load(f)
        mode = cfg.get("forecast_mode", "one_step")
        fc_horizon = cfg.get("forecast_loss_horizon", 1)
        return "one_step" if (mode == "one_step" or fc_horizon == 1) else "multi_horizon"
    except (IOError, TypeError, KeyError, json.JSONDecodeError):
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


def _candidate_pretrained_roots(exp_path: Path, forecast_results_subdir: str) -> list[Path]:
    fr = exp_path / "forecasting_results"
    roots: list[Path] = []
    if forecast_results_subdir:
        roots.append(fr / forecast_results_subdir / "pretrained")
        roots.append(fr / f"{forecast_results_subdir}pretrained")
    roots.append(fr / "pretrained")

    out: list[Path] = []
    seen = set()
    for p in roots:
        if p not in seen:
            out.append(p)
            seen.add(p)
    return out


def _candidate_finetuned_roots(exp_path: Path, finetuned_subdir: str, forecast_results_subdir: str) -> list[Path]:
    fr = exp_path / "forecasting_results"
    roots: list[Path] = []
    if forecast_results_subdir:
        roots.append(fr / forecast_results_subdir / finetuned_subdir)
        roots.append(fr / f"{forecast_results_subdir}{finetuned_subdir}")
    roots.append(fr / finetuned_subdir)

    out: list[Path] = []
    seen = set()
    for p in roots:
        if p not in seen:
            out.append(p)
            seen.add(p)
    return out


def _load_one_step_pretrained(exp_path: Path, dataset: str, forecast_results_subdir: str) -> dict | None:
    roots = _candidate_pretrained_roots(exp_path, forecast_results_subdir)
    for root in roots:
        candidates = [
            root / dataset / f"benchmark_surf_forecasting_evaluation_{dataset}.json",
            root / dataset / f"benchmark_one_step_{dataset}.json",
        ]
        for p in candidates:
            data = load_json_safe(p)
            if data is not None:
                return data
    # Fallback for files directly under experiment root.
    root_fallback = exp_path / f"benchmark_one_step_{dataset}.json"
    return load_json_safe(root_fallback)


def _load_one_step_finetuned(
    exp_path: Path,
    dataset: str,
    finetuned_subdir: str,
    forecast_results_subdir: str,
) -> dict | None:
    roots = _candidate_finetuned_roots(exp_path, finetuned_subdir, forecast_results_subdir)
    for root in roots:
        candidates = [
            root / dataset / f"benchmark_surf_forecasting_evaluation_{finetuned_subdir}_{dataset}.json",
            root / dataset / f"benchmark_surf_forecasting_evaluation_finetuned_{dataset}.json",
            root / dataset / f"benchmark_one_step_{dataset}.json",
        ]
        for p in candidates:
            data = load_json_safe(p)
            if data is not None:
                return data
    return None


def get_datasets_with_both_results(
    exp_path: Path,
    finetuned_subdir: str = "finetuned",
    forecast_results_subdir: str = "one_step",
) -> list[str]:
    pre_roots = _candidate_pretrained_roots(exp_path, forecast_results_subdir)
    fin_roots = _candidate_finetuned_roots(exp_path, finetuned_subdir, forecast_results_subdir)

    pre_datasets = set()
    fin_datasets = set()
    for root in pre_roots:
        if root.exists() and root.is_dir():
            pre_datasets.update({d.name for d in root.iterdir() if d.is_dir()})
    for root in fin_roots:
        if root.exists() and root.is_dir():
            fin_datasets.update({d.name for d in root.iterdir() if d.is_dir()})

    # Include datasets present only in root benchmark_one_step_*.json files.
    if (exp_path / "benchmark_one_step_taxi.json").exists():
        for p in exp_path.glob("benchmark_one_step_*.json"):
            ds = p.stem.replace("benchmark_one_step_", "")
            if ds:
                pre_datasets.add(ds)

    common = sorted(pre_datasets & fin_datasets)
    out: list[str] = []
    for ds in common:
        pre = _load_one_step_pretrained(exp_path, ds, forecast_results_subdir)
        fin = _load_one_step_finetuned(exp_path, ds, finetuned_subdir, forecast_results_subdir)
        if pre and fin and ("rmse_inter" in pre) and ("type_acc" in pre) and ("rmse_inter" in fin) and ("type_acc" in fin):
            out.append(ds)
    return out


def _pad_metric(vals: list[float], n: int) -> np.ndarray:
    a = np.array(vals, dtype=float)
    if len(a) < n:
        out = np.full(n, np.nan, dtype=float)
        out[: len(a)] = a
        return out
    return a[:n]


def plot_metric_by_dataset(
    datasets: list[str],
    pretrained_vals: dict[str, float],
    finetuned_vals: dict[str, float],
    metric_title: str,
    ylabel: str,
    save_path: Path,
) -> None:
    n_ds = len(datasets)
    if n_ds == 0:
        return

    n_cols = 3
    n_rows = (n_ds + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4.2 * n_rows))
    if n_ds == 1:
        axes = np.array([axes])
    axes = axes.flatten()

    width = 0.35
    x = np.arange(1)

    for idx, ds in enumerate(datasets):
        ax = axes[idx]
        p = pretrained_vals.get(ds, np.nan)
        f = finetuned_vals.get(ds, np.nan)

        bars1 = ax.bar(
            x - width / 2,
            [p],
            width,
            color="steelblue",
            edgecolor="black",
            linewidth=0.4,
            alpha=0.95,
            label="Pretrained",
        )
        bars2 = ax.bar(
            x + width / 2,
            [f],
            width,
            color="coral",
            edgecolor="black",
            linewidth=0.4,
            hatch="///",
            alpha=0.95,
            label="Finetuned",
        )

        ax.set_title(ds)
        ax.set_xticks(x)
        ax.set_xticklabels(["one-step"])
        if idx % n_cols == 0:
            ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3, axis="y")

        for b in list(bars1) + list(bars2):
            v = b.get_height()
            if np.isfinite(v):
                ax.annotate(
                    f"{v:.3g}",
                    xy=(b.get_x() + b.get_width() / 2, v),
                    ha="center",
                    va="bottom",
                    fontsize=9,
                )

    for j in range(n_ds, len(axes)):
        axes[j].set_visible(False)

    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor="steelblue", edgecolor="black", label="Pretrained"),
        plt.Rectangle((0, 0), 1, 1, facecolor="coral", edgecolor="black", hatch="///", label="Finetuned"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False)
    fig.suptitle(metric_title)
    plt.tight_layout(rect=[0.02, 0.02, 1, 0.95])
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_weighted_summary(
    datasets: list[str],
    pre: dict[str, dict[str, float]],
    fin: dict[str, dict[str, float]],
    save_path: Path,
) -> None:
    if not datasets:
        return

    def weighted_mean(metric: str, source: dict[str, dict[str, float]]) -> float:
        num = 0.0
        den = 0.0
        for ds in datasets:
            row = source.get(ds, {})
            v = row.get(metric, np.nan)
            w = float(row.get("n_predictions", 0.0))
            if np.isfinite(v) and w > 0:
                num += v * w
                den += w
        return num / den if den > 0 else np.nan

    metrics = ["rmse_inter", "mae_inter", "type_acc"]
    labels = ["RMSE (inter)", "MAE (inter)", "Type acc"]
    pre_vals = [weighted_mean(m, pre) for m in metrics]
    fin_vals = [weighted_mean(m, fin) for m in metrics]

    x = np.arange(len(metrics))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 5))
    bars1 = ax.bar(
        x - width / 2,
        pre_vals,
        width,
        color="steelblue",
        edgecolor="black",
        linewidth=0.4,
        alpha=0.95,
        label="Pretrained",
    )
    bars2 = ax.bar(
        x + width / 2,
        fin_vals,
        width,
        color="coral",
        edgecolor="black",
        linewidth=0.4,
        hatch="///",
        alpha=0.95,
        label="Finetuned",
    )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Weighted average over datasets")
    ax.set_title("One-step Weighted Summary")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(frameon=False)

    for b in list(bars1) + list(bars2):
        v = b.get_height()
        if np.isfinite(v):
            ax.annotate(
                f"{v:.3g}",
                xy=(b.get_x() + b.get_width() / 2, v),
                ha="center",
                va="bottom",
                fontsize=9,
            )

    plt.tight_layout()
    plt.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def process_experiment_dir(
    exp_path: Path,
    finetuned_subdir: str = "finetuned",
    forecast_results_subdir: str = "one_step",
    output_suffix: str = "",
) -> None:
    experiment_name = exp_path.name
    datasets = get_datasets_with_both_results(
        exp_path,
        finetuned_subdir=finetuned_subdir,
        forecast_results_subdir=forecast_results_subdir,
    )
    if not datasets:
        print(f"  Skip {experiment_name}: no dataset with both pretrained and finetuned one-step benchmark results")
        return

    out_subdir = OUTPUT_SUBDIR + (f"_{output_suffix}" if output_suffix else "")
    out_dir = exp_path / out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)

    keep = {
        "comparison_rmse_inter.png",
        "comparison_mae_inter.png",
        "comparison_type_acc.png",
        "comparison_weighted_summary.png",
    }
    for f in out_dir.glob("*.png"):
        if f.name not in keep:
            try:
                f.unlink()
            except OSError:
                pass

    pre_vals: dict[str, dict[str, float]] = {}
    fin_vals: dict[str, dict[str, float]] = {}
    for ds in datasets:
        pre = _load_one_step_pretrained(exp_path, ds, forecast_results_subdir) or {}
        fin = _load_one_step_finetuned(exp_path, ds, finetuned_subdir, forecast_results_subdir) or {}
        pre_vals[ds] = {
            "rmse_inter": float(pre.get("rmse_inter", np.nan)),
            "mae_inter": float(pre.get("mae_inter", np.nan)),
            "type_acc": float(pre.get("type_acc", np.nan)),
            "n_predictions": float(pre.get("n_predictions", np.nan)),
        }
        fin_vals[ds] = {
            "rmse_inter": float(fin.get("rmse_inter", np.nan)),
            "mae_inter": float(fin.get("mae_inter", np.nan)),
            "type_acc": float(fin.get("type_acc", np.nan)),
            "n_predictions": float(fin.get("n_predictions", np.nan)),
        }

    for key, title, ylabel in PLOT_KEYS:
        plot_metric_by_dataset(
            datasets=datasets,
            pretrained_vals={ds: pre_vals[ds].get(key, np.nan) for ds in datasets},
            finetuned_vals={ds: fin_vals[ds].get(key, np.nan) for ds in datasets},
            metric_title=title,
            ylabel=ylabel,
            save_path=out_dir / f"comparison_{key}.png",
        )

    plot_weighted_summary(
        datasets=datasets,
        pre=pre_vals,
        fin=fin_vals,
        save_path=out_dir / "comparison_weighted_summary.png",
    )

    print(f"  {experiment_name}: {len(datasets)} datasets -> {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize pretrained vs finetuned one-step benchmark results.")
    parser.add_argument(
        "-p", "--path", "--experiment-dir",
        type=Path,
        dest="experiment_dir",
        default=None,
        help="Single experiment directory to process. If not set, all subdirs under the default base are processed.",
    )
    parser.add_argument(
        "--finetuned-subdir",
        type=str,
        default="finetuned",
        help="Subdir name for finetuned results (default: finetuned). Examples: finetuned_best_rmse, finetuned_best_acc.",
    )
    parser.add_argument(
        "--forecast-results-subdir",
        type=str,
        default="auto",
        help="Subdir under forecasting_results: 'auto' (infer), explicit (e.g. one_step), or '' for direct forecasting_results/{pretrained,finetuned}.",
    )
    parser.add_argument(
        "--output-suffix",
        type=str,
        default="",
        help="Suffix for output directory name.",
    )
    args = parser.parse_args()

    if args.experiment_dir is not None:
        exp_dir = Path(args.experiment_dir).resolve()
        if not exp_dir.is_dir():
            print(f"Experiment dir not found or not a directory: {exp_dir}")
            return
        dirs = [exp_dir]
        print(f"Using single experiment dir: {exp_dir}")
    else:
        if not EXPERIMENT_BASE.exists():
            print(f"Experiment base not found: {EXPERIMENT_BASE}")
            return
        dirs = sorted([d for d in EXPERIMENT_BASE.iterdir() if d.is_dir() and not d.name.startswith(".")])
        print(f"Found {len(dirs)} experiment dirs.")

    for exp_path in dirs:
        subdir = args.forecast_results_subdir
        if subdir == "auto":
            inferred = _infer_forecast_results_subdir(exp_path)
            subdir = "one_step" if inferred == "one_step" else inferred
        process_experiment_dir(
            exp_path=exp_path,
            finetuned_subdir=args.finetuned_subdir,
            forecast_results_subdir=subdir,
            output_suffix=args.output_suffix,
        )

    print("Done.")


if __name__ == "__main__":
    main()
