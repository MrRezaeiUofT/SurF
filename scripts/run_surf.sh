#!/bin/bash
#SBATCH --job-name=surf_all
#SBATCH --time=0-03:00:00
#SBATCH --gres=gpu:l40s:1
#SBATCH --mem=64G
#SBATCH --output=jobs/surf_all_%j.out

# Combined multi-domain SurF run: train -> forecast -> visualize.
set -e

BASE_DIR=${BASE_DIR:-/project/6101781/tejasb/foundation_modeling/dev_v5_amortized/glq_v2_budget_small}
CONFIG_NAME=${CONFIG_NAME:-config}
FORECAST_MODE=${FORECAST_MODE:-one_step}
RESULT_DIR="${BASE_DIR}/combined_all"

VENV=${VENV:-/project/6101781/tejasb/timeseries_fm/tfm/bin/activate}
SURF_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VIZ_DIR="${SURF_DIR}/visualization"

source "${VENV}"
cd "${SURF_DIR}"                 # run the surf package from the repository root

echo "================================================================"
echo "  config=${CONFIG_NAME}  mode=${FORECAST_MODE}  results=${RESULT_DIR}"
echo "================================================================"

python -m surf.main --config-name="${CONFIG_NAME}" results_dir="${RESULT_DIR}"

python -m surf.forecast train_path="${RESULT_DIR}" forecast_mode="${FORECAST_MODE}"

for VARIANT in finetuned finetuned_best_rmse finetuned_best_acc; do
    python "${VIZ_DIR}/visualize_forecasting_pretrained_vs_finetuned.py" \
        -p "${RESULT_DIR}" \
        --finetuned-subdir "${VARIANT}" \
        --output-suffix "${VARIANT}" \
        --forecast-results-subdir "${FORECAST_MODE}"
done

echo "================================================================"
echo "  COMPLETE. Results in: ${RESULT_DIR}"
echo "================================================================"

# ── Usage ───────────────────────────────────────────────────────────────────
#
# Submit to SLURM (recommended, requests 1x L40S GPU / 64G / 3h):
#     sbatch SurF/scripts/run_surf.sh
#
# Or run directly on a machine that already has a GPU:
#     bash SurF/scripts/run_surf.sh
#
# The script trains with surf/main.py, evaluates with surf/forecast.py, and produces
# pretrained-vs-finetuned plots for all three fine-tuned variants
# (finetuned, best_rmse, best_acc) via visualization/.
# Results land in ${BASE_DIR}/combined_all.
#
# Layout:
#     SurF/surf/           the surf package: core pipeline (main, forecast, trainer, model, data)
#                          plus perf_measure.py (performance / FLOP benchmarking)
#     SurF/config/         config.yaml + forecast_config.yaml (Hydra configs for surf/)
#     SurF/visualization/  visualize_* result-plotting scripts
#     SurF/baselines/      baseline training / eval / configs
#     SurF/hp_tuning/      hyperparameter search
#
# Override any of these via environment variables:
#     BASE_DIR       parent dir for results; run writes to <BASE_DIR>/combined_all
#     CONFIG_NAME    Hydra config for main.py, resolved in SurF/config/
#                    (default: config, i.e. SurF/config/config.yaml)
#     FORECAST_MODE  one_step | multi_horizon (default: one_step)
#                    Used for both forecast.py and the visualization subdir,
#                    so the plots always read the results just produced.
#     VENV           path to the virtualenv activate script
#
# Examples:
#     BASE_DIR=/path/to/results sbatch SurF/scripts/run_surf.sh
#     FORECAST_MODE=multi_horizon sbatch SurF/scripts/run_surf.sh
#
# Note: CONFIG_NAME is resolved against SurF/config/, which holds config.yaml and
# forecast_config.yaml.
#
# Extra Hydra overrides can be appended to the python lines above, e.g.
#     python -m surf.main --config-name="${CONFIG_NAME}" results_dir="${RESULT_DIR}" \
#         intensity_variant=glq use_conformer_pre_encoder=true
#
# Note: --output=jobs/surf_all_%j.out is relative to the submission directory,
# so create it first (mkdir -p jobs) or SLURM will drop the log.
