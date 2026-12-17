#!/bin/bash
#SBATCH --job-name=surf_perf
#SBATCH --time=0-01:00:00
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=32G
#SBATCH --output=jobs/surf_perf_%j.out

# SurF performance measurement: one training step + inference timing / FLOPs.
set -euo pipefail

module load cuda/12.2 2>/dev/null || true

# Unset PYTHONPATH so virtualenv packages take precedence
unset PYTHONPATH

VENV=${VENV:-/project/6101781/tejasb/timeseries_fm/tfm/bin/activate}
SURF_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

CONFIG_PATH=${CONFIG_PATH:-${SURF_DIR}/config/config.yaml}
TRAIN_PHASE=${TRAIN_PHASE:-finetune}
INFERENCE_DOMAIN=${INFERENCE_DOMAIN:-taxi}
TRAIN_DOMAIN=${TRAIN_DOMAIN:-}
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-512}
INFERENCE_SPLIT=${INFERENCE_SPLIT:-test}
INFERENCE_NUM_SEQUENCES=${INFERENCE_NUM_SEQUENCES:-10}
WARMUP_STEPS=${WARMUP_STEPS:-1}
DEVICE=${DEVICE:-cuda}
LOG_DIR=${LOG_DIR:-${SURF_DIR}/../baseline_perf_measurements}
LOG_FILE=${LOG_FILE:-${LOG_DIR}/surf_perf_measure_${INFERENCE_DOMAIN}.log}

# Anything after the named env vars is forwarded verbatim to perf_measure.py,
# e.g. --override intensity_variant=glq
EXTRA_ARGS=("$@")

# For finetune-style perf measurement, default train_domain to inference_domain.
if [[ "${TRAIN_PHASE}" == "finetune" && -z "${TRAIN_DOMAIN}" ]]; then
    TRAIN_DOMAIN="${INFERENCE_DOMAIN}"
fi

# Unless explicitly overridden, scope loaded domains to the inference domain.
# This keeps SurF perf runs comparable to single-dataset baseline scripts.
HAS_DOMAINS_ARG=false
for arg in ${EXTRA_ARGS+"${EXTRA_ARGS[@]}"}; do
    if [[ "${arg}" == "--domains" || "${arg}" == --domains=* ]]; then
        HAS_DOMAINS_ARG=true
        break
    fi
done

source "${VENV}"
cd "${SURF_DIR}"                 # run the surf package from the repository root
mkdir -p "$(dirname "${LOG_FILE}")"

CMD=(
    python -m surf.perf_measure
    --config_path "${CONFIG_PATH}"
    --train_phase "${TRAIN_PHASE}"
    --train_batch_size "${TRAIN_BATCH_SIZE}"
    --inference_domain "${INFERENCE_DOMAIN}"
    --inference_split "${INFERENCE_SPLIT}"
    --inference_num_sequences "${INFERENCE_NUM_SEQUENCES}"
    --warmup_steps "${WARMUP_STEPS}"
    --device "${DEVICE}"
    --log_file "${LOG_FILE}"
)

if [[ -n "${TRAIN_DOMAIN}" ]]; then
    CMD+=(--train_domain "${TRAIN_DOMAIN}")
fi

if [[ "${HAS_DOMAINS_ARG}" == false ]]; then
    CMD+=(--domains "${INFERENCE_DOMAIN}")
fi

if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
    CMD+=("${EXTRA_ARGS[@]}")
fi

echo "================================================================"
echo "  config=${CONFIG_PATH}  phase=${TRAIN_PHASE}  domain=${INFERENCE_DOMAIN}"
echo "  log=${LOG_FILE}"
echo "================================================================"
echo "Running: ${CMD[*]}"

"${CMD[@]}"

echo "================================================================"
echo "  COMPLETE. Measurements appended to: ${LOG_FILE}"
echo "================================================================"

# ── Usage ───────────────────────────────────────────────────────────────────
#
# Submit to SLURM (requests 1x H100 / 32G / 1h):
#     sbatch SurF/scripts/run_perf_measure.sh
#
# Or run directly on a machine that already has a GPU:
#     bash SurF/scripts/run_perf_measure.sh
#
# The script runs surf/perf_measure.py, which times a single training step and an
# inference pass, and counts FLOPs / parameters for the configured SurF model.
# Results are appended to ${LOG_FILE}.
#
# Override any of these via environment variables:
#     CONFIG_PATH              model config, YAML or JSON (OmegaConf loads both)
#                              (default: SurF/config/config.yaml)
#     TRAIN_PHASE              pretrain | finetune (default: finetune)
#     INFERENCE_DOMAIN         dataset to measure on (default: taxi)
#     TRAIN_DOMAIN             training domain; defaults to INFERENCE_DOMAIN
#                              when TRAIN_PHASE=finetune
#     TRAIN_BATCH_SIZE         batch size for the timed training step (default: 512)
#     INFERENCE_SPLIT          train | dev | test (default: test)
#     INFERENCE_NUM_SEQUENCES  sequences per inference pass (default: 10)
#     WARMUP_STEPS             untimed warmup iterations (default: 1)
#     DEVICE                   auto | cpu | cuda (default: cuda)
#     LOG_DIR / LOG_FILE       where measurements are written
#                              (default: <repo>/baseline_perf_measurements/
#                                        surf_perf_measure_<domain>.log)
#     VENV                     path to the virtualenv activate script
#
# Examples:
#     INFERENCE_DOMAIN=amazon sbatch SurF/scripts/run_perf_measure.sh
#
#     TRAIN_PHASE=pretrain TRAIN_BATCH_SIZE=256 \
#         sbatch SurF/scripts/run_perf_measure.sh
#
#     CONFIG_PATH=/project/6101781/tejasb/foundation_modeling/dev_v5_amortized/\
# glq_v2_budget/combined_all/config.json \
#         sbatch SurF/scripts/run_perf_measure.sh
#
#     # Measure across all loaded domains instead of just the inference domain,
#     # and tweak the config inline:
#     bash SurF/scripts/run_perf_measure.sh \
#         --domains taxi amazon stackoverflow --override intensity_variant=glq
#
# Note: --output=jobs/surf_perf_%j.out is relative to the submission directory,
# so create it first (mkdir -p jobs) or SLURM will drop the log.
