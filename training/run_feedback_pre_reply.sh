#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PLUGIN_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${PLUGIN_DIR}/../.." && pwd)"
VENV_DIR="${PLUGIN_DIR}/.venv"
TORCHRUN_BIN="${TORCHRUN_BIN:-${VENV_DIR}/bin/torchrun}"
NPROC_PER_NODE="${NPROC_PER_NODE:-1}"
PROXY_URL="${PROXY_URL:-http://10.42.0.17:7890}"
NO_PROXY_VALUE="${NO_PROXY_VALUE:-localhost,127.0.0.1,0.0.0.0}"
HF_HUB_DOWNLOAD_TIMEOUT="${HF_HUB_DOWNLOAD_TIMEOUT:-60}"
DISABLE_VERSION_CHECK="${DISABLE_VERSION_CHECK:-1}"
PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
MODEL_NAME="${MODEL_NAME:-Qwen/Qwen3.5-0.8B}"
PER_DEVICE_TRAIN_BATCH_SIZE="${PER_DEVICE_TRAIN_BATCH_SIZE:-1}"

export HTTP_PROXY="${HTTP_PROXY:-${PROXY_URL}}"
export HTTPS_PROXY="${HTTPS_PROXY:-${PROXY_URL}}"
export http_proxy="${http_proxy:-${HTTP_PROXY}}"
export https_proxy="${https_proxy:-${HTTPS_PROXY}}"
export NO_PROXY="${NO_PROXY:-${NO_PROXY_VALUE}}"
export no_proxy="${no_proxy:-${NO_PROXY}}"
export HF_HUB_DOWNLOAD_TIMEOUT
export DISABLE_VERSION_CHECK
export PYTORCH_CUDA_ALLOC_CONF

if [ ! -x "${VENV_DIR}/bin/python" ]; then
    printf 'Training venv missing. Run training/setup_training_env.sh first.\n' >&2
    exit 1
fi

if [ ! -x "${TORCHRUN_BIN}" ]; then
    printf 'torchrun missing at %s\n' "${TORCHRUN_BIN}" >&2
    exit 1
fi

cd "${REPO_ROOT}"
source "${VENV_DIR}/bin/activate"

"${TORCHRUN_BIN}" --standalone --nnodes 1 --nproc_per_node "${NPROC_PER_NODE}" -m plugins.air_reading_plugin.training.train_lora \
    --preset feedback_pre_reply \
    --model_name_or_path "${MODEL_NAME}" \
    --proxy-url "${HTTP_PROXY}" \
    --no-proxy "${NO_PROXY}" \
    --hf-hub-download-timeout "${HF_HUB_DOWNLOAD_TIMEOUT}" \
    --per_device_train_batch_size "${PER_DEVICE_TRAIN_BATCH_SIZE}" \
    --fp16 \
    "$@"
