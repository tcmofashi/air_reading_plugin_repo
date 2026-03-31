#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PLUGIN_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${PLUGIN_DIR}/../.." && pwd)"
VENV_DIR="${PLUGIN_DIR}/.venv"
ROOT_REQUIREMENTS="${REPO_ROOT}/requirements.txt"
TRAIN_REQUIREMENTS="${SCRIPT_DIR}/requirements-training.txt"
PYTHON_BIN="${PYTHON_BIN:-python3.12}"
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu124}"
PROXY_URL="${PROXY_URL:-http://10.42.0.17:7890}"
NO_PROXY_VALUE="${NO_PROXY_VALUE:-localhost,127.0.0.1,0.0.0.0}"
TRANSFORMERS_MAIN_REF="${TRANSFORMERS_MAIN_REF:-main}"
LLAMAFACTORY_REF="${LLAMAFACTORY_REF:-main}"
QWEN35_PEFT_VERSION="${QWEN35_PEFT_VERSION:-0.18.1}"
QWEN35_HF_HUB_SPEC="${QWEN35_HF_HUB_SPEC:-huggingface-hub>=1.5.0,<2.0}"
CAUSAL_CONV1D_WHEEL_URL="${CAUSAL_CONV1D_WHEEL_URL:-https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.5.0.post8/causal_conv1d-1.5.0.post8+cu12torch2.6cxx11abiFALSE-cp312-cp312-linux_x86_64.whl}"

export HTTP_PROXY="${HTTP_PROXY:-${PROXY_URL}}"
export HTTPS_PROXY="${HTTPS_PROXY:-${PROXY_URL}}"
export http_proxy="${http_proxy:-${HTTP_PROXY}}"
export https_proxy="${https_proxy:-${HTTPS_PROXY}}"
export NO_PROXY="${NO_PROXY:-${NO_PROXY_VALUE}}"
export no_proxy="${no_proxy:-${NO_PROXY}}"
export UV_HTTP_PROXY="${UV_HTTP_PROXY:-${HTTP_PROXY}}"
export UV_HTTPS_PROXY="${UV_HTTPS_PROXY:-${HTTPS_PROXY}}"
export DISABLE_VERSION_CHECK="${DISABLE_VERSION_CHECK:-1}"

if ! command -v uv >/dev/null 2>&1; then
    printf 'uv is required but not found in PATH\n' >&2
    exit 1
fi

if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
    printf 'Python executable not found: %s\n' "${PYTHON_BIN}" >&2
    exit 1
fi

printf 'Creating plugin-local training venv at %s\n' "${VENV_DIR}"
printf 'Using proxy %s\n' "${HTTP_PROXY}"
uv venv --python "${PYTHON_BIN}" "${VENV_DIR}"

printf 'Installing MaiBot runtime dependencies\n'
uv pip install --python "${VENV_DIR}/bin/python" -r "${ROOT_REQUIREMENTS}"

printf 'Installing PyTorch from %s\n' "${TORCH_INDEX_URL}"
uv pip install --python "${VENV_DIR}/bin/python" --index-url "${TORCH_INDEX_URL}" torch torchvision torchaudio

printf 'Installing training dependencies\n'
uv pip install --python "${VENV_DIR}/bin/python" -r "${TRAIN_REQUIREMENTS}"

printf 'Installing V100-compatible causal-conv1d wheel\n'
uv pip install --python "${VENV_DIR}/bin/python" ninja "${CAUSAL_CONV1D_WHEEL_URL}"

printf 'Upgrading huggingface_hub to %s for Transformers v5 compatibility\n' "${QWEN35_HF_HUB_SPEC}"
uv pip install --python "${VENV_DIR}/bin/python" --upgrade "${QWEN35_HF_HUB_SPEC}"

printf 'Upgrading LlamaFactory from %s for Transformers v5 / Qwen3.5 compatibility\n' "${LLAMAFACTORY_REF}"
uv pip install --python "${VENV_DIR}/bin/python" --no-deps --upgrade \
    "git+https://github.com/hiyouga/LLaMA-Factory.git@${LLAMAFACTORY_REF}"

printf 'Upgrading transformers from HuggingFace %s for Qwen3.5 support\n' "${TRANSFORMERS_MAIN_REF}"
uv pip install --python "${VENV_DIR}/bin/python" --no-deps --upgrade \
    "git+https://github.com/huggingface/transformers.git@${TRANSFORMERS_MAIN_REF}"

printf 'Upgrading peft to %s without altering pinned torch wheels\n' "${QWEN35_PEFT_VERSION}"
uv pip install --python "${VENV_DIR}/bin/python" --no-deps --upgrade "peft==${QWEN35_PEFT_VERSION}"

printf 'Reinstalling matching torch/vision/audio wheels from %s\n' "${TORCH_INDEX_URL}"
uv pip install --python "${VENV_DIR}/bin/python" --index-url "${TORCH_INDEX_URL}" torch torchvision torchaudio

printf 'Reinstalling matching torchaudio wheel\n'
uv pip install --python "${VENV_DIR}/bin/python" --index-url "${TORCH_INDEX_URL}" torchaudio

printf 'Installing current repo in editable mode\n'
uv pip install --python "${VENV_DIR}/bin/python" -e "${REPO_ROOT}"

printf 'Verifying causal-conv1d import\n'
"${VENV_DIR}/bin/python" -c "import causal_conv1d; print(causal_conv1d.__version__)"

printf '\nTraining environment is ready.\n'
printf 'Activate with:\n'
printf '  source %s/bin/activate\n' "${VENV_DIR}"
printf '\nV100 GPUs do not support bf16 well; use --fp16 for training on this machine.\n'
printf 'flash-linear-attention is intentionally not installed because it crashed on this V100 stack.\n'
