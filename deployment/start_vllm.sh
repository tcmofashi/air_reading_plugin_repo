#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"

DEFAULT_MODEL="Qwen/Qwen3.5-0.8B"
DEFAULT_PORT=8101
DEFAULT_GPU_MEMORY=0.6
DEFAULT_MAX_MODEL_LEN=4096
DEFAULT_MAX_NUM_SEQS=1
DEFAULT_ADAPTER_PATH="${PROJECT_ROOT}/plugins/air_reading_plugin/models/air_reader_pre_reply_mixed_constraint_lora"
DEFAULT_SERVING_MODEL_PATH="${PROJECT_ROOT}/plugins/air_reading_plugin/models/air_reader_pre_reply_mixed_constraint_serving"
DEFAULT_MERGED_MODEL_PATH="${PROJECT_ROOT}/plugins/air_reading_plugin/models/air_reader_pre_reply_mixed_constraint_merged"
DEFAULT_POINTER_PATH="${PROJECT_ROOT}/plugins/air_reading_plugin/deployment/current_adapter_path.txt"
DEFAULT_PYTHON="/home/tcmofashi/anaconda3/envs/ama/bin/python"
MODEL_CACHE_ROOT="${HOME}/.cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B/snapshots"
FORCE_STATIC_MODEL="${AIR_READER_FORCE_STATIC_MODEL:-0}"
FORCE_LORA_MODEL="${AIR_READER_FORCE_LORA_MODEL:-0}"

MODEL="${VLLM_MODEL:-$DEFAULT_MODEL}"
PORT="${VLLM_PORT:-$DEFAULT_PORT}"
GPU_MEMORY="${AIR_READER_GPU_MEMORY:-$DEFAULT_GPU_MEMORY}"
MAX_MODEL_LEN="${AIR_READER_MAX_MODEL_LEN:-$DEFAULT_MAX_MODEL_LEN}"
MAX_NUM_SEQS="${AIR_READER_MAX_NUM_SEQS:-$DEFAULT_MAX_NUM_SEQS}"
POINTER_PATH="${AIR_READER_POINTER_PATH:-$DEFAULT_POINTER_PATH}"
ADAPTER_PATH="${AIR_READER_MODEL_PATH:-$DEFAULT_ADAPTER_PATH}"
SERVING_MODEL_PATH="${AIR_READER_SERVING_MODEL_PATH:-$DEFAULT_SERVING_MODEL_PATH}"
MERGED_MODEL_PATH="${AIR_READER_MERGED_MODEL_PATH:-$DEFAULT_MERGED_MODEL_PATH}"
PYTHON_BIN="${VLLM_PYTHON:-$DEFAULT_PYTHON}"
CUDA_DEVICE="${AIR_READER_CUDA_VISIBLE_DEVICES:-}"

if [ "$MODEL" = "$DEFAULT_MODEL" ] && [ -d "$MODEL_CACHE_ROOT" ]; then
    LOCAL_MODEL_PATH="$(find "$MODEL_CACHE_ROOT" -mindepth 1 -maxdepth 1 -type d | sort | tail -n 1)"
    if [ -n "$LOCAL_MODEL_PATH" ]; then
        MODEL="$LOCAL_MODEL_PATH"
    fi
fi
TOKENIZER="${VLLM_TOKENIZER:-$MODEL}"

if [ ! -x "$PYTHON_BIN" ]; then
    PYTHON_BIN="$(command -v python)"
fi

if [ -z "${AIR_READER_MODEL_PATH:-}" ] && [ -f "$POINTER_PATH" ]; then
    POINTER_VALUE="$(tr -d '\r' < "$POINTER_PATH" | tail -n 1)"
    if [ -n "$POINTER_VALUE" ]; then
        if [[ "$POINTER_VALUE" = /* ]]; then
            ADAPTER_PATH="$POINTER_VALUE"
        else
            ADAPTER_PATH="${PROJECT_ROOT}/${POINTER_VALUE}"
        fi
    fi
fi

LORA_ARGS=""
if [ "$FORCE_LORA_MODEL" = "1" ] && [ -d "$ADAPTER_PATH" ]; then
    LORA_ARGS="--enable-lora --lora-modules air_reader_model=${ADAPTER_PATH}"
    echo "LoRA adapter found at: $ADAPTER_PATH"
elif [ -f "${SERVING_MODEL_PATH}/config.json" ]; then
    MODEL="$SERVING_MODEL_PATH"
    TOKENIZER="${VLLM_TOKENIZER:-${LOCAL_MODEL_PATH:-$DEFAULT_MODEL}}"
    echo "Serving-ready Air-Reading model found at: $SERVING_MODEL_PATH"
elif [ -f "${MERGED_MODEL_PATH}/config.json" ]; then
    MODEL="$MERGED_MODEL_PATH"
    TOKENIZER="${VLLM_TOKENIZER:-${LOCAL_MODEL_PATH:-$DEFAULT_MODEL}}"
    echo "Merged Air-Reading model found at: $MERGED_MODEL_PATH"
elif [ "$FORCE_STATIC_MODEL" != "1" ] && [ -d "$ADAPTER_PATH" ]; then
    LORA_ARGS="--enable-lora --lora-modules air_reader_model=${ADAPTER_PATH}"
    echo "LoRA adapter found at: $ADAPTER_PATH"
else
    echo "Warning: LoRA adapter not found at $ADAPTER_PATH"
    echo "Starting vLLM without LoRA adapter..."
fi

echo "Starting vLLM server..."
echo "  Model: $MODEL"
echo "  Tokenizer: $TOKENIZER"
echo "  Port: $PORT"
echo "  GPU Memory Utilization: $GPU_MEMORY"
echo "  Max Model Len: $MAX_MODEL_LEN"
echo "  Max Num Seqs: $MAX_NUM_SEQS"
echo "  Prefix Caching: Disabled"
echo "  Task: Air-Reading reply-strategy constraints"
echo "  Adapter Pointer: $POINTER_PATH"
echo "  Python: $PYTHON_BIN"
if [ -n "$CUDA_DEVICE" ]; then
    echo "  CUDA Visible Devices: $CUDA_DEVICE"
fi

if [ -n "$CUDA_DEVICE" ]; then
    export CUDA_VISIBLE_DEVICES="$CUDA_DEVICE"
fi

exec "$PYTHON_BIN" -m plugins.air_reading_plugin.deployment.vllm_api_server \
    --model "$MODEL" \
    --tokenizer "$TOKENIZER" \
    --served-model-name air_reader_model \
    --host 0.0.0.0 \
    --port "$PORT" \
    --gpu-memory-utilization "$GPU_MEMORY" \
    --max-model-len "$MAX_MODEL_LEN" \
    --max-num-seqs "$MAX_NUM_SEQS" \
    --language-model-only \
    --skip-mm-profiling \
    --enforce-eager \
    $LORA_ARGS
