#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
LOG_DIR="${PROJECT_ROOT}/plugins/air_reading_plugin/data/deployment_logs"
LOG_PATH="${LOG_DIR}/air_reading_vllm.log"
START_SCRIPT="${SCRIPT_DIR}/start_vllm.sh"
PID_PATTERN='plugins.air_reading_plugin.deployment.vllm_api_server|vllm.entrypoints.openai.api_server'
TMUX_SESSION="air_reading_vllm"

find_vllm_pids() {
    local current_pid="$$"
    local parent_pid="${PPID:-}"
    local candidates
    candidates="$(pgrep -f "${PID_PATTERN}" || true)"
    if [ -z "${candidates}" ]; then
        return
    fi

    while IFS= read -r pid; do
        [ -n "${pid}" ] || continue
        [ "${pid}" = "${current_pid}" ] && continue
        [ -n "${parent_pid}" ] && [ "${pid}" = "${parent_pid}" ] && continue

        args="$(ps -p "${pid}" -o args= 2>/dev/null || true)"
        [ -n "${args}" ] || continue
        case "${args}" in
            *plugins.air_reading_plugin.deployment.vllm_api_server*|*vllm.entrypoints.openai.api_server*)
                printf '%s\n' "${pid}"
                ;;
        esac
    done <<< "${candidates}" | sort -u
}

mkdir -p "${LOG_DIR}"

PIDS="$(find_vllm_pids || true)"
if [ -n "${PIDS}" ]; then
    echo "Stopping existing Air-Reading vLLM processes: ${PIDS}"
    kill ${PIDS} || true
    sleep 2

    REMAINING="$(find_vllm_pids || true)"
    if [ -n "${REMAINING}" ]; then
        echo "Force stopping lingering Air-Reading vLLM processes: ${REMAINING}"
        kill -9 ${REMAINING} || true
    fi
fi

if command -v tmux >/dev/null 2>&1; then
    tmux kill-session -t "${TMUX_SESSION}" 2>/dev/null || true
fi

echo "Starting Air-Reading vLLM service"
if command -v tmux >/dev/null 2>&1; then
    tmux new-session -d -s "${TMUX_SESSION}" "cd '${PROJECT_ROOT}' && exec '${START_SCRIPT}' >> '${LOG_PATH}' 2>&1"
    echo "Started Air-Reading vLLM in tmux session=${TMUX_SESSION}"
else
    nohup "${START_SCRIPT}" >> "${LOG_PATH}" 2>&1 < /dev/null &
    NEW_PID=$!
    echo "Started Air-Reading vLLM pid=${NEW_PID}"
fi
