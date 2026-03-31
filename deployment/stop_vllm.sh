#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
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
else
    echo "No Air-Reading vLLM processes found"
fi

if command -v tmux >/dev/null 2>&1; then
    tmux kill-session -t "${TMUX_SESSION}" 2>/dev/null || true
fi
