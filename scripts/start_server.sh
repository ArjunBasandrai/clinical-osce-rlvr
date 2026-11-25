#!/usr/bin/env bash
set -euo pipefail

# 1. Configure SGLang server on GPU 1
GPU_ID="${SERVER_GPU_ID:-1}"
PORT="${SERVER_PORT:-8001}"
MODEL="${PATIENT_MODEL:-Qwen/Qwen2.5-7B-Instruct}"
LOG_FILE="logs/sglang_server.log"
PID_FILE="logs/sglang.pid"

mkdir -p logs

if [[ -f "${PID_FILE}" ]] && kill -0 "$(cat "${PID_FILE}")" 2>/dev/null; then
    echo "SGLang server already running (PID $(cat "${PID_FILE}"))."
    exit 0
fi

# 2. Launch SGLang with RadixAttention prefix caching
CUDA_VISIBLE_DEVICES="${GPU_ID}" nohup python3 -m sglang.launch_server \
    --model-path "${MODEL}" \
    --host 127.0.0.1 \
    --port "${PORT}" \
    --mem-fraction-static 0.85 \
    --log-level warning \
    > "${LOG_FILE}" 2>&1 &

SERVER_PID=$!
echo "${SERVER_PID}" > "${PID_FILE}"

# 3. Wait for health endpoint
for _ in $(seq 1 120); do
    if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
        echo "SGLang server exited early. Tail of ${LOG_FILE}:"
        tail -n 40 "${LOG_FILE}"
        exit 1
    fi
    if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
        echo "SGLang ready on http://127.0.0.1:${PORT}/v1 (PID ${SERVER_PID})"
        exit 0
    fi
    sleep 2
done

echo "Timed out waiting for SGLang server."
tail -n 40 "${LOG_FILE}"
exit 1