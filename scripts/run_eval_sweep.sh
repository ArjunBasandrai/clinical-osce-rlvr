#!/usr/bin/env bash
set -euo pipefail

: "${HF_TOKEN:?Set HF_TOKEN before running run_eval_sweep.sh}"
export PYTHONPATH="${PWD}:${PYTHONPATH:-}"

PATIENT_PORT="${PATIENT_PORT:-8001}"
DOCTOR_PORT="${DOCTOR_PORT:-8000}"
CONCURRENCY="${CONCURRENCY:-64}"
TEST_PARQUET="${TEST_PARQUET:-data/processed/test.parquet}"

# Ensure test.parquet exists (pull from HF dataset repo if missing)
if [[ ! -f "${TEST_PARQUET}" ]]; then
    python3 - <<'PY'
from huggingface_hub import hf_hub_download
hf_hub_download(
    repo_id="ArjunBasandrai/clinical-triage-rlvr-data",
    repo_type="dataset",
    filename="test.parquet",
    local_dir="data/processed",
)
PY
fi

# 1. Start Patient/Measurement/Judge server ONCE on GPU 1
SERVER_GPU_ID=1 SERVER_PORT="${PATIENT_PORT}" bash scripts/start_server.sh
export PATIENT_BASE_URL="http://127.0.0.1:${PATIENT_PORT}/v1"
export MEASUREMENT_BASE_URL="http://127.0.0.1:${PATIENT_PORT}/v1"
export JUDGE_BASE_URL="http://127.0.0.1:${PATIENT_PORT}/v1"
export PATIENT_MODEL="Qwen/Qwen2.5-7B-Instruct"

MODELS=(
    "base|Qwen/Qwen2.5-7B-Instruct"
    "sft-v2|ArjunBasandrai/qwen2.5-7b-clinical-sft-v2"
    "grpo-v2|ArjunBasandrai/qwen2.5-7b-clinical-grpo-v2"
    "gspo-v2|ArjunBasandrai/qwen2.5-7b-clinical-gspo-v2"
    "cispo-v2|ArjunBasandrai/qwen2.5-7b-clinical-cispo-v2"
    "grpo-v2-random-s15|ArjunBasandrai/qwen2.5-7b-clinical-grpo-v2-random-s15"
    "grpo-v2-random-s93|ArjunBasandrai/qwen2.5-7b-clinical-grpo-v2-random-s93"
)

stop_doctor() {
    if [[ -f logs/doctor_sglang.pid ]]; then
        kill "$(cat logs/doctor_sglang.pid)" 2>/dev/null || true
        rm -f logs/doctor_sglang.pid
        sleep 3
    fi
}
trap stop_doctor EXIT

for entry in "${MODELS[@]}"; do
    IFS="|" read -r TAG REPO <<< "${entry}"
    echo "============================================================"
    echo "Evaluating ${TAG} (${REPO})"
    echo "============================================================"

    stop_doctor

    # 2. Launch Doctor server on GPU 0 (no tool-call-parser so raw <tool_call> matches training)
    CUDA_VISIBLE_DEVICES=0 nohup python3 -m sglang.launch_server \
        --model-path "${REPO}" \
        --host 127.0.0.1 \
        --port "${DOCTOR_PORT}" \
        --mem-fraction-static 0.85 \
        --log-level warning \
        > "logs/doctor_${TAG}.log" 2>&1 &
    DOC_PID=$!
    echo "${DOC_PID}" > logs/doctor_sglang.pid

    for _ in $(seq 1 180); do
        if ! kill -0 "${DOC_PID}" 2>/dev/null; then
            echo "Doctor server crashed for ${TAG}:"
            tail -n 40 "logs/doctor_${TAG}.log"
            exit 1
        fi
        if curl -sf "http://127.0.0.1:${DOCTOR_PORT}/health" >/dev/null 2>&1; then
            break
        fi
        sleep 2
    done

    # 3. Greedy pass@1 (temp=0.0, n=1)
    python3 scripts/eval_benchmark.py \
        --model-tag "${TAG}" \
        --model-id "${REPO}" \
        --test-parquet "${TEST_PARQUET}" \
        --doctor-url "http://127.0.0.1:${DOCTOR_PORT}/v1" \
        --mode greedy \
        --n-samples 1 \
        --temperature 0.0 \
        --concurrency "${CONCURRENCY}"

    # 4. Sampled avg@3 / pass@3 / pass^3 (temp=0.6, n=3)
    python3 scripts/eval_benchmark.py \
        --model-tag "${TAG}" \
        --model-id "${REPO}" \
        --test-parquet "${TEST_PARQUET}" \
        --doctor-url "http://127.0.0.1:${DOCTOR_PORT}/v1" \
        --mode sampled \
        --n-samples 3 \
        --temperature 0.6 \
        --top-p 0.95 \
        --concurrency "${CONCURRENCY}"

    stop_doctor
done

echo "All 7 models evaluated. Results saved under results/eval/"