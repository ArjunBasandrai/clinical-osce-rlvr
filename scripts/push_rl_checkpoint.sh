#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   bash scripts/push_rl_checkpoint.sh <grpo|gspo|cispo> [global_step_N]
#   RUN_TAG=v2 bash scripts/push_rl_checkpoint.sh grpo global_step_60
#   RUN_TAG="" bash scripts/push_rl_checkpoint.sh grpo global_step_60   # v1 naming
ALGO="${1:-}"
STEP_DIR="${2:-}"
RUN_TAG="${RUN_TAG-v2}"

if [[ -z "${ALGO}" ]]; then
    echo "Usage: bash scripts/push_rl_checkpoint.sh <grpo|gspo|cispo> [global_step_N]"
    exit 1
fi
: "${HF_TOKEN:?Set HF_TOKEN before pushing}"

SUFFIX=""
if [[ -n "${RUN_TAG}" ]]; then
    SUFFIX="-${RUN_TAG}"
fi

RUN_DIR="checkpoints/clinical-${ALGO}${SUFFIX}"

# Auto-detect latest checkpoint if no step was passed
if [[ -z "${STEP_DIR}" ]]; then
    if [[ -f "${RUN_DIR}/latest_checkpointed_iteration.txt" ]]; then
        LATEST_STEP=$(tr -d '[:space:]' < "${RUN_DIR}/latest_checkpointed_iteration.txt")
        STEP_DIR="global_step_${LATEST_STEP}"
    else
        STEP_DIR=$(ls -1d "${RUN_DIR}"/global_step_* 2>/dev/null | sort -V | tail -n 1 | xargs -r basename)
    fi
fi

if [[ -z "${STEP_DIR}" || ! -d "${RUN_DIR}/${STEP_DIR}/actor" ]]; then
    echo "Error: checkpoint not found under ${RUN_DIR}/${STEP_DIR:-<none>}/actor"
    exit 1
fi

ACTOR_DIR="${RUN_DIR}/${STEP_DIR}/actor"
MERGED_DIR="checkpoints/qwen2.5-7b-clinical-${ALGO}${SUFFIX}-merged"
HF_REPO="${HF_USERNAME:-ArjunBasandrai}/qwen2.5-7b-clinical-${ALGO}${SUFFIX}"

echo "Merging and pushing ${ACTOR_DIR} -> ${HF_REPO}"

# 1. Merge FSDP shards into standalone Hugging Face safetensors
python3 -m verl.model_merger merge \
    --backend fsdp \
    --local_dir "${ACTOR_DIR}" \
    --target_dir "${MERGED_DIR}"

# 2. Upload to its own private HF repo (never touches SFT or v1 repos)
python3 - <<PY
from huggingface_hub import HfApi

api = HfApi()
api.create_repo(repo_id="${HF_REPO}", repo_type="model", exist_ok=True, private=True)
api.upload_folder(
    folder_path="${MERGED_DIR}",
    repo_id="${HF_REPO}",
    repo_type="model",
    commit_message="Upload merged Qwen2.5-7B ${ALGO}${SUFFIX} checkpoint (${STEP_DIR})",
)
print("Uploaded:", "${HF_REPO}")
PY