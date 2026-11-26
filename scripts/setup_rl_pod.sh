#!/usr/bin/env bash
set -euo pipefail

# 1. Verify 2 GPUs and HF_TOKEN
GPU_COUNT=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
if [[ "${GPU_COUNT}" -lt 2 ]]; then
    echo "Error: 2 GPUs required (found ${GPU_COUNT})."
    exit 1
fi
: "${HF_TOKEN:?Set HF_TOKEN before running setup_rl_pod.sh}"

HF_DATASET_REPO="${HF_DATASET_REPO:-ArjunBasandrai/clinical-triage-rlvr-data}"
HF_SFT_REPO="${HF_SFT_REPO:-ArjunBasandrai/qwen2.5-7b-clinical-sft-v2}"
SFT_LOCAL_DIR="${SFT_LOCAL_DIR:-checkpoints/qwen2.5-7b-clinical-sft-v2}"
PATIENT_MODEL="${PATIENT_MODEL:-Qwen/Qwen2.5-7B-Instruct}"

mkdir -p data/processed checkpoints logs

# 2. Install missing packages without clobbering base image torch
python3 - <<'PY'
import importlib.util, subprocess, sys

required = {
    "verl": "verl",
    "sglang": "sglang[all]",
    "transfer_queue": "TransferQueue",
    "cachetools": "cachetools",
    "zmq": "pyzmq",
    "msgspec": "msgspec",
    "wandb": "wandb",
    "pyarrow": "pyarrow",
    "pandas": "pandas",
    "huggingface_hub": "huggingface_hub",
    "bitsandbytes": "bitsandbytes",
}
missing = [pkg for mod, pkg in required.items() if importlib.util.find_spec(mod) is None]
if missing:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])
PY

# 3. Remove unused torchaudio to prevent CUDA mismatch crashes
python3 -m pip uninstall -y -q torchaudio 2>/dev/null || true

# 4. Verify core imports before downloading large artifacts
python3 -c "import torch, verl, sglang, transfer_queue, cachetools, verl.trainer.ppo.v1; print('Env OK: torch', torch.__version__)"

# 5. Download dataset splits, merged SFT v2 checkpoint, and Patient/Judge base model
python3 - <<PY
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="${HF_DATASET_REPO}",
    repo_type="dataset",
    local_dir="data/processed",
    allow_patterns=["train.parquet", "val.parquet"],
)
snapshot_download(
    repo_id="${HF_SFT_REPO}",
    repo_type="model",
    local_dir="${SFT_LOCAL_DIR}",
)
snapshot_download(
    repo_id="${PATIENT_MODEL}",
    repo_type="model",
    ignore_patterns=["*.gguf", "*.bin"],
)
PY