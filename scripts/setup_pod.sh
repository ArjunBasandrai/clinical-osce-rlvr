#!/usr/bin/env bash
set -euo pipefail

# 1. Verify GPUs and environment
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
: "${HF_TOKEN:?Set HF_TOKEN before running setup_pod.sh}"

HF_DATASET_REPO="${HF_DATASET_REPO:-ArjunBasandrai/clinical-triage-rlvr-data}"
BASE_MODEL="${BASE_MODEL:-Qwen/Qwen2.5-7B-Instruct}"

mkdir -p data/processed checkpoints logs

# 2. Install missing Python packages without clobbering base image torch/verl
python3 - <<'PY'
import importlib.util, subprocess, sys

required = {
    "peft": "peft",
    "accelerate": "accelerate",
    "pyarrow": "pyarrow",
    "pandas": "pandas",
    "huggingface_hub": "huggingface_hub",
    "sglang": "sglang[all]",
}
missing = [pkg for mod, pkg in required.items() if importlib.util.find_spec(mod) is None]
if missing:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])
PY

# 3. Download dataset splits and pre-cache base model
python3 - <<PY
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="${HF_DATASET_REPO}",
    repo_type="dataset",
    local_dir="data/processed",
    allow_patterns=["*.parquet", "*.jsonl"],
)
snapshot_download(
    repo_id="${BASE_MODEL}",
    repo_type="model",
    ignore_patterns=["*.gguf", "*.bin"],
)
PY