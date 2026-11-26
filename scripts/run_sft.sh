#!/usr/bin/env bash
set -euo pipefail

# 1. Run cold-start LoRA SFT on GPU 0 and merge checkpoint
HF_PUSH_REPO="${HF_SFT_REPO:-}"

CUDA_VISIBLE_DEVICES=0 python3 train/sft_train.py \
    --model-name "${BASE_MODEL:-Qwen/Qwen2.5-7B-Instruct}" \
    --data-path "data/processed/sft.parquet" \
    --tool-config "configs/clinical_tools.yaml" \
    --output-dir "checkpoints/qwen2.5-7b-clinical-sft-v2" \
    --epochs 3 \
    --lr 5e-5 \
    --max-length 4096 \
    --grad-accum 4 \
    --hf-push-repo "${HF_PUSH_REPO}"