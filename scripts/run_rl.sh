#!/usr/bin/env bash
set -euo pipefail

# Usage: bash scripts/run_rl.sh <grpo|gspo|cispo> [--smoke|full] [extra hydra overrides...]
ALGO="${1:-}"
MODE="${2:-full}"

case "${ALGO}" in
    grpo)  LOSS_MODE="vanilla" ;;
    gspo)  LOSS_MODE="gspo" ;;
    cispo) LOSS_MODE="cispo" ;;
    *)
        echo "Usage: bash scripts/run_rl.sh <grpo|gspo|cispo> [--smoke|full] [extra hydra overrides...]"
        exit 1
        ;;
esac

EXTRA_ARGS=()
if [[ "${MODE}" != "--smoke" && "${MODE}" != "full" ]]; then
    EXTRA_ARGS+=("${MODE}")
    MODE="full"
fi
if [[ $# -gt 2 ]]; then
    EXTRA_ARGS+=("${@:3}")
fi

# 1. Ensure SGLang Patient/Measurement/Judge server is running on GPU 1
SERVER_PORT="${SERVER_PORT:-8001}"
if ! curl -sf "http://127.0.0.1:${SERVER_PORT}/health" >/dev/null 2>&1; then
    SERVER_GPU_ID=1 SERVER_PORT="${SERVER_PORT}" bash scripts/start_server.sh
fi

# 2. Export env vars for env/clinical_tools.py and env/reward.py
export PATIENT_BASE_URL="http://127.0.0.1:${SERVER_PORT}/v1"
export MEASUREMENT_BASE_URL="http://127.0.0.1:${SERVER_PORT}/v1"
export JUDGE_BASE_URL="http://127.0.0.1:${SERVER_PORT}/v1"
export PATIENT_MODEL="${PATIENT_MODEL:-Qwen/Qwen2.5-7B-Instruct}"
export PYTHONPATH="${PWD}:${PYTHONPATH:-}"

SFT_MODEL_PATH="${SFT_MODEL_PATH:-checkpoints/qwen2.5-7b-clinical-sft-v2}"

# 3. Configure smoke vs. full 3-epoch (~93 steps) run
if [[ "${MODE}" == "--smoke" ]]; then
    EXP_NAME="clinical-${ALGO}-v2-smoke"
    STEP_ARGS=(
        "trainer.total_epochs=1"
        "trainer.total_training_steps=5"
        "trainer.test_freq=5"
        "trainer.save_freq=5"
        "trainer.val_before_train=True"
    )
else
    EXP_NAME="clinical-${ALGO}-v2"
    STEP_ARGS=(
        "trainer.total_epochs=3"
        "trainer.test_freq=15"
        "trainer.save_freq=15"
        "trainer.val_before_train=True"
    )
fi

if [[ "${RANDOM_TRAIN_REWARD:-0}" == "1" ]]; then
    export RANDOM_TRAIN_REWARD=1
    EXP_NAME="${EXP_NAME}-random"
fi

LOGGER="['console']"
if [[ -n "${WANDB_API_KEY:-}" ]]; then
    LOGGER="['console','wandb']"
fi

export RAY_DEDUP_LOGS=1
export RAY_DISABLE_DOCKER_CPU_WARNING=1
export PYTHONWARNINGS="ignore::UserWarning,ignore::FutureWarning"
export VERL_LOGGING_LEVEL=WARNING

# 4. Launch verl multi-turn RLVR on GPU 0
CUDA_VISIBLE_DEVICES=0 python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    actor_rollout_ref.actor.policy_loss.loss_mode="${LOSS_MODE}" \
    data.train_files=data/processed/train.parquet \
    data.val_files=data/processed/val.parquet \
    data.train_batch_size=16 \
    data.max_prompt_length=1024 \
    data.max_response_length=3072 \
    data.filter_overlong_prompts=True \
    data.truncation=error \
    data.return_raw_chat=True \
    actor_rollout_ref.model.path="${SFT_MODEL_PATH}" \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0.05 \
    actor_rollout_ref.actor.optim.optimizer=AdamW8bit \
    actor_rollout_ref.actor.optim.optimizer_impl=bitsandbytes.optim \
    actor_rollout_ref.actor.ppo_mini_batch_size=16 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.entropy_checkpointing=True \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.actor.checkpoint.save_contents="['model']" \
    actor_rollout_ref.rollout.name=sglang \
    actor_rollout_ref.rollout.n=8 \
    actor_rollout_ref.rollout.temperature=0.8 \
    actor_rollout_ref.rollout.top_p=0.95 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.45 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=2 \
    actor_rollout_ref.rollout.multi_turn.enable=True \
    actor_rollout_ref.rollout.agent.default_agent_loop=tool_agent \
    actor_rollout_ref.rollout.multi_turn.max_assistant_turns=8 \
    actor_rollout_ref.rollout.multi_turn.tool_config_path=configs/clinical_tools.yaml \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=2 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16 \
    actor_rollout_ref.ref.fsdp_config.model_dtype=bfloat16 \
    reward.custom_reward_function.path=env/reward.py \
    reward.custom_reward_function.name=compute_score \
    trainer.critic_warmup=0 \
    trainer.logger="${LOGGER}" \
    trainer.project_name=clinical-rlvr \
    trainer.experiment_name="${EXP_NAME}" \
    trainer.n_gpus_per_node=1 \
    trainer.nnodes=1 \
    trainer.default_local_dir="checkpoints/${EXP_NAME}" \
    "${STEP_ARGS[@]}" \
    "${EXTRA_ARGS[@]}"