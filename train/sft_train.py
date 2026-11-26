import argparse
from pathlib import Path
from typing import Any

import pandas as pd
import torch
import yaml
from huggingface_hub import HfApi
from peft import LoraConfig, get_peft_model
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)


def load_tool_schemas(tool_config_path: Path | None) -> list[dict[str, Any]] | None:
    if tool_config_path is None:
        return None
    raw = yaml.safe_load(tool_config_path.read_text(encoding="utf-8"))
    if not raw:
        return None

    # Handle verl tool_config_path format: {"tools": [{"tool_schema": {...}}, ...]}
    entries = raw.get("tools", raw) if isinstance(raw, dict) else raw
    schemas: list[dict[str, Any]] = []
    for item in entries:
        if isinstance(item, dict) and "tool_schema" in item:
            schemas.append(item["tool_schema"])
        elif isinstance(item, dict) and "function" in item:
            schemas.append(item)
    if not schemas:
        raise ValueError(f"No valid tool schemas found in {tool_config_path}")
    return schemas


def mask_non_assistant_tokens(
    input_ids: list[int],
    assistant_prefix_ids: list[int],
    im_end_id: int,
) -> list[int]:
    labels = [-100] * len(input_ids)
    plen = len(assistant_prefix_ids)
    i = 0
    n = len(input_ids)

    while i <= n - plen:
        if input_ids[i : i + plen] == assistant_prefix_ids:
            start = i + plen
            end = start
            while end < n and input_ids[end] != im_end_id:
                end += 1
            stop = min(end + 1, n)
            labels[start:stop] = input_ids[start:stop]
            i = stop
        else:
            i += 1
    return labels


class ClinicalSFTDataset(Dataset):
    def __init__(
        self,
        parquet_path: Path,
        tokenizer,
        max_length: int,
        tool_schemas: list[dict[str, Any]] | None = None,
    ):
        df = pd.read_parquet(parquet_path)
        prefix_ids = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
        im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
        if im_end_id is None or im_end_id < 0:
            raise ValueError("Tokenizer missing <|im_end|> special token.")

        self.samples = []
        for row in df.itertuples(index=False):
            messages = [dict(m) for m in list(row.messages)]
            text = tokenizer.apply_chat_template(
                messages,
                tools=tool_schemas,
                tokenize=False,
                add_generation_prompt=False,
            )
            enc = tokenizer(
                text,
                truncation=True,
                max_length=max_length,
                add_special_tokens=False,
            )
            input_ids = enc["input_ids"]
            labels = mask_non_assistant_tokens(input_ids, prefix_ids, im_end_id)
            if any(x != -100 for x in labels):
                self.samples.append(
                    {
                        "input_ids": input_ids,
                        "attention_mask": enc["attention_mask"],
                        "labels": labels,
                    }
                )

        if not self.samples:
            raise RuntimeError("No valid SFT samples after assistant-only masking.")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, list[int]]:
        return self.samples[idx]


class PadCollator:
    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, features: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        max_len = max(len(f["input_ids"]) for f in features)
        batch_ids, batch_mask, batch_labels = [], [], []
        for f in features:
            pad = max_len - len(f["input_ids"])
            batch_ids.append(f["input_ids"] + [self.pad_token_id] * pad)
            batch_mask.append(f["attention_mask"] + [0] * pad)
            batch_labels.append(f["labels"] + [-100] * pad)
        return {
            "input_ids": torch.tensor(batch_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_mask, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--data-path", type=str, default="data/processed/sft.parquet")
    parser.add_argument("--tool-config", type=str, default="configs/clinical_tools.yaml")
    parser.add_argument("--output-dir", type=str, default="checkpoints/qwen2.5-7b-clinical-sft-v2")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--hf-push-repo", type=str, default="")
    args = parser.parse_args()

    # 1. Load tokenizer, tool schemas, and dataset
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    tool_schemas = load_tool_schemas(Path(args.tool_config)) if args.tool_config else None
    dataset = ClinicalSFTDataset(Path(args.data_path), tokenizer, args.max_length, tool_schemas)
    print(f"Loaded {len(dataset)} masked SFT trajectories (tools={len(tool_schemas or [])}).")

    # 2. Load base model in bf16 and attach LoRA
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map="auto",
        trust_remote_code=True,
    )
    model.config.use_cache = False

    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    # 3. Train LoRA adapter
    tmp_dir = Path(args.output_dir).with_name(Path(args.output_dir).name + "_lora_tmp")
    train_args = TrainingArguments(
        output_dir=str(tmp_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=5,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=5,
        save_strategy="no",
        report_to="none",
        remove_unused_columns=False,
        seed=42,
    )

    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=dataset,
        data_collator=PadCollator(tokenizer.pad_token_id),
    )
    trainer.train()

    # 4. Merge LoRA into standalone HF checkpoint for verl
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    merged = model.merge_and_unload()
    merged.save_pretrained(out_dir, safe_serialization=True)
    tokenizer.save_pretrained(out_dir)
    print(f"Merged SFT checkpoint saved to: {out_dir}")

    # 5. Push merged checkpoint to Hugging Face if requested
    if args.hf_push_repo:
        api = HfApi()
        api.create_repo(repo_id=args.hf_push_repo, repo_type="model", exist_ok=True, private=True)
        api.upload_folder(
            folder_path=str(out_dir),
            repo_id=args.hf_push_repo,
            repo_type="model",
            commit_message="Upload merged Qwen2.5-7B-Instruct cold-start clinical SFT v2 checkpoint",
        )
        print(f"Uploaded merged checkpoint to: {args.hf_push_repo}")


if __name__ == "__main__":
    main()