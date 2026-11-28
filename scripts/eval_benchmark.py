import argparse
import concurrent.futures
import hashlib
import json
import os
import threading
import time
from pathlib import Path
from typing import Any
from urllib import request

import pandas as pd
import yaml

from env.clinical_tools import ClinicalEnvSession, load_alias_map
from env.reward import (
    MAX_TURNS,
    compute_score,
    extract_submitted_diagnosis,
    parse_tool_calls,
    tier1_exact_match,
    tier2_llm_judge,
)


def load_tool_schemas(path: Path) -> list[dict[str, Any]]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    entries = raw.get("tools", raw) if isinstance(raw, dict) else raw
    return [item["tool_schema"] if "tool_schema" in item else item for item in entries]


def call_doctor(
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    temperature: float,
    top_p: float,
    max_tokens: int,
    seed: int,
) -> tuple[str, dict[str, int]]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "tools": tools,
        "temperature": temperature,
        "top_p": top_p if temperature > 0 else 1.0,
        "max_tokens": max_tokens,
        "seed": seed,
    }
    req = request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
        method="POST",
    )
    with request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    content = data["choices"][0]["message"].get("content") or ""
    usage = data.get("usage") or {}
    return content, {
        "prompt_tokens": int(usage.get("prompt_tokens", 0)),
        "completion_tokens": int(usage.get("completion_tokens", 0)),
    }


def run_episode(
    row: dict[str, Any],
    sample_idx: int,
    args: argparse.Namespace,
    tools: list[dict[str, Any]],
    alias_map: dict[str, str],
    config_hash: str,
) -> dict[str, Any]:
    extra = row["extra_info"]
    case_id = extra["case_id"]
    gold_dx = row["reward_model"]["ground_truth"]
    synonyms = list(extra.get("synonyms", []))
    session = ClinicalEnvSession(extra["osce_json"], alias_map=alias_map)

    messages = [dict(m) for m in list(row["prompt"])]
    assistant_outputs: list[str] = []
    tool_trace: list[dict[str, Any]] = []
    n_ask = n_test = n_submit = 0
    total_prompt_tok = total_comp_tok = 0
    t0 = time.perf_counter()

    seed = args.seed + sample_idx * 10000 + int(hashlib.md5(case_id.encode()).hexdigest()[:6], 16) % 10000

    for turn in range(1, MAX_TURNS + 1):
        content, usage = call_doctor(
            base_url=args.doctor_url,
            model=args.model_id,
            messages=messages,
            tools=tools,
            temperature=args.temperature,
            top_p=args.top_p,
            max_tokens=args.max_tokens_per_turn,
            seed=seed + turn,
        )
        total_prompt_tok += usage["prompt_tokens"]
        total_comp_tok += usage["completion_tokens"]
        assistant_outputs.append(content)
        messages.append({"role": "assistant", "content": content})

        valid_calls, json_err, unk_err, _ = parse_tool_calls(content)
        if not valid_calls:
            if json_err or unk_err:
                obs = "Error: invalid tool call format. Use valid JSON inside <tool_call> tags."
                messages.append({"role": "tool", "tool_call_id": f"call_{turn}_err", "content": obs})
                tool_trace.append({"turn": turn, "tool": "INVALID", "obs": obs})
                continue
            break

        done = False
        for c_idx, call in enumerate(valid_calls):
            name = call["name"]
            c_args = call["arguments"]
            if name == "ask_patient":
                n_ask += 1
            elif name == "order_test":
                n_test += 1
            elif name == "submit_diagnosis":
                n_submit += 1

            obs, call_done = session.execute(name, c_args)
            messages.append(
                {"role": "tool", "tool_call_id": f"call_{turn}_{c_idx}", "content": obs}
            )
            tool_trace.append({"turn": turn, "tool": name, "args": c_args, "obs": obs})
            if call_done:
                done = True
                break
        if done:
            break

    solution_str = "\n".join(assistant_outputs)
    valid_calls, json_errors, unknown_tools, total_attempts = parse_tool_calls(solution_str)
    submitted_dx = extract_submitted_diagnosis(valid_calls)

    tier1_ok = bool(submitted_dx) and tier1_exact_match(submitted_dx, gold_dx, synonyms)
    tier2_qwen_ok = tier1_ok or (bool(submitted_dx) and tier2_llm_judge(submitted_dx, gold_dx, synonyms))
    reward_dict = compute_score("clinical_triage", solution_str, gold_dx, {"synonyms": synonyms, "split": "test"})

    return {
        "model_tag": args.model_tag,
        "model_id": args.model_id,
        "mode": args.mode,
        "case_id": case_id,
        "sample_idx": sample_idx,
        "gold_dx": gold_dx,
        "synonyms": synonyms,
        "submitted_dx": submitted_dx,
        "submitted": submitted_dx is not None,
        "tier1_correct": tier1_ok,
        "tier2_qwen_correct": tier2_qwen_ok,
        "reward_score": reward_dict["score"],
        "turns": len(assistant_outputs),
        "total_tool_attempts": total_attempts,
        "n_ask_patient": n_ask,
        "n_order_test": n_test,
        "n_submit_diagnosis": n_submit,
        "json_errors": json_errors,
        "unknown_tools": unknown_tools,
        "prompt_tokens": total_prompt_tok,
        "completion_tokens": total_comp_tok,
        "latency_s": round(time.perf_counter() - t0, 3),
        "session_stats": session.stats,
        "config_hash": config_hash,
        "tool_trace": tool_trace,
        "messages": messages,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-tag", required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--test-parquet", default="data/processed/test.parquet")
    parser.add_argument("--tool-config", default="configs/clinical_tools.yaml")
    parser.add_argument("--doctor-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--mode", choices=["greedy", "sampled"], default="greedy")
    parser.add_argument("--n-samples", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-tokens-per-turn", type=int, default=384)
    parser.add_argument("--concurrency", type=int, default=48)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--out-dir", default="results/eval")
    args = parser.parse_args()

    out_path = Path(args.out_dir) / args.model_tag / f"{args.mode}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Resume support: skip already-written (case_id, sample_idx) pairs
    completed: set[tuple[str, int]] = set()
    if out_path.exists():
        for line in out_path.open("r", encoding="utf-8"):
            if line.strip():
                rec = json.loads(line)
                completed.add((rec["case_id"], int(rec["sample_idx"])))

    df = pd.read_parquet(args.test_parquet)
    rows = df.to_dict(orient="records")
    if args.limit > 0:
        rows = rows[: args.limit]

    tools = load_tool_schemas(Path(args.tool_config))
    alias_map = load_alias_map()
    cfg_blob = json.dumps(
        {
            "mode": args.mode,
            "n_samples": args.n_samples,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "max_tokens_per_turn": args.max_tokens_per_turn,
            "seed": args.seed,
            "tools": tools,
        },
        sort_keys=True,
    )
    config_hash = hashlib.sha256(cfg_blob.encode()).hexdigest()[:12]

    tasks = [
        (row, s)
        for row in rows
        for s in range(args.n_samples)
        if (row["extra_info"]["case_id"], s) not in completed
    ]
    print(
        f"[{args.model_tag} | {args.mode}] Total={len(rows) * args.n_samples} | "
        f"Already done={len(completed)} | Remaining={len(tasks)}"
    )
    if not tasks:
        return

    lock = threading.Lock()
    done_cnt = 0
    correct_cnt = 0
    t_start = time.perf_counter()

    with out_path.open("a", encoding="utf-8") as fout:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            futs = [
                pool.submit(run_episode, row, s, args, tools, alias_map, config_hash)
                for row, s in tasks
            ]
            for fut in concurrent.futures.as_completed(futs):
                rec = fut.result()
                with lock:
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()
                    done_cnt += 1
                    correct_cnt += int(rec["tier2_qwen_correct"])
                    if done_cnt % 25 == 0 or done_cnt == len(tasks):
                        elapsed = time.perf_counter() - t_start
                        print(
                            f"  [{done_cnt}/{len(tasks)}] running_acc={correct_cnt/done_cnt:.3f} "
                            f"({elapsed:.1f}s)"
                        )


if __name__ == "__main__":
    main()