import hashlib
import json
import os
import re
from typing import Any
from urllib import request

MAX_TURNS = 8
VALID_TOOLS = {"ask_patient", "order_test", "submit_diagnosis"}
TOOL_CALL_PAT = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)


def norm_text(s: str) -> str:
    s = re.sub(r"['’]", "", s.lower())
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def parse_tool_calls(
    solution_str: str,
) -> tuple[list[dict[str, Any]], int, int, int]:
    """Parse all <tool_call> blocks and track format/hallucination errors."""
    valid_calls: list[dict[str, Any]] = []
    json_errors = 0
    unknown_tools = 0

    for match in TOOL_CALL_PAT.finditer(solution_str):
        raw = match.group(1).strip()
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            json_errors += 1
            continue

        if (
            not isinstance(payload, dict)
            or not isinstance(payload.get("name"), str)
            or not isinstance(payload.get("arguments"), dict)
        ):
            json_errors += 1
            continue

        if payload["name"] not in VALID_TOOLS:
            unknown_tools += 1
            continue

        valid_calls.append(payload)

    total_attempts = len(valid_calls) + json_errors + unknown_tools
    return valid_calls, json_errors, unknown_tools, total_attempts


def extract_submitted_diagnosis(calls: list[dict[str, Any]]) -> str | None:
    for call in reversed(calls):
        if call.get("name") == "submit_diagnosis":
            args = call.get("arguments", {})
            if isinstance(args, dict):
                dx = str(args.get("diagnosis", "")).strip()
                return dx if dx else None
    return None


def tier1_exact_match(pred: str, gold: str, synonyms: list[str]) -> bool:
    pred_n = norm_text(pred)
    if not pred_n:
        return False
    pred_tokens = set(pred_n.split())

    for target in [gold] + list(synonyms):
        target_n = norm_text(target)
        if not target_n:
            continue
        if pred_n == target_n or pred_tokens == set(target_n.split()):
            return True
    return False


def tier2_llm_judge(pred: str, gold: str, synonyms: list[str]) -> bool:
    base_url = os.environ.get("JUDGE_BASE_URL", "").rstrip("/")
    if not base_url:
        return False

    api_key = os.environ.get("JUDGE_API_KEY", "EMPTY")
    model = os.environ.get("JUDGE_MODEL", "Qwen/Qwen2.5-7B-Instruct")
    prompt = (
        f"Ground-truth diagnosis: {gold}\n"
        f"Accepted synonyms: {', '.join(synonyms)}\n"
        f"Doctor's submitted diagnosis: {pred}\n"
        "Are these clinically the same primary diagnosis? "
        "Reject opposite or distinct subtypes (e.g., Hodgkin vs Non-Hodgkin, Type 1 vs Type 2). "
        "Reply strictly YES or NO."
    )

    body = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "max_tokens": 8,
        }
    ).encode("utf-8")

    req = request.Request(
        f"{base_url}/chat/completions",
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    try:
        with request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            text = data["choices"][0]["message"]["content"].strip().upper()
            return text.startswith("YES")
    except Exception:
        return False


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: str,
    extra_info: dict[str, Any] | None = None,
) -> dict[str, float | int]:
    # 1. Parse all tool calls and compute capped format/hallucination penalty
    valid_calls, json_errors, unknown_tools, total_attempts = parse_tool_calls(solution_str)

    # Determinstic Random-reward control: Bernoulli(0.5) on train split only so val always uses real judge
    if os.environ.get("RANDOM_TRAIN_REWARD") == "1" and (extra_info or {}).get("split") == "train":
        seed = os.environ.get("RANDOM_REWARD_SEED", "42")
        case_id = (extra_info or {}).get("case_id", "")
        digest = hashlib.sha256(f"{seed}:{case_id}:{solution_str}".encode("utf-8")).digest()
        score = 1.0 if (digest[0] & 1) else 0.0
        return {
            "score": score,
            "acc": 0.0,
            "json_errors": json_errors,
            "unknown_tools": unknown_tools,
        }

    format_penalty = -min(0.25, 0.05 * (json_errors + unknown_tools))

    # 2. Check for valid final diagnosis submission
    submitted_dx = extract_submitted_diagnosis(valid_calls)
    if not submitted_dx:
        score = round(max(-0.75, -0.5 + format_penalty), 4)
        return {
            "score": score,
            "acc": 0.0,
            "json_errors": json_errors,
            "unknown_tools": unknown_tools,
        }

    # 3. Grade diagnosis (Tier 1 exact/token-set, Tier 2 optional LLM judge)
    synonyms = (extra_info or {}).get("synonyms", [])
    is_correct = tier1_exact_match(submitted_dx, ground_truth, synonyms)
    if not is_correct:
        is_correct = tier2_llm_judge(submitted_dx, ground_truth, synonyms)

    if not is_correct:
        score = round(max(-0.75, 0.0 + format_penalty), 4)
        return {
            "score": score,
            "acc": 0.0,
            "json_errors": json_errors,
            "unknown_tools": unknown_tools,
        }

    # 4. Correctness-gated efficiency bonus using total_attempts (failed calls cannot inflate bonus)
    turns = max(1, min(total_attempts, MAX_TURNS))
    efficiency_bonus = 0.25 * max(0.0, (MAX_TURNS - turns) / (MAX_TURNS - 1))
    score = round(max(-0.75, 1.0 + efficiency_bonus + format_penalty), 4)
    return {
        "score": score,
        "acc": 1.0,
        "json_errors": json_errors,
        "unknown_tools": unknown_tools,
    }