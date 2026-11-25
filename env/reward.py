import json
import os
import re
from typing import Any
from urllib import request

MAX_TURNS = 8
TOOL_CALL_PAT = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)


def norm_text(s: str) -> str:
    s = re.sub(r"['’]", "", s.lower())
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def extract_tool_calls(solution_str: str) -> list[dict[str, Any]]:
    calls = []
    for match in TOOL_CALL_PAT.finditer(solution_str):
        try:
            payload = json.loads(match.group(1).strip())
            if isinstance(payload, dict) and "name" in payload:
                calls.append(payload)
        except json.JSONDecodeError:
            continue
    return calls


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
) -> float:
    # 1. Parse tool calls and check for valid final diagnosis
    calls = extract_tool_calls(solution_str)
    submitted_dx = extract_submitted_diagnosis(calls)
    if not submitted_dx:
        return -0.5

    # 2. Grade diagnosis (Tier 1 exact/token-set, Tier 2 optional LLM judge)
    synonyms = (extra_info or {}).get("synonyms", [])
    is_correct = tier1_exact_match(submitted_dx, ground_truth, synonyms)
    if not is_correct:
        is_correct = tier2_llm_judge(submitted_dx, ground_truth, synonyms)

    if not is_correct:
        return 0.0

    # 3. Correctness-gated efficiency bonus (1.00 to 1.25)
    turns = max(1, min(len(calls), MAX_TURNS))
    efficiency_bonus = 0.25 * max(0.0, (MAX_TURNS - turns) / (MAX_TURNS - 1))
    return round(1.0 + efficiency_bonus, 4)