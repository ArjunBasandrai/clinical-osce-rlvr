import json
import os
import time
from pathlib import Path
from typing import Any
from urllib import request

CATALOG_PATH = Path("data_prep/lab_catalog.json")
DEFAULT_NORMAL = "Within normal reference range / unremarkable."

PATIENT_SYSTEM_PROMPT = (
    "You are a standardized patient in a clinical exam. Follow these rules strictly:\n"
    "1. Answer ONLY what the doctor directly asks, using ONLY the provided Patient Chart.\n"
    "2. Speak in first person, naturally and concisely (1-3 sentences).\n"
    "3. If asked about a symptom or history item not in the chart, deny it or say you are unsure.\n"
    "4. Never volunteer unasked information, never invent abnormal findings, and NEVER state or hint at the diagnosis."
)

MEASUREMENT_SYSTEM_PROMPT = (
    "You are a clinical chart reader returning physical exam and diagnostic test results. Follow these rules strictly:\n"
    "1. Match the doctor's requested test or exam against ONLY the provided Findings JSON.\n"
    "2. If a matching finding exists (even under a different clinical phrasing or nested key), return ONLY the exact finding concisely.\n"
    f"3. If the requested test or exam is absent from the JSON, reply strictly: {DEFAULT_NORMAL}\n"
    "4. Never invent values, never interpret or diagnose, and NEVER reveal or hint at the diagnosis."
)


def load_alias_map(catalog_path: Path = CATALOG_PATH) -> dict[str, str]:
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    alias_map = {}
    for canonical, aliases in catalog.items():
        alias_map[canonical.lower()] = canonical
        for alias in aliases:
            alias_map[alias.lower()] = canonical
    return alias_map


def _post_chat_completion(
    base_url: str,
    system_prompt: str,
    user_content: str,
    max_tokens: int = 160,
    timeout: int = 20,
) -> str:
    api_key = os.environ.get("PATIENT_API_KEY", "EMPTY")
    model = os.environ.get("PATIENT_MODEL", "Qwen/Qwen2.5-7B-Instruct")

    body = json.dumps(
        {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            "temperature": 0.0,
            "max_tokens": max_tokens,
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
    with request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"].strip()


def query_patient_server(patient_actor: dict[str, Any], question: str) -> str:
    base_url = os.environ.get("PATIENT_BASE_URL", "").rstrip("/")
    if not base_url:
        raise RuntimeError("PATIENT_BASE_URL is not set.")
    user_content = (
        f"Patient Chart:\n{json.dumps(patient_actor, ensure_ascii=False)}\n\n"
        f"Doctor asks: {question}"
    )
    return _post_chat_completion(base_url, PATIENT_SYSTEM_PROMPT, user_content, max_tokens=160)


def query_measurement_server(osce: dict[str, Any], test_name: str) -> str:
    base_url = (os.environ.get("MEASUREMENT_BASE_URL") or os.environ.get("PATIENT_BASE_URL") or "").rstrip("/")
    if not base_url:
        return DEFAULT_NORMAL

    findings = {
        "Physical_Examination_Findings": osce.get("Physical_Examination_Findings", {}),
        "Test_Results": osce.get("Test_Results", {}),
    }
    user_content = (
        f"Findings JSON:\n{json.dumps(findings, ensure_ascii=False)}\n\n"
        f"Requested test/exam: {test_name}"
    )
    return _post_chat_completion(base_url, MEASUREMENT_SYSTEM_PROMPT, user_content, max_tokens=160)


def lookup_test(
    test_name: str,
    osce: dict[str, Any],
    alias_map: dict[str, str],
) -> tuple[str, bool]:
    # 1. Exact catalog match (normalize both query and chart keys)
    key = alias_map.get(test_name.strip().lower(), test_name.strip()).lower()
    pool: dict[str, Any] = {}

    for k, v in osce.get("Physical_Examination_Findings", {}).items():
        if k != "Vital_Signs":
            canon_k = alias_map.get(k.strip().lower(), k.strip()).lower()
            pool[canon_k] = v
    for k, v in osce.get("Test_Results", {}).items():
        canon_k = alias_map.get(k.strip().lower(), k.strip()).lower()
        pool[canon_k] = v

    if key in pool:
        val = pool[key]
        return (val if isinstance(val, str) else json.dumps(val, ensure_ascii=False)), True

    # 2. Catalog miss
    return DEFAULT_NORMAL, False


class ClinicalEnvSession:
    def __init__(self, osce_json: str | dict[str, Any], alias_map: dict[str, str] | None = None):
        self.osce = json.loads(osce_json) if isinstance(osce_json, str) else osce_json
        self.alias_map = alias_map if alias_map is not None else load_alias_map()
        self.submitted_diagnosis: str | None = None
        self.done: bool = False
        self.stats: dict[str, float | int] = {
            "catalog_hits": 0,
            "catalog_misses": 0,
            "llm_fallback_calls": 0,
            "llm_fallback_errors": 0,
            "llm_fallback_time_s": 0.0,
            "patient_errors": 0,
        }

    def execute(self, tool_name: str, arguments: dict[str, Any]) -> tuple[str, bool]:
        # 1. Patient interview
        if tool_name == "ask_patient":
            question = str(arguments.get("question", "")).strip()
            if not question:
                return "Error: empty question.", False
            try:
                return query_patient_server(self.osce["Patient_Actor"], question), False
            except Exception:
                self.stats["patient_errors"] += 1
                return "Error: patient response timed out.", False

        # 2. Hybrid test/exam lookup (exact catalog -> Measurement Agent fallback)
        if tool_name == "order_test":
            test_name = str(arguments.get("test_name", "")).strip()
            if not test_name:
                return "Error: empty test_name.", False

            result, hit = lookup_test(test_name, self.osce, self.alias_map)
            if hit:
                self.stats["catalog_hits"] += 1
                return result, False

            self.stats["catalog_misses"] += 1
            if not os.environ.get("PATIENT_BASE_URL", "").strip():
                return DEFAULT_NORMAL, False

            t0 = time.perf_counter()
            self.stats["llm_fallback_calls"] += 1
            try:
                return query_measurement_server(self.osce, test_name), False
            except Exception:
                self.stats["llm_fallback_errors"] += 1
                return DEFAULT_NORMAL, False
            finally:
                self.stats["llm_fallback_time_s"] += time.perf_counter() - t0

        # 3. Final diagnosis submission
        if tool_name == "submit_diagnosis":
            dx = str(arguments.get("diagnosis", "")).strip()
            if not dx:
                return "Error: empty diagnosis.", False
            self.submitted_diagnosis = dx
            self.done = True
            return "Diagnosis submitted.", True

        return f"Error: unknown tool '{tool_name}'.", False