import argparse
import concurrent.futures
import json
import os
import re
from pathlib import Path
from typing import Literal

import pandas as pd
from dotenv import load_dotenv
from google import genai
from google.genai import types
from huggingface_hub import HfApi
from pydantic import BaseModel

PROCESSED_DIR = Path("data/processed")
SFT_CASES_PATH = PROCESSED_DIR / "sft_cases.jsonl"
SFT_PARQUET_PATH = PROCESSED_DIR / "sft.parquet"
CATALOG_PATH = Path("data_prep/lab_catalog.json")

DOCTOR_MODEL = "gemini-4-carbon"
PATIENT_MODEL = "gemini-4-argon"
MAX_TURNS = 8

SYSTEM_PROMPT = (
    "You are a clinical triage physician. Interview the patient, request relevant physical "
    "examinations or diagnostic tests, and submit the most likely primary diagnosis.\n"
    "Available tools:\n"
    "- ask_patient(question): Ask the patient a focused clinical question.\n"
    "- order_test(test_name): Request a physical exam finding or diagnostic test.\n"
    "- submit_diagnosis(diagnosis): Submit your final primary diagnosis to end the encounter.\n"
    "Be thorough but concise. Gather enough evidence before calling submit_diagnosis."
)

PATIENT_SYSTEM_PROMPT = (
    "You are a patient in a clinical exam. Answer ONLY what the doctor specifically asks, "
    "using the chart provided. Stay in first person, be concise (1-3 sentences), never invent "
    "abnormal findings not in your chart, and NEVER state or hint at the diagnosis name."
)


class DoctorAction(BaseModel):
    name: Literal["ask_patient", "order_test", "submit_diagnosis"]
    argument: str


def load_alias_map() -> dict[str, str]:
    catalog = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    alias_map = {}
    for canonical, aliases in catalog.items():
        alias_map[canonical.lower()] = canonical
        for a in aliases:
            alias_map[a.lower()] = canonical
    return alias_map


def lookup_test(test_name: str, osce: dict, alias_map: dict[str, str]) -> str:
    key = alias_map.get(test_name.strip().lower(), test_name.strip()).lower()
    pool = {}
    for k, v in osce.get("Physical_Examination_Findings", {}).items():
        if k != "Vital_Signs":
            pool[k.lower()] = v
    for k, v in osce.get("Test_Results", {}).items():
        pool[k.lower()] = v

    if key in pool:
        val = pool[key]
        return val if isinstance(val, str) else json.dumps(val, ensure_ascii=False)
    for k, v in pool.items():
        if key in k or k in key:
            return v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
    return "Within normal reference range / unremarkable."


def norm_text(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def grade_diagnosis(client: genai.Client, pred: str, gold: str, synonyms: list[str]) -> bool:
    pred_n = norm_text(pred)
    accepted = [norm_text(gold)] + [norm_text(s) for s in synonyms]
    if any(pred_n == a or (len(a) >= 5 and (a in pred_n or pred_n in a)) for a in accepted):
        return True

    prompt = (
        f"Ground-truth diagnosis: {gold}\n"
        f"Accepted synonyms: {', '.join(synonyms)}\n"
        f"Doctor's submitted diagnosis: {pred}\n"
        "Are these clinically the same primary diagnosis? Reply strictly YES or NO."
    )
    resp = client.models.generate_content(
        model=PATIENT_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            thinking_config=types.ThinkingConfig(thinking_level="LOW"),
            temperature=0.0,
            max_output_tokens=10,
        ),
    )
    return resp.text.strip().upper().startswith("YES")


def format_hermes_call(action: DoctorAction) -> str:
    arg_key = {
        "ask_patient": "question",
        "order_test": "test_name",
        "submit_diagnosis": "diagnosis",
    }[action.name]
    payload = {"name": action.name, "arguments": {arg_key: action.argument.strip()}}
    return f"<tool_call>\n{json.dumps(payload, ensure_ascii=False)}\n</tool_call>"


def simulate_case(client: genai.Client, rec: dict, alias_map: dict[str, str]) -> dict:
    osce = rec["OSCE_Examination"]
    pa = osce["Patient_Actor"]
    gold_dx = osce["Correct_Diagnosis"]
    synonyms = rec.get("Diagnosis_Synonyms", [])
    vitals = osce["Physical_Examination_Findings"].get("Vital_Signs", {})
    vitals_str = ", ".join(f"{k.replace('_', ' ')}: {v}" for k, v in vitals.items())

    user_opening = (
        f"Objective: {osce['Objective_for_Doctor']}\n"
        f"Patient Demographics: {pa['Demographics']}\n"
        f"Vitals: {vitals_str}"
    )
    patient_chart = json.dumps(pa, ensure_ascii=False)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_opening},
    ]
    doctor_history = [types.Content(role="user", parts=[types.Part.from_text(text=user_opening)])]
    schema = DoctorAction.model_json_schema()

    submitted_dx = None
    patient_leaked = False
    turns = 0

    # 1. Run multi-turn loop
    for turn in range(1, MAX_TURNS + 1):
        turns = turn
        doc_resp = client.models.generate_content(
            model=DOCTOR_MODEL,
            contents=doctor_history,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT
                + f"\nReturn one JSON tool call with fields 'name' and 'argument'. You have at most {MAX_TURNS} turns total; call submit_diagnosis by turn {MAX_TURNS}.",
                response_mime_type="application/json",
                response_json_schema=schema,
                thinking_config=types.ThinkingConfig(thinking_level="LOW"),
                temperature=0.2,
            ),
        )
        action = DoctorAction.model_validate_json(doc_resp.text)
        hermes_str = format_hermes_call(action)
        messages.append({"role": "assistant", "content": hermes_str})
        doctor_history.append(types.Content(role="model", parts=[types.Part.from_text(text=hermes_str)]))

        if action.name == "submit_diagnosis":
            submitted_dx = action.argument.strip()
            messages.append({"role": "tool", "content": "Diagnosis submitted."})
            break

        if action.name == "ask_patient":
            pat_resp = client.models.generate_content(
                model=PATIENT_MODEL,
                contents=f"Patient Chart:\n{patient_chart}\n\nDoctor asks: {action.argument}",
                config=types.GenerateContentConfig(
                    system_instruction=PATIENT_SYSTEM_PROMPT,
                    thinking_config=types.ThinkingConfig(thinking_level="LOW"),
                    temperature=0.0,
                ),
            )
            obs = pat_resp.text.strip()
            if len(gold_dx) >= 5 and re.search(rf"\b{re.escape(gold_dx.lower())}\b", obs.lower()):
                patient_leaked = True
        else:
            obs = lookup_test(action.argument, osce, alias_map)

        messages.append({"role": "tool", "content": obs})
        doctor_history.append(types.Content(role="user", parts=[types.Part.from_text(text=f"Tool result: {obs}")]))

    # 2. Grade and filter trajectory
    correct = bool(submitted_dx) and grade_diagnosis(client, submitted_dx, gold_dx, synonyms)
    keep = correct and (2 <= turns <= MAX_TURNS) and not patient_leaked

    return {
        "case_id": rec["case_id"],
        "keep": keep,
        "correct": correct,
        "turns": turns,
        "patient_leaked": patient_leaked,
        "gold_dx": gold_dx,
        "pred_dx": submitted_dx or "",
        "messages": messages,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--hf-repo", type=str, default="")
    args = parser.parse_args()

    # 1. Load env, client, and SFT cases
    load_dotenv()
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY missing in environment or .env")
    client = genai.Client(api_key=api_key)

    cases = [json.loads(l) for l in SFT_CASES_PATH.open("r", encoding="utf-8") if l.strip()][: args.limit]
    alias_map = load_alias_map()

    # 2. Simulate concurrently
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(simulate_case, client, rec, alias_map): rec["case_id"] for rec in cases}
        for i, fut in enumerate(concurrent.futures.as_completed(futures), 1):
            cid = futures[fut]
            try:
                res = fut.result()
                results.append(res)
                print(
                    f"[{i}/{len(cases)}] {cid} | keep={res['keep']} | turns={res['turns']} "
                    f"| leak={res['patient_leaked']} | pred='{res['pred_dx']}' | gold='{res['gold_dx']}'"
                )
            except Exception as exc:
                print(f"[{i}/{len(cases)}] {cid} | error={exc}")

    # 3. Save kept trajectories
    kept = [r for r in results if r["keep"]]
    print(f"\nSimulated={len(results)} | Kept={len(kept)} | Rejected={len(results) - len(kept)}")

    if args.limit <= 5 and kept:
        print("\n=== SAMPLE SFT TRANSCRIPT 0 ===")
        for m in kept[0]["messages"]:
            print(f"[{m['role'].upper()}] {m['content']}\n")

    if kept:
        df = pd.DataFrame(
            [{"case_id": r["case_id"], "turns": r["turns"], "messages": r["messages"]} for r in kept]
        )
        df.to_parquet(SFT_PARQUET_PATH, index=False)
        print(f"{len(kept)} SFT trajectories written to: {SFT_PARQUET_PATH}")

    # 4. Upload to Hugging Face if requested
    if args.hf_repo and kept:
        api = HfApi()
        api.upload_file(
            path_or_fileobj=str(SFT_PARQUET_PATH),
            path_in_repo="sft.parquet",
            repo_id=args.hf_repo,
            repo_type="dataset",
            commit_message=f"Upload {len(kept)} rejection-sampled SFT trajectories",
        )
        print(f"sft.parquet uploaded to Hugging Face dataset: {args.hf_repo}")


if __name__ == "__main__":
    main()