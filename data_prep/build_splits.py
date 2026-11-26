import argparse
import json
import random
import re
from pathlib import Path

import pandas as pd
from huggingface_hub import HfApi

INTERIM_DIR = Path("data/interim")
PROCESSED_DIR = Path("data/processed")
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

PARSED_PATH = INTERIM_DIR / "medqa_parsed.jsonl"
CANDIDATES_PATH = INTERIM_DIR / "medqa_candidates.jsonl"
CATALOG_PATH = Path("data_prep/lab_catalog.json")

MANUAL_DROP_IDS = {"medqa_6439"}
FIG_PAT = re.compile(r"\b(fig\.?\s*[a-z0-9]|figure\s*[a-z0-9]|exhibit)\b", re.IGNORECASE)

SYSTEM_PROMPT = (
    "You are a clinical triage physician. Interview the patient, request relevant physical "
    "examinations or diagnostic tests, and submit the most likely primary diagnosis.\n"
    "Available tools:\n"
    "- ask_patient(question): Ask the patient a focused clinical question.\n"
    "- order_test(test_name): Request a physical exam finding or diagnostic test.\n"
    "- submit_diagnosis(diagnosis): Submit your final primary diagnosis to end the encounter.\n"
    "Be thorough but concise. Gather enough evidence before calling submit_diagnosis."
)


def build_alias_map() -> dict[str, str]:
    catalog = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    alias_map = {}
    for canonical, aliases in catalog.items():
        alias_map[canonical.lower()] = canonical
        for a in aliases:
            alias_map[a.lower()] = canonical
    return alias_map


def normalize_dict(d: dict, alias_map: dict[str, str], skip_keys: set[str] | None = None) -> dict:
    skip_keys = skip_keys or set()
    out = {}
    for k, v in d.items():
        if k in skip_keys:
            out[k] = v
            continue
        canon = alias_map.get(k.strip().lower(), k.strip())
        if canon in out and isinstance(out[canon], str) and isinstance(v, str):
            out[canon] = f"{out[canon]} | {v}"
        else:
            out[canon] = v
    return out


def to_verl_row(rec: dict, split_name: str) -> dict:
    osce = rec["OSCE_Examination"]
    pa = osce["Patient_Actor"]
    vitals = osce["Physical_Examination_Findings"].get("Vital_Signs", {})
    vitals_str = ", ".join(f"{k.replace('_', ' ')}: {v}" for k, v in vitals.items())

    user_msg = (
        f"Objective: {osce['Objective_for_Doctor']}\n"
        f"Patient Demographics: {pa['Demographics']}\n"
        f"Vitals: {vitals_str}"
    )

    osce_str = json.dumps(osce, ensure_ascii=False)
    tools_kwargs = {
        t: {"create_kwargs": {"osce_json": osce_str}}
        for t in ("ask_patient", "order_test", "submit_diagnosis")
    }

    return {
        "data_source": "clinical_triage",
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
        "ability": "medical",
        "reward_model": {
            "style": "rule",
            "ground_truth": osce["Correct_Diagnosis"],
        },
        "extra_info": {
            "case_id": rec["case_id"],
            "split": split_name,
            "synonyms": rec["Diagnosis_Synonyms"],
            "osce_json": osce_str,
            "tools_kwargs": tools_kwargs,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hf-repo", type=str, default="")
    args = parser.parse_args()

    # 1. Load parsed cases and raw stems
    parsed_rows = [json.loads(l) for l in PARSED_PATH.open("r", encoding="utf-8") if l.strip()]
    raw_by_id = {
        f"medqa_{r['raw_idx']}": r["question"]
        for r in map(json.loads, CANDIDATES_PATH.open("r", encoding="utf-8"))
    }
    alias_map = build_alias_map()

    # 2. Drop bad cases and standardize exam/test keys
    clean = []
    dropped = 0
    for rec in parsed_rows:
        cid = rec["case_id"]
        if (
            cid in MANUAL_DROP_IDS
            or not rec.get("solvable_without_image", True)
            or rec.get("diagnosis_leak_flag", False)
            or FIG_PAT.search(raw_by_id.get(cid, ""))
        ):
            dropped += 1
            continue

        osce = rec["OSCE_Examination"]
        osce["Physical_Examination_Findings"] = normalize_dict(
            osce["Physical_Examination_Findings"], alias_map, skip_keys={"Vital_Signs"}
        )
        osce["Test_Results"] = normalize_dict(osce["Test_Results"], alias_map)
        clean.append(rec)

    print(f"Total parsed: {len(parsed_rows)} | Dropped: {dropped} | Clean: {len(clean)}")

    # 3. Deterministic split (115 sft / 80 val / remaining train)
    rng = random.Random(42)
    rng.shuffle(clean)
    sft_cases = clean[:115]
    val_cases = clean[115:195]
    train_cases = clean[195:]

    # 4. Write local artifacts
    sft_path = PROCESSED_DIR / "sft_cases.jsonl"
    with sft_path.open("w", encoding="utf-8") as f:
        for rec in sft_cases:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"{len(sft_cases)} sft cases written to: {sft_path}")

    train_path = PROCESSED_DIR / "train.parquet"
    pd.DataFrame([to_verl_row(r, "train") for r in train_cases]).to_parquet(train_path, index=False)
    print(f"{len(train_cases)} train rows written to: {train_path}")

    val_path = PROCESSED_DIR / "val.parquet"
    pd.DataFrame([to_verl_row(r, "val") for r in val_cases]).to_parquet(val_path, index=False)
    print(f"{len(val_cases)} val rows written to: {val_path}")

    # 5. Upload to Hugging Face if requested
    if args.hf_repo:
        api = HfApi()
        api.upload_folder(
            folder_path=str(PROCESSED_DIR),
            repo_id=args.hf_repo,
            repo_type="dataset",
            commit_message="Upload initial train/val parquet splits and sft cases",
        )
        print(f"Uploaded {PROCESSED_DIR} to Hugging Face dataset: {args.hf_repo}")


if __name__ == "__main__":
    main()