import argparse
import json
import os
import re
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

INTERIM_DIR = Path("data/interim")
CANDIDATES_PATH = INTERIM_DIR / "medqa_candidates.jsonl"
DRY_RUN_OUT = INTERIM_DIR / "parsed_dry_run.jsonl"
BATCH_REQ_PATH = INTERIM_DIR / "batch_requests.jsonl"
BATCH_META_PATH = INTERIM_DIR / "batch_job.json"
PARSED_OUT = INTERIM_DIR / "medqa_parsed.jsonl"

MODEL_ID = "gemini-4-argon"

SYSTEM_PROMPT = """You convert USMLE clinical vignettes into structured AgentClinic OSCE JSON records for a multi-turn diagnostic simulation.

Rules:
1. Stay strictly faithful to the source vignette. Never invent abnormal symptoms, physical findings, or lab results not present in the vignette.
2. NEVER mention, hint at, or leak the diagnosis (or its synonyms) inside objective_for_doctor, patient_actor, physical_exam_findings, or test_results.
3. For vital_signs, extract all stated vitals; if a standard vital sign is not mentioned, fill in an age-appropriate normal baseline (e.g., "36.8°C (98.2°F)").
4. Put bedside physical exam findings in physical_exam_findings (using standard system names like "Cardiovascular Examination", "Neurological Examination", "Abdominal Examination", "Skin Examination").
5. Put laboratory tests, imaging, ECG, biopsy, and microbiology results in test_results using standard clinical test names (e.g., "Complete Blood Count", "Basic Metabolic Panel", "Urinalysis", "Chest X-Ray", "ECG", "Liver Function Tests"). Split bundled labs into clean individual tests when appropriate.
6. Set correct_diagnosis to the clean, properly capitalized diagnosis from the ground-truth answer (fix typos/stray quotes, do not change the medical meaning).
7. Provide 4 to 8 clinically equivalent diagnosis_synonyms (common abbreviations, alternate names, or spelling variants a physician would accept as identical).
8. Set solvable_without_image to false ONLY if the vignette clearly requires viewing an omitted figure/photo/radiograph/ECG to reach the diagnosis."""


class NamedFinding(BaseModel):
    name: str = Field(description="Standard clinical exam or diagnostic test name")
    result: str = Field(description="Exact findings from the vignette")


class VitalSigns(BaseModel):
    Temperature: str
    Blood_Pressure: str
    Heart_Rate: str
    Respiratory_Rate: str


class PatientActor(BaseModel):
    Demographics: str = Field(description="e.g., '35-year-old female'")
    History: str = Field(description="Concise clinical history in third person")
    Primary_Symptom: str
    Secondary_Symptoms: list[str]
    Past_Medical_History: str
    Social_History: str
    Review_of_Systems: str


class ParsedCase(BaseModel):
    solvable_without_image: bool
    objective_for_doctor: str
    patient_actor: PatientActor
    vital_signs: VitalSigns
    physical_exam_findings: list[NamedFinding]
    test_results: list[NamedFinding]
    correct_diagnosis: str
    diagnosis_synonyms: list[str]


def build_user_prompt(row: dict) -> str:
    clean_ans = row["answer"].strip().strip('"').strip("'").strip()
    return (
        f"USMLE Vignette:\n{row['question'].strip()}\n\n"
        f"Ground-Truth Diagnosis Answer:\n{clean_ans}"
    )


def to_agentclinic_record(raw_row: dict, parsed: ParsedCase) -> dict:
    """Convert validated Pydantic output into AgentClinic OSCE_Examination structure."""
    phys_exam: dict = {"Vital_Signs": parsed.vital_signs.model_dump()}
    for item in parsed.physical_exam_findings:
        phys_exam[item.name.strip()] = item.result.strip()

    tests: dict = {}
    for item in parsed.test_results:
        tests[item.name.strip()] = item.result.strip()

    pa = parsed.patient_actor
    osce = {
        "Objective_for_Doctor": parsed.objective_for_doctor.strip(),
        "Patient_Actor": {
            "Demographics": pa.Demographics.strip(),
            "History": pa.History.strip(),
            "Symptoms": {
                "Primary_Symptom": pa.Primary_Symptom.strip(),
                "Secondary_Symptoms": [s.strip() for s in pa.Secondary_Symptoms if s.strip()],
            },
            "Past_Medical_History": pa.Past_Medical_History.strip(),
            "Social_History": pa.Social_History.strip(),
            "Review_of_Systems": pa.Review_of_Systems.strip(),
        },
        "Physical_Examination_Findings": phys_exam,
        "Test_Results": tests,
        "Correct_Diagnosis": parsed.correct_diagnosis.strip(),
    }

    # Check for accidental diagnosis leak into patient-facing text
    visible_blob = json.dumps(
        [osce["Objective_for_Doctor"], osce["Patient_Actor"]], ensure_ascii=False
    ).lower()
    diag_lower = osce["Correct_Diagnosis"].lower()
    leaked = len(diag_lower) >= 5 and bool(
        re.search(rf"\b{re.escape(diag_lower)}\b", visible_blob)
    )

    return {
        "case_id": f"medqa_{raw_row['raw_idx']}",
        "raw_idx": raw_row["raw_idx"],
        "meta_info": raw_row.get("meta_info", ""),
        "solvable_without_image": parsed.solvable_without_image,
        "diagnosis_leak_flag": leaked,
        "Diagnosis_Synonyms": [s.strip() for s in parsed.diagnosis_synonyms if s.strip()],
        "OSCE_Examination": osce,
    }


def load_candidates() -> list[dict]:
    with CANDIDATES_PATH.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def get_client() -> genai.Client:
    load_dotenv()
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY missing in environment or .env")
    return genai.Client(api_key=api_key)


def run_dry_run(limit: int) -> None:
    client = get_client()
    rows = load_candidates()[:limit]
    schema = ParsedCase.model_json_schema()

    records = []
    tot_in = tot_out = tot_think = 0

    for i, row in enumerate(rows):
        resp = client.models.generate_content(
            model=MODEL_ID,
            contents=build_user_prompt(row),
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                response_mime_type="application/json",
                response_json_schema=schema,
                thinking_config=types.ThinkingConfig(thinking_level="LOW"),
                temperature=0.0,
            ),
        )
        parsed = ParsedCase.model_validate_json(resp.text)
        rec = to_agentclinic_record(row, parsed)
        records.append(rec)

        usage = resp.usage_metadata
        in_tok = getattr(usage, "prompt_token_count", 0) or 0
        out_tok = getattr(usage, "candidates_token_count", 0) or 0
        think_tok = getattr(usage, "thoughts_token_count", 0) or 0
        tot_in += in_tok
        tot_out += out_tok
        tot_think += think_tok

        print(
            f"[{i + 1}/{limit}] case_id={rec['case_id']} | "
            f"dx={rec['OSCE_Examination']['Correct_Diagnosis']} | "
            f"solvable={rec['solvable_without_image']} | "
            f"leak={rec['diagnosis_leak_flag']} | "
            f"tok(in/out/think)={in_tok}/{out_tok}/{think_tok}"
        )

    with DRY_RUN_OUT.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # Project Batch API cost for all 707 candidates ($1/1M in, $5/1M out+think thru Nov 30)
    n_total = len(load_candidates())
    avg_in = tot_in / limit
    avg_out_billed = (tot_out + tot_think) / limit
    est_batch_usd = (n_total * avg_in / 1e6) * 1.00 + (n_total * avg_out_billed / 1e6) * 5.00

    print(f"\nAvg tokens/case: in={avg_in:.0f}, out={tot_out/limit:.0f}, think={tot_think/limit:.0f}")
    print(f"Estimated Batch API cost ({n_total} cases, thru Nov 30): ${est_batch_usd:.2f}")
    print(f"{len(records)} dry-run cases written to: {DRY_RUN_OUT}")
    print("\n=== SAMPLE PARSED CASE 0 ===")
    print(json.dumps(records[0], indent=2, ensure_ascii=False))


def run_batch_submit() -> None:
    client = get_client()
    rows = load_candidates()
    schema = ParsedCase.model_json_schema()

    with BATCH_REQ_PATH.open("w", encoding="utf-8") as f:
        for row in rows:
            line = {
                "key": f"medqa_{row['raw_idx']}",
                "request": {
                    "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
                    "contents": [{"role": "user", "parts": [{"text": build_user_prompt(row)}]}],
                    "generationConfig": {
                        "responseMimeType": "application/json",
                        "responseJsonSchema": schema,
                        "thinkingConfig": {"thinkingLevel": "LOW"},
                        "temperature": 0.0,
                    },
                },
            }
            f.write(json.dumps(line, ensure_ascii=False) + "\n")

    print(f"{len(rows)} batch requests written to: {BATCH_REQ_PATH}")
    uploaded = client.files.upload(
        file=str(BATCH_REQ_PATH),
        config=types.UploadFileConfig(display_name="medqa-osce-parse", mime_type="jsonl"),
    )
    print(f"Batch input uploaded: {uploaded.name}")

    job = client.batches.create(
        model=MODEL_ID,
        src=uploaded.name,
        config={"display_name": "medqa-osce-parse-707"},
    )
    meta = {"job_name": job.name, "model": MODEL_ID, "n_requests": len(rows)}
    BATCH_META_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Batch job submitted: {job.name} (state={job.state.name})")
    print(f"Job metadata written to: {BATCH_META_PATH}")


def run_batch_fetch() -> None:
    client = get_client()
    meta = json.loads(BATCH_META_PATH.read_text(encoding="utf-8"))
    job = client.batches.get(name=meta["job_name"])
    print(f"Batch job: {job.name} | state={job.state.name}")

    if job.state.name != "JOB_STATE_SUCCEEDED":
        if job.state.name in ("JOB_STATE_FAILED", "JOB_STATE_CANCELLED"):
            raise RuntimeError(f"Batch job failed: {job.state.name} ({job.error})")
        print("Job still running; re-run --mode batch-fetch later.")
        return

    raw_by_key = {f"medqa_{r['raw_idx']}": r for r in load_candidates()}
    result_bytes = client.files.download(file=job.dest.file_name)
    lines = result_bytes.decode("utf-8").splitlines()

    records = []
    n_err = n_unsolvable = n_leak = 0
    for line in lines:
        if not line.strip():
            continue
        item = json.loads(line)
        key = item.get("key")
        resp = item.get("response")
        if not resp or key not in raw_by_key:
            n_err += 1
            continue
        try:
            parts = resp["candidates"][0]["content"]["parts"]
            text = next(p["text"] for p in reversed(parts) if "text" in p and not p.get("thought"))
            parsed = ParsedCase.model_validate_json(text)
            rec = to_agentclinic_record(raw_by_key[key], parsed)
            if not rec["solvable_without_image"]:
                n_unsolvable += 1
            if rec["diagnosis_leak_flag"]:
                n_leak += 1
            records.append(rec)
        except Exception as exc:
            n_err += 1
            print(f"Parse error on {key}: {exc}")

    with PARSED_OUT.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"Parsed={len(records)} | errors={n_err} | unsolvable={n_unsolvable} | leak_flags={n_leak}")
    print(f"{len(records)} parsed cases written to: {PARSED_OUT}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=["dry-run", "batch-submit", "batch-fetch"],
        required=True,
    )
    parser.add_argument("--limit", type=int, default=5)
    args = parser.parse_args()

    if args.mode == "dry-run":
        run_dry_run(args.limit)
    elif args.mode == "batch-submit":
        run_batch_submit()
    elif args.mode == "batch-fetch":
        run_batch_fetch()


if __name__ == "__main__":
    main()