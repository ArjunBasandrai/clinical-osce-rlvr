import argparse
import json
from pathlib import Path

import pandas as pd
from huggingface_hub import HfApi

from data_prep.build_splits import build_alias_map, normalize_dict, to_verl_row

RAW_AC_PATH = Path("data/raw/agentclinic_medqa_extended.jsonl")
TEST_PARQUET_PATH = Path("data/processed/test.parquet")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hf-repo", type=str, default="")
    args = parser.parse_args()

    if not RAW_AC_PATH.exists():
        raise FileNotFoundError(
            f"{RAW_AC_PATH} not found. Run `python data_prep/fetch_raw.py` first."
        )

    alias_map = build_alias_map()
    raw_cases = [json.loads(l) for l in RAW_AC_PATH.open("r", encoding="utf-8") if l.strip()]

    rows = []
    for idx, raw in enumerate(raw_cases):
        osce = raw["OSCE_Examination"]
        osce["Physical_Examination_Findings"] = normalize_dict(
            osce.get("Physical_Examination_Findings", {}),
            alias_map,
            skip_keys={"Vital_Signs"},
        )
        osce["Test_Results"] = normalize_dict(osce.get("Test_Results", {}), alias_map)
        rec = {
            "case_id": f"agentclinic_{idx:03d}",
            "Diagnosis_Synonyms": raw.get("Diagnosis_Synonyms", []),
            "OSCE_Examination": osce,
        }
        rows.append(to_verl_row(rec, "test"))

    TEST_PARQUET_PATH.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(TEST_PARQUET_PATH, index=False)
    print(f"Wrote {len(rows)} sealed test cases to {TEST_PARQUET_PATH}")

    if args.hf_repo:
        api = HfApi()
        api.upload_file(
            path_or_fileobj=str(TEST_PARQUET_PATH),
            path_in_repo="test.parquet",
            repo_id=args.hf_repo,
            repo_type="dataset",
            commit_message=f"Upload {len(rows)} sealed AgentClinic-MedQA test cases",
        )
        print(f"Uploaded test.parquet to {args.hf_repo}")


if __name__ == "__main__":
    main()