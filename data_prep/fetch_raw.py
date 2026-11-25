import json
from pathlib import Path
import httpx
from datasets import load_dataset

RAW_DIR = Path("data/raw")
RAW_DIR.mkdir(parents=True, exist_ok=True)

AGENTCLINIC_URL = (
    "https://raw.githubusercontent.com/SamuelSchmidgall/AgentClinic/"
    "main/agentclinic_medqa_extended.jsonl"
)


def main() -> None:
    # 1. Download AgentClinic-MedQA Extended (215 held-out cases)
    ac_path = RAW_DIR / "agentclinic_medqa_extended.jsonl"
    if not ac_path.exists():
        print("Downloading AgentClinic-MedQA Extended...")
        resp = httpx.get(AGENTCLINIC_URL, follow_redirects=True, timeout=30.0)
        resp.raise_for_status()
        ac_path.write_bytes(resp.content)

    with ac_path.open("r", encoding="utf-8") as f:
        ac_cases = [json.loads(line) for line in f if line.strip()]
    print(f"\n[AgentClinic-MedQA] {len(ac_cases)} cases loaded.")
    print("Sample case 0:\n", json.dumps(ac_cases[0], indent=2)[:1500])

    # 2. Download MedQA-USMLE-4-options from Hugging Face
    medqa_path = RAW_DIR / "medqa_train.jsonl"
    if not medqa_path.exists():
        print("\nDownloading GBaker/MedQA-USMLE-4-options from Hugging Face...")
        ds = load_dataset("GBaker/MedQA-USMLE-4-options", split="train")
        ds.to_json(str(medqa_path), orient="records", lines=True)

    with medqa_path.open("r", encoding="utf-8") as f:
        medqa_rows = [json.loads(line) for line in f if line.strip()]
    print(f"\n[MedQA-USMLE train] {len(medqa_rows)} rows loaded.")
    print("Sample row 0:\n", json.dumps(medqa_rows[0], indent=2)[:1000])


if __name__ == "__main__":
    main()