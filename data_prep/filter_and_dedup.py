import csv
import json
import random
import re
from collections import Counter
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer

RAW_DIR = Path("data/raw")
INTERIM_DIR = Path("data/interim")
INTERIM_DIR.mkdir(parents=True, exist_ok=True)

# Anchored strictly to diagnosis-seeking stems (blocks "prevented" and "associated with ... diagnosis")
DIAGNOSIS_PAT = re.compile(
    r"(?:what|which\s+of\s+the\s+following)\s+(?:is|represents)\s+the\s+most\s+likely\s+(?:underlying\s+)?(?:diagnosis|condition|disorder|disease)\b"
    r"|which\s+of\s+the\s+following\s+(?:diagnoses|conditions|disorders|diseases)\s+(?:is\s+most\s+likely|best\s+explains)\b"
    r"|\bdiagnosis\s+is\s+most\s+likely\b"
    r"|\bmost\s+likely\s+(?:diagnosis|condition)\s+(?:in\s+this\s+patient\s+)?is\b"
    r"|\bmost\s+likely\s+has\s+which\s+of\s+the\s+following\s+(?:conditions?|disorders?|diseases?|diagnoses?)\b",
    re.IGNORECASE,
)

# Real patient presentation (includes pediatric/neonatal phrasing)
AGE_PAT = re.compile(
    r"\b(\d{1,3}[\s-]*(year|month|week|day)[\s-]*old|newborn|neonate|infant)\b",
    re.IGNORECASE,
)

# Catches USMLE passive phrasing ("is shown.", "is shown in the exhibit") without hitting "is shown to"
IMAGE_PAT = re.compile(
    r"\b(?:is|are)\s+shown(?=\s*(?:[.,;:]|\b(?:in|below|above|here)\b))"
    r"|\b(?:pictured|accompanying\s+(?:image|figure|photograph|x-ray|ecg|ekg|ct|mri|slide)|"
    r"shown\s+(?:in\s+the\s+(?:image|figure|picture|photograph|exhibit|x-ray|radiograph|ct|mri|ecg|ekg|slide|micrograph)|below|above)|"
    r"image\s+(?:below|above|shown)|as\s+shown)\b",
    re.IGNORECASE,
)

DIAG_WORD_PAT = re.compile(r"\b(diagnosis|diagnoses)\b", re.IGNORECASE)


def clean_one_line(text: str, limit: int = 120) -> str:
    return " ".join(str(text).split())[:limit]


def extract_ac_clinical_text(case: dict) -> str:
    """Extract only leaf clinical text values (no JSON keys, no diagnosis, no boilerplate objective)."""
    osce = case.get("OSCE_Examination", {})
    parts = []

    def walk(obj):
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k in ("Correct_Diagnosis", "Objective_for_Doctor"):
                    continue
                walk(v)
        elif isinstance(obj, list):
            for v in obj:
                walk(v)
        elif obj is not None:
            parts.append(str(obj))

    walk(osce)
    return " ".join(parts)


def diag_overlap(a: str, b: str) -> bool:
    a, b = a.strip().lower(), b.strip().lower()
    if len(a) < 4 or len(b) < 4:
        return False
    return a == b or a in b or b in a


def main() -> None:
    rng = random.Random(42)

    with (RAW_DIR / "agentclinic_medqa_extended.jsonl").open("r", encoding="utf-8") as f:
        ac_cases = [json.loads(line) for line in f if line.strip()]

    with (RAW_DIR / "medqa_train.jsonl").open("r", encoding="utf-8") as f:
        medqa_rows = [json.loads(line) for line in f if line.strip()]

    counts = Counter()
    diag_rows = []
    rej_has_diag_word = []

    for idx, row in enumerate(medqa_rows):
        q = row.get("question", "").strip()
        ans = row.get("answer", "").strip()
        meta = row.get("meta_info", "")

        if len(q) < 200 or not AGE_PAT.search(q):
            counts["drop_short_or_no_age"] += 1
            continue
        if IMAGE_PAT.search(q):
            counts["drop_missing_image"] += 1
            continue
        if not DIAGNOSIS_PAT.search(q[-250:]):
            counts["drop_not_diagnosis_stem"] += 1
            if DIAG_WORD_PAT.search(q[-250:]):
                rej_has_diag_word.append((idx, meta, ans, q))
            continue
        if len(ans) == 0 or len(ans) > 75 or len(ans.split()) > 8:
            counts["drop_long_answer"] += 1
            continue

        counts["pass_filters"] += 1
        counts[f"pass_meta_{meta}"] += 1
        diag_rows.append({"raw_idx": idx, **row})

    # Vignette-only TF-IDF dedup against AgentClinic-MedQA
    ac_texts = [extract_ac_clinical_text(c) for c in ac_cases]
    ac_diags = [
        c.get("OSCE_Examination", {}).get("Correct_Diagnosis", "").strip()
        for c in ac_cases
    ]
    mq_texts = [r["question"] for r in diag_rows]

    vec = TfidfVectorizer(
        ngram_range=(1, 2),
        stop_words="english",
        sublinear_tf=True,
        max_df=0.5,
        min_df=1,
    )
    all_mat = vec.fit_transform(ac_texts + mq_texts)
    ac_mat = all_mat[: len(ac_texts)]
    mq_mat = all_mat[len(ac_texts) :]

    sim_matrix = (mq_mat @ ac_mat.T).toarray()
    max_sims = sim_matrix.max(axis=1)
    best_ac_idx = sim_matrix.argmax(axis=1)

    VIGNETTE_THRESH = 0.25
    SAME_DIAG_THRESH = 0.15

    scored = []
    for i, row in enumerate(diag_rows):
        sim = float(max_sims[i])
        ac_i = int(best_ac_idx[i])
        same_d = diag_overlap(row["answer"], ac_diags[ac_i])
        drop_ac = (sim >= VIGNETTE_THRESH) or (same_d and sim >= SAME_DIAG_THRESH)
        scored.append((sim, same_d, drop_ac, ac_i, row))

    # Internal near-duplicate removal among surviving MedQA rows
    kept_indices = [i for i, item in enumerate(scored) if not item[2]]
    kept_mat = mq_mat[kept_indices]
    int_sim = (kept_mat @ kept_mat.T).toarray()

    internal_dups = set()
    for a in range(len(kept_indices)):
        if a in internal_dups:
            continue
        for b in range(a + 1, len(kept_indices)):
            if int_sim[a, b] >= 0.75:
                internal_dups.add(b)

    final_kept = [
        scored[kept_indices[a]][4]
        for a in range(len(kept_indices))
        if a not in internal_dups
    ]

    print("=== FILTER & DEDUP SUMMARY ===")
    print(f"  raw_medqa_rows:          {len(medqa_rows)}")
    for k in [
        "drop_short_or_no_age",
        "drop_missing_image",
        "drop_not_diagnosis_stem",
        "drop_long_answer",
        "pass_filters",
        "pass_meta_step1",
        "pass_meta_step2&3",
    ]:
        print(f"  {k:24s} {counts[k]}")
    print(f"  drop_agentclinic_ovlp:   {sum(1 for x in scored if x[2])}")
    print(f"  drop_internal_medqa_dup: {len(internal_dups)}")
    print(f"  final_clean_candidates:  {len(final_kept)}")
    print(f"  rej_with_diag_word:      {len(rej_has_diag_word)}")

    # Compact verification CSV (~55 rows)
    diag_csv_path = INTERIM_DIR / "diagnostics.csv"
    fieldnames = [
        "bucket",
        "raw_idx",
        "meta",
        "sim",
        "same_diag",
        "medqa_ans",
        "ac_diag",
        "q_head",
        "q_tail",
    ]
    csv_rows = []

    def make_row(bucket, sim, same_d, ac_i, row):
        q = row["question"]
        return {
            "bucket": bucket,
            "raw_idx": row["raw_idx"],
            "meta": row.get("meta_info", ""),
            "sim": f"{sim:.3f}",
            "same_diag": int(same_d),
            "medqa_ans": clean_one_line(row["answer"], 45),
            "ac_diag": clean_one_line(ac_diags[ac_i], 45),
            "q_head": clean_one_line(q[:100], 100),
            "q_tail": clean_one_line(q[-120:], 120),
        }

    kept_scored = [x for x in scored if not x[2]]
    # 1. Top 20 highest-similarity SURVIVING rows (verify zero leakage at the boundary)
    for sim, same_d, _, ac_i, row in sorted(kept_scored, key=lambda x: x[0], reverse=True)[:20]:
        csv_rows.append(make_row("border_kept", sim, same_d, ac_i, row))

    # 2. 20 random surviving rows (verify 100% clean diagnoses and zero missing images)
    for sim, same_d, _, ac_i, row in rng.sample(kept_scored, min(20, len(kept_scored))):
        csv_rows.append(make_row("random_kept", sim, same_d, ac_i, row))

    # 3. 15 rejected rows that still mentioned "diagnosis" (check if valid stems were missed)
    for idx, meta, ans, q in rng.sample(rej_has_diag_word, min(15, len(rej_has_diag_word))):
        csv_rows.append(
            {
                "bucket": "rej_has_diag_word",
                "raw_idx": idx,
                "meta": meta,
                "sim": "",
                "same_diag": "",
                "medqa_ans": clean_one_line(ans, 45),
                "ac_diag": "",
                "q_head": clean_one_line(q[:100], 100),
                "q_tail": clean_one_line(q[-120:], 120),
            }
        )

    with diag_csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_rows)

    rng.shuffle(final_kept)
    out_path = INTERIM_DIR / "medqa_candidates.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for r in final_kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"\n{len(csv_rows)} diagnostic rows written to: {diag_csv_path}")
    print(f"{len(final_kept)} clean candidates written to: {out_path}")


if __name__ == "__main__":
    main()