import argparse
import concurrent.futures
import json
import math
import os
import random
from collections import defaultdict
from pathlib import Path
from typing import Any
from urllib import request

from env.reward import norm_text

JUDGE_PROMPT_TMPL = (
    "Ground-truth diagnosis: {gold}\n"
    "Accepted synonyms: {synonyms}\n"
    "Doctor's submitted diagnosis: {pred}\n"
    "Are these clinically the same primary diagnosis? "
    "Reject opposite or distinct subtypes (e.g., Hodgkin vs Non-Hodgkin, Type 1 vs Type 2). "
    "Reply strictly YES or NO."
)


def call_independent_judge(provider: str, model: str, pred: str, gold: str, synonyms: list[str]) -> bool:
    prompt = JUDGE_PROMPT_TMPL.format(gold=gold, synonyms=", ".join(synonyms) or "None", pred=pred)
    if provider == "gemini":
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
        resp = client.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(
                thinking_config=types.ThinkingConfig(thinking_level="LOW"),
                temperature=0.0,
                max_output_tokens=1024,
            ),
        )
        text = (resp.text or "").strip().upper()
        if not text:
            raise RuntimeError(f"Empty Gemini response for pred={pred!r} (likely hit max_output_tokens during thinking)")
        return text.startswith("YES")

    from urllib.error import HTTPError

    base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    api_key = os.environ["OPENAI_API_KEY"]
    body = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "reasoning_effort": "low",
            "max_completion_tokens": 1024,
        }
    ).encode("utf-8")
    req = request.Request(
        f"{base_url}/chat/completions",
        data=body,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    try:
        with request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except HTTPError as e:
        raise RuntimeError(f"OpenAI HTTP {e.code}: {e.read().decode('utf-8', errors='ignore')}") from e

    text = (data["choices"][0]["message"].get("content") or "").strip().upper()
    if not text:
        raise RuntimeError(f"Empty OpenAI response for pred={pred!r}")
    return text.startswith("YES")


def exact_mcnemar_p(b: int, c: int) -> float:
    """Two-sided exact binomial McNemar's test on discordant pairs (b, c)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p_tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2.0 * p_tail)


def paired_bootstrap_ci(a: list[int], b: list[int], n_boot: int = 10000, seed: int = 42) -> tuple[float, float]:
    rng = random.Random(seed)
    n = len(a)
    diffs = []
    for _ in range(n_boot):
        idxs = [rng.randrange(n) for _ in range(n)]
        diffs.append((sum(a[i] - b[i] for i in idxs)) / n)
    diffs.sort()
    return diffs[int(0.025 * n_boot)], diffs[int(0.975 * n_boot)]


def cohens_kappa(y1: list[int], y2: list[int]) -> float:
    n = len(y1)
    if n == 0:
        return 0.0
    po = sum(a == b for a, b in zip(y1, y2)) / n
    p1 = sum(y1) / n
    p2 = sum(y2) / n
    pe = p1 * p2 + (1 - p1) * (1 - p2)
    return (po - pe) / (1 - pe) if pe < 1.0 else 1.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-dir", default="results/eval")
    parser.add_argument("--judge-provider", choices=["none", "gemini", "openai"], default="none")
    parser.add_argument("--judge-model", default="gemini-4-argon")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    eval_dir = Path(args.eval_dir)
    records_by_model: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))

    for model_dir in sorted(eval_dir.iterdir()):
        if not model_dir.is_dir():
            continue
        for mode in ("greedy", "sampled"):
            p = model_dir / f"{mode}.jsonl"
            if p.exists():
                records_by_model[model_dir.name][mode] = [
                    json.loads(l) for l in p.open("r", encoding="utf-8") if l.strip()
                ]

    # 1. Independent judge pass (deduplicated & cached)
    cache_path = eval_dir / f"judge_cache_{args.judge_provider}_{args.judge_model.replace('/', '_')}.json"
    cache: dict[str, bool] = json.loads(cache_path.read_text()) if cache_path.exists() else {}

    if args.judge_provider != "none":
        to_grade: dict[str, tuple[str, str, list[str]]] = {}
        for m_modes in records_by_model.values():
            for recs in m_modes.values():
                for r in recs:
                    if r["submitted"] and not r["tier1_correct"]:
                        key = f"{r['case_id']}||{norm_text(r['submitted_dx'])}"
                        if key not in cache and key not in to_grade:
                            to_grade[key] = (r["submitted_dx"], r["gold_dx"], r.get("synonyms", []))

        print(f"Independent judge ({args.judge_provider}/{args.judge_model}): {len(to_grade)} unique diagnoses to grade")
        if to_grade:
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
                futs = {
                    pool.submit(call_independent_judge, args.judge_provider, args.judge_model, p, g, s): k
                    for k, (p, g, s) in to_grade.items()
                }
                for fut in concurrent.futures.as_completed(futs):
                    cache[futs[fut]] = fut.result()
            cache_path.write_text(json.dumps(cache, indent=2), encoding="utf-8")

    # 2. Compute metrics per model
    def is_correct(r: dict[str, Any]) -> int:
        if not r["submitted"]:
            return 0
        if r["tier1_correct"]:
            return 1
        if args.judge_provider != "none":
            key = f"{r['case_id']}||{norm_text(r['submitted_dx'])}"
            return int(cache.get(key, False))
        return int(r["tier2_qwen_correct"])

    greedy_by_case: dict[str, dict[str, int]] = {}
    qwen_verdicts, indep_verdicts = [], []
    summary: dict[str, Any] = {}

    for tag, m_modes in records_by_model.items():
        g_recs = m_modes.get("greedy", [])
        s_recs = m_modes.get("sampled", [])
        greedy_by_case[tag] = {r["case_id"]: is_correct(r) for r in g_recs}

        for r in g_recs:
            if r["submitted"] and not r["tier1_correct"] and args.judge_provider != "none":
                qwen_verdicts.append(int(r["tier2_qwen_correct"]))
                indep_verdicts.append(is_correct(r))

        n_g = max(1, len(g_recs))
        pass1 = sum(is_correct(r) for r in g_recs) / n_g
        tier1 = sum(int(r["tier1_correct"]) for r in g_recs) / n_g
        qwen_acc = sum(int(r["tier2_qwen_correct"]) for r in g_recs) / n_g
        sub_rate = sum(int(r["submitted"]) for r in g_recs) / n_g
        avg_turns = sum(r["turns"] for r in g_recs) / n_g
        avg_ask = sum(r["n_ask_patient"] for r in g_recs) / n_g
        avg_test = sum(r["n_order_test"] for r in g_recs) / n_g
        err_rate = sum(int(r["json_errors"] + r["unknown_tools"] > 0) for r in g_recs) / n_g

        # Sampled metrics: avg@k, pass@k, pass^k
        by_case = defaultdict(list)
        for r in s_recs:
            by_case[r["case_id"]].append(is_correct(r))
        n_sc = max(1, len(by_case))
        avg_k = sum(sum(v) / len(v) for v in by_case.values()) / n_sc if by_case else 0.0
        pass_k = sum(1 for v in by_case.values() if any(v)) / n_sc if by_case else 0.0
        pass_pow_k = sum(1 for v in by_case.values() if all(v)) / n_sc if by_case else 0.0

        summary[tag] = {
            "n_cases": len(g_recs),
            "pass@1": round(pass1 * 100, 2),
            "tier1_acc": round(tier1 * 100, 2),
            "qwen_judge_acc": round(qwen_acc * 100, 2),
            "avg@3": round(avg_k * 100, 2),
            "pass@3": round(pass_k * 100, 2),
            "pass^3": round(pass_pow_k * 100, 2),
            "submit_rate": round(sub_rate * 100, 2),
            "avg_turns": round(avg_turns, 2),
            "avg_ask": round(avg_ask, 2),
            "avg_test": round(avg_test, 2),
            "format_err_rate": round(err_rate * 100, 2),
        }

    # 3. Print Markdown summary table
    print("\n| Model | pass@1 | Tier-1 | Qwen-7B | avg@3 | pass@3 | pass^3 | Sub% | Turns | Ask | Test | Err% |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for tag, m in summary.items():
        print(
            f"| {tag} | {m['pass@1']:.2f}% | {m['tier1_acc']:.2f}% | {m['qwen_judge_acc']:.2f}% | "
            f"{m['avg@3']:.2f}% | {m['pass@3']:.2f}% | {m['pass^3']:.2f}% | "
            f"{m['submit_rate']:.1f}% | {m['avg_turns']:.2f} | {m['avg_ask']:.2f} | "
            f"{m['avg_test']:.2f} | {m['format_err_rate']:.1f}% |"
        )

    report: dict[str, Any] = {
        "judge_provider": args.judge_provider,
        "judge_model": args.judge_model if args.judge_provider != "none" else "Qwen/Qwen2.5-7B-Instruct",
        "models": summary,
        "cohens_kappa_vs_qwen": None,
        "paired_significance": {},
    }

    if qwen_verdicts:
        kappa = round(cohens_kappa(qwen_verdicts, indep_verdicts), 4)
        report["cohens_kappa_vs_qwen"] = kappa
        print(f"\nInter-rater agreement (Qwen-7B vs {args.judge_model}): Cohen's kappa = {kappa:.3f}")

    # 4. Paired McNemar's test + 95% bootstrap CI vs baselines
    for baseline in ("sft-v2", "grpo-v2-random-s15"):
        if baseline not in greedy_by_case:
            continue
        report["paired_significance"][baseline] = {}
        print(f"\n### Paired Significance vs `{baseline}` (Greedy pass@1)")
        for tag, cases in greedy_by_case.items():
            if tag == baseline:
                continue
            shared = sorted(set(cases) & set(greedy_by_case[baseline]))
            a = [cases[c] for c in shared]
            b_vec = [greedy_by_case[baseline][c] for c in shared]
            b_cnt = sum(x == 1 and y == 0 for x, y in zip(a, b_vec))
            c_cnt = sum(x == 0 and y == 1 for x, y in zip(a, b_vec))
            p_val = exact_mcnemar_p(b_cnt, c_cnt)
            lo, hi = paired_bootstrap_ci(a, b_vec)
            diff = (sum(a) - sum(b_vec)) / len(shared) * 100
            report["paired_significance"][baseline][tag] = {
                "delta_pct": round(diff, 2),
                "ci95_low_pct": round(lo * 100, 2),
                "ci95_high_pct": round(hi * 100, 2),
                "mcnemar_p": round(p_val, 4),
                "wins": b_cnt,
                "losses": c_cnt,
            }
            print(f"- **{tag}**: Δ = {diff:+.2f}% (95% CI [{lo*100:+.2f}%, {hi*100:+.2f}%]), McNemar p = {p_val:.4f} (wins={b_cnt}, losses={c_cnt})")

    out_name = f"summary_{args.judge_provider}_{args.judge_model.replace('/', '_')}.json"
    (eval_dir / out_name).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved summary to {eval_dir / out_name}")
if __name__ == "__main__":
    main()