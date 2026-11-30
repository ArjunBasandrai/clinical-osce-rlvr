# clinical-osce-rlvr

End-to-end multi-turn Reinforcement Learning with Verifiable Rewards (RLVR) pipeline for eight-turn simulated clinical exams (OSCE) on `Qwen/Qwen2.5-7B-Instruct`. Trains and compares **GRPO**, **GSPO**, **CISPO**, and a **`Bernoulli(0.5)` coin-flip GRPO control** from the same cold-start LoRA SFT checkpoint, evaluated on 215 sealed AgentClinic-MedQA Extended cases.

[Hugging Face Checkpoints](https://huggingface.co/collections/ArjunBasandrai/clinical-rlvr-qwen25-7b-instruct) · [Processed Dataset](https://huggingface.co/datasets/ArjunBasandrai/clinical-triage-rlvr-data) · `GPL-3.0`

## Results (215 Sealed AgentClinic-MedQA Cases)

<img width="2200" height="900" alt="image" src="https://github.com/user-attachments/assets/a3b68421-8dd2-4107-bf7f-d57e8d66623d" />

All checkpoints were evaluated in greedy (`n=1`, `temp=0.0`) and sampled (`n=3`, `temp=0.6`) modes. Table below shows GPT-6 Astra grading (`results/summary_openai_gpt-6-astra.json`); Qwen2.5-7B-Instruct and Gemini 4 Carbon agreed within ~1 pp on every model (Cohen's κ = `0.8405` Qwen vs. Gemini; κ = `0.9181` Astra vs. Gemini).

| Checkpoint | `pass@1` | `avg@3` | `pass@3` | `pass^3` | Submit % | Avg Turns | Avg Asks | Avg Tests | Tool Err % |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base (`Qwen2.5-7B-Instruct`) | 27.9% | 25.4% | 38.1% | 14.4% | 81.9% | 6.59 | 3.31 | 2.55 | 0.47% |
| SFT (LoRA, 98 traces) | 35.8% | 37.2% | 54.9% | 21.9% | 74.9% | 6.92 | 1.93 | 4.25 | 0.00% |
| GRPO (`Bernoulli(0.5)`, step 93) | 35.8% | 35.2% | 51.2% | 19.1% | 74.9% | 6.89 | 1.83 | 4.31 | 0.00% |
| GSPO (step 15) | 37.7% | 37.5% | 53.5% | 23.3% | 89.3% | 6.35 | 1.80 | 3.65 | 0.00% |
| CISPO (step 15) | 36.7% | 38.6% | 53.0% | **24.7%** | **91.2%** | **6.25** | **1.79** | **3.55** | 0.00% |
| GRPO (step 15) | **38.1%** | **39.8%** | **57.2%** | 24.2% | 90.2% | 6.29 | 1.80 | 3.59 | 0.00% |

*`pass@1`, Submit %, Avg Turns, Avg Asks, Avg Tests, and Tool Err % are from greedy mode (`n=1`). `avg@3`, `pass@3`, and `pass^3` are from sampled mode (`n=3`).*

SFT eliminated tool errors and shifted turns from chatting to diagnostic testing (+11.8 pp `avg@3` over Base), but timed out on 25.1% of greedy cases. All three clinical RLVR runs cut non-submissions to 8.8–10.7% and reduced tests ordered by ~16%, while `Bernoulli(0.5)` coin-flip GRPO dropped below SFT (`35.2%` `avg@3`, `74.9%` submits).

## Repository Layout

```text
clinical-osce-rlvr/
├── configs/
│   └── clinical_tools.yaml      # verl tool schemas (ask_patient, order_test, submit_diagnosis)
├── data_prep/
│   ├── fetch_raw.py             # Downloads MedQA-USMLE-4-options & AgentClinic-MedQA Extended
│   ├── filter_and_dedup.py      # TF-IDF zero-leakage deduplication against the 215 sealed test cases
│   ├── parse_medqa.py           # Converts vignettes into structured OSCE records
│   ├── build_splits.py          # Builds train (500) / val (80) RLVR parquet splits
│   ├── build_test_split.py      # Builds sealed test.parquet (215 AgentClinic-MedQA cases)
│   ├── generate_sft.py          # Rejection-samples cold-start SFT trajectories (98 kept)
│   └── lab_catalog.json         # Normalized lab/test catalog and alias mapping
├── env/
│   ├── clinical_tools.py        # Isolated Patient & Measurement session logic
│   ├── reward.py                # Two-tier clinical verifier, shaping, and Bernoulli(0.5) control
│   ├── verl_tools.py            # verl BaseTool wrappers
│   └── tests/test_env.py        # Unit tests for isolation, alias lookup, and reward/grading
├── train/
│   └── sft_train.py             # Cold-start LoRA SFT (transformers + peft)
├── scripts/
│   ├── setup_pod.sh             # Base/SFT GPU pod setup
│   ├── setup_rl_pod.sh          # RLVR pod setup (verl + SGLang)
│   ├── start_server.sh          # Launches SGLang Patient/Measurement/Judge server on GPU 1
│   ├── run_sft.sh               # Runs LoRA SFT and merges weights
│   ├── run_rl.sh                # Launches verl multi-turn RLVR (<grpo|gspo|cispo> [--smoke|full])
│   ├── eval_benchmark.py        # Multi-turn OSCE rollout evaluator
│   ├── run_eval_sweep.sh        # Sweeps checkpoints on GPU 0 against GPU 1 server
│   ├── grade_and_analyze.py     # Deduplicated Gemini/OpenAI judging, bootstrap CIs, McNemar, kappa
│   └── push_rl_checkpoint.sh    # Uploads merged checkpoints and training logs to Hugging Face
└── results/                     # Saved judge caches and summary JSONs across all 3 judges
```

## Setup & Tests

Requires Python `>= 3.11`. Unit tests mock the LLM endpoints and run locally on CPU:

```bash
uv sync
pytest env/tests/test_env.py
```

For GPU training/evaluation pods (`2× NVIDIA A100 80GB` used in this benchmark):

```bash
bash scripts/setup_pod.sh
bash scripts/setup_rl_pod.sh
```

## Reproducing the Pipeline

### 1. Data Preparation
Download the pre-built zero-leakage splits from [ArjunBasandrai/clinical-triage-rlvr-data](https://huggingface.co/datasets/ArjunBasandrai/clinical-triage-rlvr-data), or rebuild them locally:

```bash
python data_prep/fetch_raw.py
python data_prep/filter_and_dedup.py
python data_prep/parse_medqa.py
python data_prep/build_splits.py
python data_prep/build_test_split.py
python data_prep/generate_sft.py
```

### 2. Cold-Start LoRA SFT
Trains LoRA (`r=16`, `alpha=32`) on the 98 rejection-sampled trajectories and merges weights into `checkpoints/qwen2.5-7b-clinical-sft-v2`:

```bash
bash scripts/run_sft.sh
```

### 3. Multi-Turn RLVR Training
Each RLVR run trains for 3 epochs (~93 steps, ~6 hours on `2× A100 80GB`): GPU 1 serves the isolated Patient, Measurement, and Tier-2 Judge endpoints via SGLang; GPU 0 runs `verl` rollouts and policy updates.

```bash
# Terminal 1 (GPU 1): start Patient / Measurement / Judge server
bash scripts/start_server.sh

# Terminal 2 (GPU 0): run GRPO, GSPO, or CISPO
bash scripts/run_rl.sh grpo
bash scripts/run_rl.sh gspo
bash scripts/run_rl.sh cispo

# Random-reward Bernoulli(0.5) control
RANDOM_TRAIN_REWARD=1 bash scripts/run_rl.sh grpo
```

### 4. Sealed Evaluation & Multi-Judge Grading

```bash
bash scripts/run_eval_sweep.sh
python scripts/grade_and_analyze.py
```

All saved evaluation summaries and deduplicated judge caches are checked into `results/`.

## Reward Function (`env/reward.py`)

* **Correct diagnosis:** `1.0 + 0.25 * (8 - turns) / 7` (exact/token-set Tier-1 match against gold + synonyms, falling back to `Qwen2.5-7B-Instruct` at `temp=0.0`).
* **Incorrect diagnosis:** `0.0`.
* **No diagnosis submitted (timeout at 8 turns):** `-0.5`.
* **Malformed JSON / unknown tool penalty:** `-0.05` per error, capped at `-0.25` (total floor `-0.75`).
* **Coin-flip control (`RANDOM_TRAIN_REWARD=1`):** Deterministic SHA-256 `Bernoulli(0.5)` (`1.0` or `0.0`) per `(seed, case_id, solution_str)` on `train`, replacing all verifier and shaping terms while keeping the real judge on `val`.

## License

Licensed under the [GNU General Public License v3.0](LICENSE).
