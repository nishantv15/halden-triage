# Halden Credit: Complaint Desk Triage (Mini Project 2)

Routes free-text complaints to one of eight desks with two routers: TF-IDF + logistic regression, and a prompted LLM (Gemini). Scored on a held-out split and on my personal eval-40.

**Learner key for make_eval40.py:** shared with the TA separately (it is the registered email address)

## Setup
1. Python 3.10+, then `python -m venv .venv`, activate it, `pip install -r requirements.txt`.
2. Unzip the course data pack into `data/` (halden_sample.csv, eval_pool.csv, make_eval40.py, drift_window.csv). Data is not committed.
3. Create `.env` with `GEMINI_API_KEY=...` and `GROQ_API_KEY=...` (free keys; never commit this file).

## Run order
```
python c1_audit.py                  # C1: audit and 80/20 stratified split (seed 42)
python c2_classical.py              # C2: classical router, logged to MLflow, saves classical_router.joblib
python -I data/make_eval40.py data/eval_pool.csv "YOUR_LEARNER_KEY" eval40.csv   # my eval-40
python c3_llm_router.py             # C3: LLM router on eval-40 (40 calls), logged to MLflow
python c4_compare.py                # C4: comparison table
python c5_gate.py                   # LLM task gate (1 call)
mlflow ui --backend-store-uri sqlite:///mlflow.db     # view runs
```
MLflow data: `mlflow.db` and `mlruns/`. Experiment name: `halden-triage`.

## Files
| File | Purpose |
|---|---|
| c1_audit.py | audit and split |
| c2_classical.py | TF-IDF + logistic regression |
| c3_llm_router.py, prompt_v1.txt, llm_answers.csv | LLM router, prompt, all 40 answers |
| c4_compare.py, comparison_table.md, eval40_predictions.csv | comparison |
| c5_gate.py, gate_evidence.md, prompt_v2.txt | LLM task gate |
| memo.md | one-page case study |

## Rules used
- LLM answer to desk mapping: exact match after lower-casing and stripping punctuation; else the single desk name found inside the answer; else UNPARSEABLE (counted wrong). Unparseable in my run: 0.
- Calls: 40 (C3) + 1 (gate) = 41 of the Tier C cap of 50. Model: `gemini-flash-lite-latest` (an alias that can change; run on 19 Dec 2026). Only text from the course data pack was sent to providers.
- Daily request limits noted on 5 Dec 2026: Gemini 3.5 Flash Lite free tier 15 requests/minute, 500 requests/day; Groq openai/gpt-oss-20b 30/minute, 1,000/day.

## Audit (C1, halden_sample.csv, 20,000 rows)
Credit reporting 60.43%, Debt collection 10.94%, Bank and transfers 9.86%, Cards 9.00%, Mortgage 3.32%, Student loan 3.08%, Vehicle loan 1.88%, Other lending 1.48%. Always-biggest-desk accuracy 0.604. Narrative length median 790, 99th percentile 4,826 characters. 85.0% contain XXXX. 5,174 narratives share their first 60 characters with another. Split: 16,000 train, 4,000 test, stratified, seed 42.
