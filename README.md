# PythonFraudinv

A FastAPI service that scores transactions using account relationships and graph-based fraud signals: fraud rings (cycles), round trips, fan-in/fan-out, velocity and amount patterns. It ships with a labelled synthetic data generator and an offline evaluation that measures the scorer against those labels.

## Setup

```bash
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements-dev.txt
uvicorn api.main:app --reload
```

Open `http://127.0.0.1:8000/docs` for the interactive API. `POST /api/v1/transactions` adds and scores one transaction, and `POST /api/v1/transactions/batch` scores a list in order. `GET /api/v1/graph/stats`, `/api/v1/circles` and `/api/v1/accounts/{id}/risk` show graph metrics, circles and account risk.

Each response has an overall score, a risk level (`LOW`, `MEDIUM`, `HIGH` = hold for review, `CRITICAL`), the indicators that fired and the five component scores behind the total.

## Generate data

```bash
python -m generator --seed 7 --dry-run --out data.jsonl          # write labelled JSONL, send nothing
python -m generator --seed 7 --api-url http://localhost:8000      # POST to /api/v1/transactions
python -m generator --seed 7 --batch-size 100                     # use the batch endpoint
```

The same seed always produces the same dataset. Each transaction carries `is_fraud` and `fraud_pattern`, and `data.accounts.json` labels every account. Labels are stripped before anything is sent to the API. The generator produces six patterns:

| Pattern | Accounts | What it looks like |
|---|---|---|
| legitimate | `LEGIT_*`, `MERCH_*`, `EMPLOYER_*` | Usual payees and shops, payroll fan-out, friends paying back, the odd large purchase |
| circular | `RING1_*` | Money passed round a 5-account ring, shared IPs and device |
| layering | `RING2_*`, `MULE_*` | Source fans out to mules, mules fan in to a collector |
| structuring | `RING3_*` | Several accounts send $9,000–9,950 to one beneficiary |
| round_trip | `RTRIP_*` | A large sum goes out and 95–99.5% comes back within a day |
| rapid_fire | victim `LEGIT_*`, `DROP_*` | Account takeover: 8–14 transfers in a few minutes from a new device |

## Evaluation

```bash
python -m evaluation.evaluate          # about 7 minutes on 4 cores
```

The script generates seeded datasets and streams them through the same engine and scorer the API uses. It runs in-process and in time order, so each transaction is scored once, on arrival, using only the past. It tunes on training seeds 1–3 and reports on unseen test seeds 101–103. Full results are in [`evaluation/RESULTS.md`](evaluation/RESULTS.md) and `evaluation/results.json`.

Test seeds have 6,845 transactions, 6.1% of them fraud:

| Model | Precision | Recall | F1 | PR-AUC | ROC-AUC | Fraud $ caught | Legit flagged / 1000 |
|---|---|---|---|---|---|---|---|
| Original hand-picked weights, flag at 0.5 | 0.92 | 0.03 | 0.05 | 0.11 | 0.53 | 9.8% | 0.2 |
| Tuned weights and thresholds | 0.72 | 0.69 | 0.70 | 0.49 | 0.79 | 82.2% | 17.9 |

Recall by pattern with the tuned scorer: structuring 1.00, round trip 1.00, circular 0.63, rapid fire 0.54, layering 0.43.

What tuning changed and why:

- **Weights.** The original 0.30/0.25/0.25/0.10/0.10 became 0.15 circle, 0.00 account risk, 0.60 transaction anomaly, 0.25 velocity and 0.00 network structure. The grid search covered every weight vector on the simplex in steps of 0.05, plus the flag threshold, and maximised training F1.
  - Account risk and network structure got zero weight because they fire about as often on normal traffic (payroll, shops, friends paying back) as on fraud.
  - A logistic regression on the same components agrees on network structure, giving it a negative coefficient.
- **Flag threshold.** HIGH now starts at 0.146 instead of 0.5. With the original weights, almost nothing reached 0.5. MEDIUM and CRITICAL are derived from it (half, and halfway to 1.0).
- **$50k "very high amount" threshold.** It moved to $10k, but the gain was about 0.001 F1, so the data barely separates the two.
- **15-connection fan threshold.** It is unchanged. With network weight at zero it has no effect, so the tie rule kept the original.
- **Fan-in/fan-out counting.** These now count distinct counterparties, not transactions. Before, paying the same shop 16 times counted as a fan-out.

The API uses the tuned values (`TUNED_CONFIG` in `models/fraud_scorer.py`). `ScoringConfig()` gives the originals.

**Caveats.**
- The data is synthetic. The generator encodes my own assumptions about fraud, so part of what the tuning learns is the generator itself. Fraud amounts are larger than normal ones by construction, which is why the amount signal dominates.
- These numbers show that the pipeline measures something and that the hand-picked weights were poorly calibrated. They are not an estimate of real-world performance, which would need labelled production data (chargebacks, confirmed fraud cases).
- The first hops of a ring cannot be caught by cycle detection, because the cycle does not exist until the last hop. This caps circular recall when scoring online.
- The tuned threshold flags about 18 in every 1,000 legitimate transactions. Whether that review load is acceptable is a business decision.

## Determinism

Circle detection runs on every transaction, driven by the data, not by a timer. A new sender→receiver pair is the only thing that can create a new cycle, round trip or component, so the engine searches for new cycles only through that edge. It then re-scores just the circles that contain the two accounts involved. As a result:

- The same input always produces the same scores.
- A ring that closes in the middle of a batch is caught by the transaction that closes it.

Tests cover both, including runs under different `PYTHONHASHSEED` values.

## State and persistence

The graph lives in memory. Set `FRAUD_DB_PATH=/path/fraud.db` to keep every scored transaction in SQLite and replay it on startup. Scoring is deterministic, so the replay rebuilds the same graph. Without it, a restart starts from an empty graph. Duplicate `transaction_id`s are rejected with 409. The service runs as a single process, and it was not built to run multiple workers that share state.

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `CORS_ALLOW_ORIGINS` | unset (no CORS headers) | Comma-separated allowed origins. `*` allows any origin, with credentials turned off. |
| `FRAUD_DB_PATH` | unset (memory only) | SQLite file for persistence |

## Tests

```bash
python -m pytest
```

The tests cover:
- the API: routes, schema validation, CORS, duplicates and persistence
- cycle detection on known graphs, cross-checked against `networkx.simple_cycles`
- expected flags from the scorer and how they move as inputs change
- generator patterns and labels
- determinism
- a regression floor on evaluation metrics for a held-out seed
