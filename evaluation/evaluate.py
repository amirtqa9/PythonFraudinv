"""Measure the scorer against labelled synthetic data and tune it.

    python -m evaluation.evaluate            # full run, writes results.json + RESULTS.md
    python -m evaluation.evaluate --quick    # small run for a smoke test

Steps:
  1. Generate seeded datasets. Training seeds and test seeds are different
     "worlds" (other accounts, rings and times), so the test set never leaks
     into tuning.
  2. Stream every transaction through FraudGraphEngine + FraudScorer in time
     order, in-process, exactly as the API would score it. Each transaction
     is scored once, when it arrives, using only the past.
  3. Baseline: the original hand-picked weights and thresholds, flagging at
     HIGH (score >= 0.5).
  4. Tuning, on training seeds only:
       a. grid over the $ amount threshold, the fan-in/out threshold and the
          circle risk threshold (each needs a replay of the stream),
       b. for each, a grid over the five weights (on the simplex, step 0.05)
          and the flag threshold, maximising F1.
     A logistic regression on the same five components is fitted as a
     reference point.
  5. Report everything on the test seeds.
"""
import argparse
import itertools
import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from typing import Dict

import numpy as np

from evaluation.metrics import average_precision, precision_recall_f1, roc_auc
from generator.transaction_generator import FRAUD_PATTERNS, TransactionGenerator, to_payload
from models.fraud_scorer import COMPONENTS, FraudScorer, ScoringConfig
from models.graph_engine import FraudGraphEngine
from models.schemas import Transaction

HERE = os.path.dirname(os.path.abspath(__file__))
TRAIN_SEEDS = (1, 2, 3)
TEST_SEEDS = (101, 102, 103)
GRID = {
    "very_high_amount": (10000, 25000, 50000),
    "fan_threshold": (5, 10, 15, 25),
    "circle_risk_threshold": (0.3, 0.5, 0.7),
}


def score_stream(seed: int, config: ScoringConfig, n_legit: int = 2000, instances: int = 3) -> Dict[str, np.ndarray]:
    """Generate the dataset for ``seed`` and score it transaction by transaction."""
    data = TransactionGenerator(seed=seed).generate_dataset(n_legit, instances)
    scorer = FraudScorer(FraudGraphEngine(), config)
    components, scores = [], []
    for tx in data.transactions:
        result = scorer.score_transaction(Transaction(**to_payload(tx)))
        components.append([result.component_scores[c] for c in COMPONENTS])
        scores.append(result.overall_fraud_score)
    return {
        "y": np.array([t["is_fraud"] for t in data.transactions]),
        "pattern": np.array([t["fraud_pattern"] for t in data.transactions]),
        "amount": np.array([t["amount"] for t in data.transactions]),
        "components": np.array(components),
        "score": np.array(scores),
        "seed": np.full(len(scores), seed),
    }


def _job(args):
    return score_stream(*args)


def run_streams(seeds, config, n_legit, instances, pool):
    jobs = [(s, config, n_legit, instances) for s in seeds]
    runs = list(pool.map(_job, jobs))
    return {k: np.concatenate([r[k] for r in runs]) for k in runs[0]}


def report(run: Dict[str, np.ndarray], scores: np.ndarray, threshold: float) -> dict:
    """All metrics for one set of scores at one flag threshold."""
    y, flagged = run["y"], scores >= threshold
    out = precision_recall_f1(y, flagged)
    out.update({
        "threshold": round(float(threshold), 4),
        "roc_auc": roc_auc(y, scores),
        "pr_auc": average_precision(y, scores),
        "fraud_rate": float(y.mean()),
        "n_transactions": int(len(y)),
        "fraud_dollars_caught": float(run["amount"][y & flagged].sum() / run["amount"][y].sum()),
        "legit_flagged_per_1000": 1000 * out["false_positive_rate"],
        "f1_by_seed": {
            int(seed): precision_recall_f1(y[run["seed"] == seed], flagged[run["seed"] == seed])["f1"]
            for seed in np.unique(run["seed"])
        },
        "recall_by_pattern": {
            p: float(flagged[run["pattern"] == p].mean())
            for p in FRAUD_PATTERNS if (run["pattern"] == p).any()
        },
    })
    return out


def best_f1_threshold(y: np.ndarray, scores: np.ndarray) -> (float, float):
    """Threshold with the highest F1, over every distinct score."""
    order = np.argsort(-scores, kind="mergesort")
    s, ys = scores[order], y[order]
    tp = np.cumsum(ys)
    k = np.arange(1, len(s) + 1)
    last = np.r_[s[1:] != s[:-1], True]
    f1 = np.where(last, 2 * tp / (k + y.sum()), -1)
    i = int(np.argmax(f1))
    return float(s[i]), float(f1[i])


def simplex(step: float, n: int = len(COMPONENTS)) -> np.ndarray:
    """All weight vectors with entries in multiples of ``step`` summing to 1."""
    units = int(round(1 / step))
    rows = [c for c in itertools.product(range(units + 1), repeat=n - 1) if sum(c) <= units]
    return np.array([list(c) + [units - sum(c)] for c in rows]) / units


def search_weights(run: Dict[str, np.ndarray], step: float = 0.05) -> dict:
    """Best (weights, threshold) by F1 for fixed component scores."""
    X, y = run["components"], run["y"]
    W = simplex(step)
    best = {"f1": -1.0}
    for chunk in np.array_split(W, max(len(W) // 400, 1)):
        S = X @ chunk.T                                  # scores for each weight vector
        order = np.argsort(-S, axis=0, kind="mergesort")
        S_sorted = np.take_along_axis(S, order, axis=0)
        tp = np.cumsum(y[order], axis=0)
        k = np.arange(1, len(y) + 1)[:, None]
        last = np.vstack([S_sorted[1:] != S_sorted[:-1], np.ones((1, S.shape[1]), bool)])
        f1 = np.where(last & (S_sorted > 0), 2 * tp / (k + y.sum()), -1)
        i = np.unravel_index(np.argmax(f1), f1.shape)
        if f1[i] > best["f1"]:
            best = {"f1": float(f1[i]), "threshold": float(S_sorted[i]),
                    "weights": dict(zip(COMPONENTS, (float(w) for w in chunk[i[1]])))}
    return best


def logistic_regression(X: np.ndarray, y: np.ndarray, l2: float = 1e-3, iters: int = 50):
    """Newton's method (IRLS) for L2-regularised logistic regression."""
    Xb = np.hstack([np.ones((len(X), 1)), X])
    w = np.zeros(Xb.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-Xb @ w))
        grad = Xb.T @ (p - y) + l2 * w
        H = Xb.T @ (Xb * (p * (1 - p))[:, None]) + l2 * np.eye(len(w))
        w -= np.linalg.solve(H, grad)
    return w


def lr_scores(w, X):
    return 1 / (1 + np.exp(-(np.hstack([np.ones((len(X), 1)), X]) @ w)))


def main(argv=None) -> dict:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="small datasets and grid")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out-dir", default=HERE)
    args = parser.parse_args(argv)

    n_legit, instances = (600, 2) if args.quick else (2000, 3)
    train_seeds, test_seeds = (TRAIN_SEEDS[:1], TEST_SEEDS[:1]) if args.quick else (TRAIN_SEEDS, TEST_SEEDS)
    grid = {k: v[-1:] for k, v in GRID.items()} if args.quick else GRID
    grid = dict(grid, circle_risk_threshold=(0.3,) if args.quick else GRID["circle_risk_threshold"])
    step = 0.1 if args.quick else 0.05

    baseline_cfg = ScoringConfig()
    with ProcessPoolExecutor(args.workers) as pool:
        base_train = run_streams(train_seeds, baseline_cfg, n_legit, instances, pool)
        base_test = run_streams(test_seeds, baseline_cfg, n_legit, instances, pool)

        # Tune on training seeds.
        candidates = []
        for amount, fan, circle in itertools.product(*grid.values()):
            cfg = replace(baseline_cfg, very_high_amount=amount, fan_threshold=fan,
                          circle_risk_threshold=circle)
            train = run_streams(train_seeds, cfg, n_legit, instances, pool)
            found = search_weights(train, step)
            candidates.append({"very_high_amount": amount, "fan_threshold": fan,
                               "circle_risk_threshold": circle, **found})
            print(f"amount={amount} fan={fan} circle={circle}: train F1 {found['f1']:.3f}", flush=True)
        # Highest train F1 (to 3 decimals). Ties go to the candidate that moves
        # the fewest parameters away from the original, so a threshold is only
        # changed when the data shows it helps.
        original = {"very_high_amount": baseline_cfg.very_high_amount,
                    "fan_threshold": baseline_cfg.fan_threshold,
                    "circle_risk_threshold": baseline_cfg.circle_risk_threshold}
        best = min(candidates, key=lambda c: (-round(c["f1"], 3),
                                              sum(c[k] != v for k, v in original.items())))
        tuned_cfg = replace(baseline_cfg, very_high_amount=best["very_high_amount"],
                            fan_threshold=best["fan_threshold"], weights=best["weights"],
                            circle_risk_threshold=best["circle_risk_threshold"],
                            high_threshold=round(best["threshold"], 4))
        tuned_train = run_streams(train_seeds, tuned_cfg, n_legit, instances, pool)
        tuned_test = run_streams(test_seeds, tuned_cfg, n_legit, instances, pool)

    base_thr, _ = best_f1_threshold(base_train["y"], base_train["score"])
    w_lr = logistic_regression(tuned_train["components"], tuned_train["y"].astype(float))
    lr_thr, _ = best_f1_threshold(tuned_train["y"], lr_scores(w_lr, tuned_train["components"]))

    results = {
        "setup": {"train_seeds": list(train_seeds), "test_seeds": list(test_seeds),
                  "legit_transactions_per_seed": n_legit, "instances_per_pattern": instances,
                  "grid": {k: list(v) for k, v in grid.items()}, "weight_step": step},
        "baseline_config": asdict(baseline_cfg),
        "tuned_config": asdict(tuned_cfg),
        "test": {
            "baseline_at_0.5": report(base_test, base_test["score"], 0.5),
            "baseline_threshold_tuned": report(base_test, base_test["score"], base_thr),
            "tuned": report(tuned_test, tuned_test["score"], tuned_cfg.high_threshold),
            "logistic_regression": report(tuned_test, lr_scores(w_lr, tuned_test["components"]), lr_thr),
        },
        "train": {
            "baseline_at_0.5": report(base_train, base_train["score"], 0.5),
            "tuned": report(tuned_train, tuned_train["score"], tuned_cfg.high_threshold),
        },
        "logistic_regression_coefficients": dict(zip(("intercept",) + COMPONENTS,
                                                     (float(w) for w in w_lr))),
        "grid_results": candidates,
    }
    os.makedirs(args.out_dir, exist_ok=True)
    name = "results_quick" if args.quick else "results"
    with open(os.path.join(args.out_dir, f"{name}.json"), "w") as fh:
        json.dump(results, fh, indent=1, default=float)
    if not args.quick:
        with open(os.path.join(args.out_dir, "RESULTS.md"), "w") as fh:
            fh.write(render_markdown(results))
    print(render_markdown(results))
    return results


def render_markdown(r: dict) -> str:
    rows = [("Baseline (original weights, flag at 0.5)", "baseline_at_0.5"),
            ("Baseline, flag threshold tuned only", "baseline_threshold_tuned"),
            ("Tuned weights + thresholds", "tuned"),
            ("Logistic regression on the same components", "logistic_regression")]
    t = r["test"]
    lines = [
        "# Evaluation results",
        "",
        "Generated by `python -m evaluation.evaluate`. All numbers are on the **test seeds** "
        f"{r['setup']['test_seeds']}; tuning used only the training seeds "
        f"{r['setup']['train_seeds']}. Each seed is about "
        f"{t['tuned']['n_transactions'] // len(r['setup']['test_seeds'])} transactions, "
        f"{100 * t['tuned']['fraud_rate']:.1f}% fraud. Transaction level, scored online "
        "(each transaction sees only the past).",
        "",
        "| Model | Threshold | Precision | Recall | F1 | PR-AUC | ROC-AUC | Fraud $ caught | Legit flagged / 1000 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for label, key in rows:
        m = t[key]
        lines.append(f"| {label} | {m['threshold']:.3f} | {m['precision']:.3f} | {m['recall']:.3f} | "
                     f"{m['f1']:.3f} | {m['pr_auc']:.3f} | {m['roc_auc']:.3f} | "
                     f"{100 * m['fraud_dollars_caught']:.1f}% | {m['legit_flagged_per_1000']:.1f} |")
    lines += ["", "## Confusion matrices (test)", "",
              "| Model | TP | FP | FN | TN |", "|---|---|---|---|---|"]
    for label, key in rows:
        m = t[key]
        lines.append(f"| {label} | {m['tp']} | {m['fp']} | {m['fn']} | {m['tn']} |")
    lines += ["", "F1 per test seed: " + "; ".join(
        f"{label.split(' (')[0].split(',')[0]}: " + ", ".join(
            f"{seed} {f1:.3f}" for seed, f1 in t[key]["f1_by_seed"].items())
        for label, key in (rows[0], rows[2]))]
    patterns = list(t["tuned"]["recall_by_pattern"])
    lines += ["", "## Recall by fraud pattern (test)", "",
              "| Model | " + " | ".join(patterns) + " |",
              "|---|" + "---|" * len(patterns)]
    for label, key in rows:
        rec = t[key]["recall_by_pattern"]
        lines.append(f"| {label} | " + " | ".join(f"{rec[p]:.2f}" for p in patterns) + " |")
    b, c = r["baseline_config"], r["tuned_config"]
    lines += ["", "## Parameters", "", "| Parameter | Original | Tuned |", "|---|---|---|"]
    for name in b["weights"]:
        lines.append(f"| weight: {name} | {b['weights'][name]:.2f} | {c['weights'][name]:.2f} |")
    for name in ("very_high_amount", "fan_threshold", "circle_risk_threshold", "high_threshold"):
        lines.append(f"| {name} | {b[name]} | {c[name]} |")
    lines += ["", "Logistic regression coefficients (reference only): " + ", ".join(
        f"{k} {v:+.2f}" for k, v in r["logistic_regression_coefficients"].items()), ""]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
