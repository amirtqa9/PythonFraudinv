import numpy as np
import pytest

from evaluation.evaluate import best_f1_threshold, report, score_stream, simplex
from evaluation.metrics import average_precision, precision_recall_f1, roc_auc
from models.fraud_scorer import TUNED_CONFIG, ScoringConfig


def test_metrics_on_hand_checked_cases():
    y = np.array([1, 1, 0, 0, 0], bool)
    m = precision_recall_f1(y, np.array([1, 0, 1, 0, 0], bool))
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (1, 1, 1, 2)
    assert m["precision"] == m["recall"] == m["f1"] == 0.5
    assert roc_auc(y, [0.9, 0.8, 0.1, 0.2, 0.3]) == 1.0
    assert roc_auc(y, [0.5] * 5) == 0.5
    assert average_precision(y, [0.9, 0.8, 0.1, 0.2, 0.3]) == 1.0
    # Ranked fraud, legit, fraud: AP = (1/1 + 2/3) / 2
    assert average_precision([1, 0, 1], [0.9, 0.5, 0.1]) == pytest.approx((1 + 2 / 3) / 2)


def test_best_threshold_and_simplex():
    thr, f1 = best_f1_threshold(np.array([1, 1, 0, 0], bool), np.array([0.9, 0.7, 0.4, 0.1]))
    assert (thr, f1) == (0.7, 1.0)
    w = simplex(0.25)
    assert np.allclose(w.sum(axis=1), 1) and len(w) == 70  # C(8, 4)


@pytest.fixture(scope="module")
def runs():
    # A held-out seed (not used for tuning), small enough to run in seconds.
    return {name: score_stream(101, cfg, n_legit=600, instances=2)
            for name, cfg in (("baseline", ScoringConfig()), ("tuned", TUNED_CONFIG))}


# Measured on this seed when TUNED_CONFIG was chosen: F1 0.731, PR-AUC 0.625,
# recall 0.635. The floors leave a margin; falling below them means a change
# made scoring worse and needs a fresh evaluation run.
F1_FLOOR = 0.65
PR_AUC_FLOOR = 0.55
RECALL_FLOOR = 0.55


def test_tuned_scorer_metrics_stay_above_floor(runs):
    run = runs["tuned"]
    m = report(run, run["score"], TUNED_CONFIG.high_threshold)
    assert m["f1"] >= F1_FLOOR
    assert m["pr_auc"] >= PR_AUC_FLOOR
    assert m["recall"] >= RECALL_FLOOR
    assert m["recall_by_pattern"]["structuring"] == 1.0


def test_tuned_scorer_beats_hand_picked_weights(runs):
    base, tuned = runs["baseline"], runs["tuned"]
    base_f1 = report(base, base["score"], 0.5)["f1"]
    tuned_f1 = report(tuned, tuned["score"], TUNED_CONFIG.high_threshold)["f1"]
    assert tuned_f1 > base_f1 + 0.3


def test_evaluation_is_reproducible(runs):
    again = score_stream(101, TUNED_CONFIG, n_legit=600, instances=2)
    assert np.array_equal(again["score"], runs["tuned"]["score"])
