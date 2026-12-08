"""Classification metrics in plain numpy (no scikit-learn needed)."""
import numpy as np


def confusion(y_true, flagged) -> dict:
    y, f = np.asarray(y_true, bool), np.asarray(flagged, bool)
    return {"tp": int((y & f).sum()), "fp": int((~y & f).sum()),
            "fn": int((y & ~f).sum()), "tn": int((~y & ~f).sum())}


def precision_recall_f1(y_true, flagged) -> dict:
    c = confusion(y_true, flagged)
    precision = c["tp"] / (c["tp"] + c["fp"]) if c["tp"] + c["fp"] else 0.0
    recall = c["tp"] / (c["tp"] + c["fn"]) if c["tp"] + c["fn"] else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    fpr = c["fp"] / (c["fp"] + c["tn"]) if c["fp"] + c["tn"] else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "false_positive_rate": fpr, **c}


def roc_auc(y_true, scores) -> float:
    """Chance that a random fraud scores above a random legit (ties count half)."""
    y, s = np.asarray(y_true, bool), np.asarray(scores, float)
    n_pos, n_neg = y.sum(), (~y).sum()
    if not n_pos or not n_neg:
        return float("nan")
    # Average ranks handle ties (Mann-Whitney U).
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    sorted_s = s[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def average_precision(y_true, scores) -> float:
    """Area under the precision-recall curve (step-wise, as in scikit-learn).

    Tied scores are treated as one threshold, so ties cannot inflate the area.
    """
    y, s = np.asarray(y_true, bool), np.asarray(scores, float)
    if not y.any():
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    y, s = y[order], s[order]
    tp = np.cumsum(y)
    fp = np.cumsum(~y)
    last_of_tie = np.r_[s[1:] != s[:-1], True]   # one point per distinct score
    tp, fp = tp[last_of_tie], fp[last_of_tie]
    precision = tp / (tp + fp)
    recall = tp / y.sum()
    prev_recall = np.r_[0.0, recall[:-1]]
    return float(np.sum((recall - prev_recall) * precision))
