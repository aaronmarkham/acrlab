"""Detection metrics. Convention: higher score means more likely positive."""
from __future__ import annotations

import numpy as np


def _finite(name: str, scores: np.ndarray) -> np.ndarray:
    scores = np.asarray(scores, float)
    if np.isnan(scores).any():
        raise ValueError(
            f"{name} scores contain NaN (items the detector could not score); "
            "drop and count them before computing metrics"
        )
    return scores


def eer(pos: np.ndarray, neg: np.ndarray) -> float:
    """Equal error rate: the point where false-accept and false-reject meet."""
    pos, neg = _finite("positive", pos), _finite("negative", neg)
    thresholds = np.unique(np.concatenate([pos, neg, [np.inf]]))
    fpr = np.array([(neg >= t).mean() for t in thresholds])
    fnr = np.array([(pos < t).mean() for t in thresholds])
    i = int(np.argmin(np.abs(fpr - fnr)))
    return float((fpr[i] + fnr[i]) / 2)


def threshold_at_fpr(neg: np.ndarray, fpr: float = 0.01) -> float:
    """The loosest threshold that flags at most `fpr` of the negatives, where
    flagging means `score > threshold`."""
    neg = _finite("negative", neg)
    allowed = int(np.floor(fpr * len(neg)))
    return float(np.sort(neg)[::-1][allowed]) if allowed < len(neg) else float("-inf")


def recall_at_fpr(pos: np.ndarray, neg: np.ndarray, fpr: float = 0.01) -> float:
    """Recall at the loosest threshold whose false-positive rate is <= fpr.

    This is the number an enforcement system lives on: at scale the
    acceptable false-positive rate is fixed first, and recall follows.
    """
    return float((_finite("positive", pos) > threshold_at_fpr(neg, fpr)).mean())
