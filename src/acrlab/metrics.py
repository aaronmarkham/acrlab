"""Detection metrics. Convention: higher score means more likely positive."""
from __future__ import annotations

import numpy as np


def eer(pos: np.ndarray, neg: np.ndarray) -> float:
    """Equal error rate: the point where false-accept and false-reject meet."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    thresholds = np.unique(np.concatenate([pos, neg, [np.inf]]))
    fpr = np.array([(neg >= t).mean() for t in thresholds])
    fnr = np.array([(pos < t).mean() for t in thresholds])
    i = int(np.argmin(np.abs(fpr - fnr)))
    return float((fpr[i] + fnr[i]) / 2)


def threshold_at_fpr(neg: np.ndarray, fpr: float = 0.01) -> float:
    """The loosest threshold that flags at most `fpr` of the negatives, where
    flagging means `score > threshold`."""
    neg = np.asarray(neg, float)
    allowed = int(np.floor(fpr * len(neg)))
    return float(np.sort(neg)[::-1][allowed]) if allowed < len(neg) else float("-inf")


def recall_at_fpr(pos: np.ndarray, neg: np.ndarray, fpr: float = 0.01) -> float:
    """Recall at the loosest threshold whose false-positive rate is <= fpr.

    This is the number an enforcement system lives on: at scale the
    acceptable false-positive rate is fixed first, and recall follows.
    """
    return float((np.asarray(pos, float) > threshold_at_fpr(neg, fpr)).mean())
