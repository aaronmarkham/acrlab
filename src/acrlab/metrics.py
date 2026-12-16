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


def recall_at_fpr(pos: np.ndarray, neg: np.ndarray, fpr: float = 0.01) -> float:
    """Recall at the loosest threshold whose false-positive rate is <= fpr.

    This is the number an enforcement system lives on: at scale the
    acceptable false-positive rate is fixed first, and recall follows.
    """
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    allowed = int(np.floor(fpr * len(neg)))
    threshold = np.sort(neg)[::-1][allowed] if allowed < len(neg) else -np.inf
    return float((pos > threshold).mean())
