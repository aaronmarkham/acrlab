"""Detection metrics. Convention: higher score means more likely positive."""
from __future__ import annotations

import numpy as np


def _finite(name: str, scores: np.ndarray) -> np.ndarray:
    scores = np.asarray(scores, float)
    if scores.size == 0:
        raise ValueError(f"{name} scores are empty; provide at least one scorable item")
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


# --- retrieval -------------------------------------------------------------

def _ranked_relevance(sims: np.ndarray, groups: np.ndarray, seed: int):
    """For each query that has at least one other item in its group, yield
    the relevance of every other item in ranked order.

    Ties are broken at random (seeded). Breaking them by position would
    reward or punish a matcher for how the dataset happens to be ordered,
    and matchers that return 'no evidence' for most items tie a lot."""
    sims, groups = np.asarray(sims, float), np.asarray(groups)
    if sims.ndim != 2 or sims.shape[0] != sims.shape[1] or len(groups) != len(sims):
        raise ValueError("need a square [n, n] similarity matrix and n group labels")
    if np.isnan(sims).any():
        raise ValueError("similarities contain NaN")
    rng = np.random.default_rng(seed)
    for i in range(len(sims)):
        others = np.delete(np.arange(len(sims)), i)
        order = others[np.lexsort((rng.random(len(others)), -sims[i, others]))]
        relevant = groups[order] == groups[i]
        if relevant.any():
            yield relevant


def mean_average_precision(sims: np.ndarray, groups: np.ndarray, seed: int = 0) -> float:
    """Each item queries all the others; items sharing its group label are
    the right answers. Queries with no other item in their group are skipped."""
    precisions = [
        float((np.cumsum(rel) / np.arange(1, len(rel) + 1))[rel].mean())
        for rel in _ranked_relevance(sims, groups, seed)
    ]
    if not precisions:
        raise ValueError("no query has another item in its group")
    return float(np.mean(precisions))


def mean_rank_of_first_match(sims: np.ndarray, groups: np.ndarray, seed: int = 0) -> float:
    """Mean rank (1 is best) of the first right answer, same protocol as
    `mean_average_precision`."""
    ranks = [int(np.argmax(rel)) + 1 for rel in _ranked_relevance(sims, groups, seed)]
    if not ranks:
        raise ValueError("no query has another item in its group")
    return float(np.mean(ranks))
