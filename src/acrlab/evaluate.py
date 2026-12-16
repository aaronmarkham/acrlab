"""Robustness harness: how does a detector hold up as audio is degraded?

`evaluate_detector` scores anything that maps Audio to a number.
`evaluate_fingerprinter` adds the identification view (top-1) on top.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .audio import crop
from .degrade import Degradation, default_suite
from .fingerprint import FingerprintIndex
from .metrics import eer, recall_at_fpr
from .types import Audio, Stage

Scorer = Callable[[Audio], float]


@dataclass
class Row:
    degradation: str
    eer: float
    recall_at_fpr: float
    n_pos: int
    n_neg: int
    top1: float | None = None  # identification accuracy, where it applies


def stage_scorer(stage: Stage, label: str | None = None) -> Scorer:
    """Turn a pipeline stage into a scorer: its highest finding score,
    optionally restricted to one label (e.g. a single enrolled artist)."""

    def score(audio: Audio) -> float:
        findings = [f for f in stage.run(audio) if label is None or f.label == label]
        return max((f.score for f in findings), default=0.0)

    return score


def evaluate_detector(
    scorer: Scorer,
    positives: list[Audio],
    negatives: list[Audio],
    suite: dict[str, Degradation] | None = None,
    fpr: float = 0.01,
) -> list[Row]:
    """Score positives and negatives under each degradation.

    Both sides are degraded: a detector that starts flagging clean-labelled
    audio once it has been re-encoded is as broken as one that misses."""
    rows = []
    for name, degrade in (suite or default_suite()).items():
        pos = np.array([scorer(degrade(a)) for a in positives])
        neg = np.array([scorer(degrade(a)) for a in negatives])
        rows.append(Row(name, eer(pos, neg), recall_at_fpr(pos, neg, fpr), len(pos), len(neg)))
    return rows


def _random_crop(audio: Audio, seconds: float, rng: np.random.Generator) -> Audio:
    start = rng.uniform(0, max(audio.duration - seconds, 0))
    return crop(audio, start, seconds)


def evaluate_fingerprinter(
    index: FingerprintIndex,
    references: dict[str, Audio],
    distractors: list[Audio],
    suite: dict[str, Degradation] | None = None,
    query_s: float = 5.0,
    queries_per_track: int = 2,
    fpr: float = 0.01,
    seed: int = 0,
) -> list[Row]:
    """Positives are degraded crops of indexed tracks; negatives are degraded
    crops of tracks that are not in the index. The score is the best match's
    aligned-hash count, so a wrong-track match still counts against top1."""
    rows = []
    for name, degrade in (suite or default_suite()).items():
        rng = np.random.default_rng(seed)
        pos, hits = [], []
        for track_id, audio in references.items():
            for _ in range(queries_per_track):
                matches = index.query(degrade(_random_crop(audio, query_s, rng)), top_k=1)
                pos.append(matches[0].score if matches else 0)
                hits.append(bool(matches) and matches[0].track_id == track_id)
        neg = []
        for audio in distractors:
            for _ in range(queries_per_track):
                matches = index.query(degrade(_random_crop(audio, query_s, rng)), top_k=1)
                neg.append(matches[0].score if matches else 0)
        pos_a, neg_a = np.array(pos), np.array(neg)
        rows.append(
            Row(name, eer(pos_a, neg_a), recall_at_fpr(pos_a, neg_a, fpr),
                len(pos), len(neg), top1=float(np.mean(hits)))
        )
    return rows


def format_table(rows: list[Row], fpr: float = 0.01) -> str:
    with_top1 = any(r.top1 is not None for r in rows)
    cols = ["degradation", *(["top-1"] if with_top1 else []), "EER", f"recall @ {fpr:.0%} FPR"]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        cells = [r.degradation]
        if with_top1:
            cells.append("-" if r.top1 is None else f"{r.top1:.2f}")
        cells += [f"{r.eer:.2f}", f"{r.recall_at_fpr:.2f}"]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
