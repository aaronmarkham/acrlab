"""Robustness harness: how does a matcher hold up as audio is degraded?"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .audio import crop
from .degrade import DEFAULT_SUITE, Degradation
from .fingerprint import FingerprintIndex
from .metrics import eer, recall_at_fpr
from .types import Audio


@dataclass
class Row:
    degradation: str
    top1: float           # share of positives whose best match is the right track
    eer: float
    recall_at_fpr: float
    n_pos: int
    n_neg: int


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
    suite = suite or DEFAULT_SUITE
    rows = []
    for name, degrade in suite.items():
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
            Row(name, float(np.mean(hits)), eer(pos_a, neg_a),
                recall_at_fpr(pos_a, neg_a, fpr), len(pos), len(neg))
        )
    return rows


def format_table(rows: list[Row], fpr: float = 0.01) -> str:
    head = f"| degradation | top-1 | EER | recall @ {fpr:.0%} FPR |\n|---|---|---|---|"
    body = "\n".join(
        f"| {r.degradation} | {r.top1:.2f} | {r.eer:.2f} | {r.recall_at_fpr:.2f} |" for r in rows
    )
    return f"{head}\n{body}"
