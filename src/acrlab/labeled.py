"""Evaluate a detector on a labelled set of files, overall and per group.

The manifest is a CSV with columns `path,label` and optionally `group`:

    path,label,group
    clips/a.flac,spoof,unseen_singer
    clips/b.flac,bonafide,unseen_singer

Paths are relative to the manifest. Use `group` for the split that matters
to generalisation (seen vs unseen singer, generator, codec): a detector's
headline number is usually its seen-condition number.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from .audio import load
from .degrade import Degradation, default_suite
from .evaluate import Row, Scorer
from .metrics import eer, recall_at_fpr
from .types import Audio

POSITIVE = {"1", "spoof", "fake", "synthetic", "deepfake", "ai", "positive"}
NEGATIVE = {"0", "bonafide", "bona-fide", "bona_fide", "real", "genuine", "human", "negative"}
ALL = "all"


@dataclass
class Item:
    path: Path
    positive: bool
    group: str = ""


def read_manifest(path: str | Path) -> list[Item]:
    path = Path(path)
    items = []
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        missing = {"path", "label"} - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path} is missing column(s): {', '.join(sorted(missing))}")
        for line, row in enumerate(reader, start=2):
            label = row["label"].strip().lower()
            if label not in POSITIVE | NEGATIVE:
                raise ValueError(f"{path}:{line}: unknown label {row['label']!r}")
            items.append(
                Item(path.parent / row["path"].strip(), label in POSITIVE,
                     (row.get("group") or "").strip())
            )
    return items


def evaluate_labeled(
    scorer: Scorer,
    items: list[Item],
    suite: dict[str, Degradation] | None = None,
    fpr: float = 0.01,
    loader: Callable[[Path], Audio] = load,
) -> tuple[dict[str, list[Row]], list[str]]:
    """Return ({group: rows per degradation}, groups skipped).

    Every file is scored once per degradation; groups are slices of those
    scores. `"all"` is always present. A group is skipped when it lacks
    positives or negatives, since neither metric is defined for it."""
    suite = suite or default_suite()
    positive = np.array([i.positive for i in items])
    if positive.all() or not positive.any():
        raise ValueError("the manifest needs at least one positive and one negative item")
    scores = {name: np.empty(len(items)) for name in suite}
    for k, item in enumerate(items):
        audio = loader(item.path)
        for name, degrade in suite.items():
            scores[name][k] = scorer(degrade(audio))

    groups = np.array([i.group for i in items])
    masks = {ALL: np.ones(len(items), dtype=bool)}
    masks.update({g: groups == g for g in sorted(set(groups) - {""})})
    results: dict[str, list[Row]] = {}
    skipped = []
    for group, mask in masks.items():
        pos_mask, neg_mask = mask & positive, mask & ~positive
        if not pos_mask.any() or not neg_mask.any():
            skipped.append(group)
            continue
        results[group] = [
            Row(name, eer(s[pos_mask], s[neg_mask]), recall_at_fpr(s[pos_mask], s[neg_mask], fpr),
                int(pos_mask.sum()), int(neg_mask.sum()))
            for name, s in scores.items()
        ]
    return results, skipped
