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
import json
import math
import os
import tempfile
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from .audio import load
from .degrade import Degradation, spoof_suite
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


@dataclass
class LabeledResult:
    """Per-group tables plus an account of what they do and do not cover."""

    groups: dict[str, list[Row]]
    n_items: int
    unreadable: list[tuple[Path, str]] = field(default_factory=list)  # (path, error)
    unscored: list[Path] = field(default_factory=list)   # no audible window
    skipped_groups: list[str] = field(default_factory=list)  # lacked a class

    @property
    def n_used(self) -> int:
        return self.n_items - len(self.unreadable) - len(self.unscored)

    def coverage(self) -> str:
        return (
            f"{self.n_used} of {self.n_items} files scored "
            f"({len(self.unreadable)} unreadable, {len(self.unscored)} with no audible window)"
        )


class ScoreCache:
    """Track-level scores on disk, so a rerun does not pay for the model again.

    Keys include the scorer id, the degradation, and the file's path, size
    and modification time. The id must change whenever anything that
    affects a score changes (model, aggregate, window settings,
    preprocessing): cached values are final track scores, not window scores.

    Saves replace the file atomically, so a crash mid-save leaves the
    previous version. A cache file that cannot be parsed is treated as
    empty, with a warning, instead of stopping the run.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._data: dict[str, float | None] = {}
        self._dirty = False
        if self.path.exists():
            try:
                data = json.loads(self.path.read_text())
                if not isinstance(data, dict):
                    raise ValueError("not a JSON object")
                self._data = data
            except (OSError, ValueError) as exc:
                warnings.warn(f"ignoring unreadable score cache {self.path}: {exc}", stacklevel=2)

    def __len__(self) -> int:
        return len(self._data)

    @staticmethod
    def _key(scorer_id: str, degradation: str, file: Path) -> str:
        stat = file.stat()
        return f"{scorer_id}|{degradation}|{file}|{stat.st_size}|{stat.st_mtime_ns}"

    def get(self, scorer_id: str, degradation: str, file: Path) -> float | None:
        """The cached score (NaN for a cached 'could not score'), or None."""
        key = self._key(scorer_id, degradation, file)
        if key not in self._data:
            return None
        value = self._data[key]
        return float("nan") if value is None else float(value)

    def put(self, scorer_id: str, degradation: str, file: Path, score: float) -> None:
        self._data[self._key(scorer_id, degradation, file)] = (
            None if math.isnan(score) else float(score)
        )
        self._dirty = True

    def save(self) -> None:
        if not self._dirty:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        handle, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=self.path.name, suffix=".tmp")
        try:
            with os.fdopen(handle, "w") as out:
                json.dump(self._data, out)
            os.replace(tmp, self.path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
        self._dirty = False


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
    cache: ScoreCache | None = None,
    scorer_id: str | None = None,
    save_every: int = 25,
) -> LabeledResult:
    """Score every file once per degradation and tabulate by group.

    The default suite is the short `spoof_suite()`: each row costs a full
    model pass per file. `"all"` is always reported.

    Left out and listed in the result, never silently:
    - files the loader cannot read (scraped datasets always have a few);
    - files with no audible window under any degradation (score NaN);
    - groups without both a positive and a negative.

    With a cache, scores are written every `save_every` files and again
    when the loop ends for any reason, including Ctrl-C or a scorer error,
    so an interrupted run resumes where it stopped.
    """
    suite = suite or spoof_suite()
    if cache is not None and not scorer_id:
        raise ValueError("a cache needs a scorer_id that identifies the model and its settings")
    scores = {name: np.full(len(items), np.nan) for name in suite}
    unreadable: list[tuple[Path, str]] = []
    readable = np.ones(len(items), dtype=bool)
    try:
        for k, item in enumerate(items):
            # Only loading is guarded. An error from the scorer is a bug in the
            # detector, and should stop the run instead of shrinking the table.
            try:
                cached = (
                    {name: cache.get(scorer_id, name, item.path) for name in suite}
                    if cache is not None else dict.fromkeys(suite)
                )
                audio = loader(item.path) if any(v is None for v in cached.values()) else None
            except (OSError, RuntimeError, ValueError) as exc:
                unreadable.append((item.path, f"{type(exc).__name__}: {exc}"))
                readable[k] = False
                continue
            for name, degrade in suite.items():
                if cached[name] is None:
                    cached[name] = float(scorer(degrade(audio)))
                    if cache is not None:
                        cache.put(scorer_id, name, item.path, cached[name])
                scores[name][k] = cached[name]
            if cache is not None and save_every > 0 and (k + 1) % save_every == 0:
                cache.save()
    finally:
        if cache is not None:
            cache.save()

    scored = readable & ~np.any([np.isnan(s) for s in scores.values()], axis=0)
    unscored = [items[k].path for k in np.nonzero(readable & ~scored)[0]]
    positive = np.array([i.positive for i in items])
    groups = np.array([i.group for i in items])
    masks = {ALL: scored.copy()}
    masks.update({g: scored & (groups == g) for g in sorted(set(groups) - {""})})

    result = LabeledResult({}, len(items), unreadable, unscored)
    for group, mask in masks.items():
        pos_mask, neg_mask = mask & positive, mask & ~positive
        if not pos_mask.any() or not neg_mask.any():
            result.skipped_groups.append(group)
            continue
        result.groups[group] = [
            Row(name, eer(s[pos_mask], s[neg_mask]), recall_at_fpr(s[pos_mask], s[neg_mask], fpr),
                int(pos_mask.sum()), int(neg_mask.sum()))
            for name, s in scores.items()
        ]
    if ALL not in result.groups:
        raise ValueError(
            "no usable positives or no usable negatives to evaluate: " + result.coverage()
        )
    return result
