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
from .fingerprint import Matcher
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
    if not positives:
        raise ValueError("positives are empty; provide at least one positive audio item")
    if not negatives:
        raise ValueError("negatives are empty; provide at least one negative audio item")
    rows = []
    for name, degrade in (suite or default_suite()).items():
        # A scorer returns NaN for audio it could not score (e.g. no audible
        # window). Those items are left out; n_pos / n_neg show what remains.
        pos = np.array([scorer(degrade(a)) for a in positives], dtype=float)
        neg = np.array([scorer(degrade(a)) for a in negatives], dtype=float)
        pos, neg = pos[~np.isnan(pos)], neg[~np.isnan(neg)]
        if len(pos) == 0 or len(neg) == 0:
            rows.append(Row(name, float("nan"), float("nan"), len(pos), len(neg)))
            continue
        rows.append(Row(name, eer(pos, neg), recall_at_fpr(pos, neg, fpr), len(pos), len(neg)))
    return rows


def _random_crop(audio: Audio, seconds: float, rng: np.random.Generator) -> Audio:
    start = rng.uniform(0, max(audio.duration - seconds, 0))
    return crop(audio, start, seconds)


def evaluate_fingerprinter(
    index: Matcher,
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
    score, so a wrong-track match still counts against top1."""
    if not references:
        raise ValueError("references are empty; provide at least one indexed track")
    if not distractors:
        raise ValueError("distractors are empty; provide at least one unindexed track")
    if queries_per_track < 1:
        raise ValueError("queries_per_track must be greater than zero")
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
    def value(number: float) -> str:
        return f"{number:.2f}" if np.isfinite(number) else "n/a"

    with_top1 = any(r.top1 is not None for r in rows)
    cols = ["degradation", *(["top-1"] if with_top1 else []), "EER", f"recall @ {fpr:.0%} FPR"]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        cells = [r.degradation]
        if with_top1:
            cells.append("-" if r.top1 is None else value(r.top1))
        cells += [value(r.eer), value(r.recall_at_fpr)]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


_FRACTIONAL_BLOCKS = "▏▎▍▌▋▊▉"
_STATUS_COLORS = {
    "strong": "\033[32m",
    "degraded": "\033[33m",
    "broken": "\033[31m",
    "unavailable": "\033[90m",
}


def _display_name(name: str) -> str:
    first, separator, rest = name.partition(" ")
    label = {"lowpass": "Low-pass", "mp3": "MP3", "opus": "Opus"}.get(
        first, first.capitalize()
    )
    if not separator:
        return label
    if first == "hard" and rest.startswith("clipping "):
        return f"Hard clipping · {rest.removeprefix('clipping ')}"
    if first == "pitch" and rest.endswith(" st"):
        amount = rest.removesuffix(" st")
        try:
            unit = "semitone" if abs(float(amount)) <= 1 else "semitones"
        except ValueError:
            pass
        else:
            rest = f"{amount} {unit}"
    elif first in {"mp3", "opus"} and rest.endswith("k"):
        rest = f"{rest.removesuffix('k')} kbps"
    return f"{label} · {rest}"


def _bar(value: float, width: int = 10) -> str:
    if not np.isfinite(value):
        return " " * width
    units = round(min(max(value, 0.0), 1.0) * width * 8)
    full, remainder = divmod(units, 8)
    partial = _FRACTIONAL_BLOCKS[remainder - 1] if remainder else ""
    return ("█" * full + partial).ljust(width)


def _row_available(row: Row) -> bool:
    values = [row.eer, row.recall_at_fpr]
    if row.top1 is not None:
        values.append(row.top1)
    return bool(np.all(np.isfinite(values)))


def _status(row: Row) -> str:
    if not _row_available(row):
        return "unavailable"
    top1_strong = row.top1 is None or row.top1 >= 0.8
    top1_degraded = row.top1 is None or row.top1 >= 0.4
    if row.eer <= 0.1 and row.recall_at_fpr >= 0.8 and top1_strong:
        return "strong"
    if row.eer <= 0.35 and row.recall_at_fpr >= 0.25 and top1_degraded:
        return "degraded"
    return "broken"


def _quality(row: Row) -> float:
    values = [1 - row.eer, row.recall_at_fpr]
    if row.top1 is not None:
        values.append(row.top1)
    return float(np.mean(values))


def _percent(value: float, width: int) -> str:
    return f"{value:>{width}.0%}" if np.isfinite(value) else "n/a".rjust(width)


def format_terminal_table(rows: list[Row], fpr: float = 0.01, *, color: bool = False) -> str:
    """Format evaluation rows for people reading an interactive terminal."""
    if not rows:
        return "No evaluation results."

    names = [_display_name(row.degradation) for row in rows]
    name_width = max(len("Degradation"), *(len(name) for name in names))
    with_top1 = any(row.top1 is not None for row in rows)
    top_width = 15
    recall_header = f"Recall @ {fpr:.0%} FPR ↑"

    header_parts = [f"{'Degradation':<{name_width}}"]
    if with_top1:
        header_parts.append(f"{'Top-1 match':<{top_width}}")
    header_parts.extend([f"{'EER ↓':>7}", f"{recall_header:>{len(recall_header)}}", "Result"])
    header = "  ".join(header_parts)
    lines = [header, "─" * len(header)]

    counts = {"strong": 0, "degraded": 0, "broken": 0, "unavailable": 0}
    for row, name in zip(rows, names):
        status = _status(row)
        counts[status] += 1
        cells = [f"{name:<{name_width}}"]
        if with_top1:
            if row.top1 is None:
                top1 = "—".center(top_width)
            elif np.isfinite(row.top1):
                top1 = f"{_percent(row.top1, 4)} {_bar(row.top1)}"
            else:
                top1 = "n/a".center(top_width)
            cells.append(top1)
        cells.extend([
            _percent(row.eer, 7),
            _percent(row.recall_at_fpr, len(recall_header)),
        ])
        label = f"● {status}"
        if color:
            label = f"{_STATUS_COLORS[status]}{label}\033[0m"
        cells.append(label)
        lines.append("  ".join(cells))

    candidates = [
        row for row in rows
        if row.degradation.lower() != "clean" and _row_available(row)
    ] or [row for row in rows if _row_available(row)]
    summary_names = ["strong", "degraded", "broken"]
    if counts["unavailable"]:
        summary_names.append("unavailable")
    summary = " · ".join(f"{counts[name]} {name}" for name in summary_names)
    weakest = (
        _display_name(min(candidates, key=_quality).degradation)
        if candidates else "unavailable"
    )
    lines.extend(["", f"Summary: {summary}", f"Weakest transformation: {weakest}"])
    return "\n".join(lines)
