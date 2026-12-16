"""Track-level decisions from a clip-level model.

Spoof, synthetic-music and watermark models all score a short fixed-length
clip. A moderation decision is about a whole track. `WindowedDetector` is
the piece in between: cut the track into windows, skip the silent ones,
score the rest, combine the scores, and report which stretches were flagged.

How the window scores are combined is a policy choice with a measurable cost:

- "mean" suits fully synthetic tracks and is the most stable.
- "max" catches a short synthetic passage in a real track, and takes the
  false-positive rate of the single worst window.
- "top_k" averages the highest-scoring fraction of windows, in between.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .audio import resample
from .types import Audio

# (windows [n, samples] float32, sample rate) -> scores [n]; higher = more suspicious
ClipScorer = Callable[[np.ndarray, int], np.ndarray]

AGGREGATES = ("mean", "max", "top_k")


@dataclass
class Span:
    start_s: float
    end_s: float
    score: float  # highest window score inside the span


@dataclass
class WindowedResult:
    score: float                      # NaN when no window had audible content
    window_scores: np.ndarray
    window_starts_s: np.ndarray
    n_skipped: int = 0                # windows dropped as silent
    spans: list[Span] = field(default_factory=list)

    @property
    def n_windows(self) -> int:
        return len(self.window_scores)


class WindowedDetector:
    def __init__(
        self,
        clip_scorer: ClipScorer,
        sr: int = 16000,
        win_s: float = 4.0,
        hop_s: float | None = None,
        aggregate: str = "mean",
        top_frac: float = 0.2,
        min_rms_db: float | None = -50.0,
        batch_size: int = 8,
    ):
        if aggregate not in AGGREGATES:
            raise ValueError(f"aggregate must be one of {AGGREGATES}, got {aggregate!r}")
        if not 0 < top_frac <= 1:
            raise ValueError(f"top_frac must be in (0, 1], got {top_frac}")
        self.clip_scorer, self.sr = clip_scorer, sr
        self.win = int(round(win_s * sr))
        self.hop = int(round((hop_s if hop_s is not None else win_s / 2) * sr))
        if self.win < 1 or self.hop < 1:
            raise ValueError("win_s and hop_s must be positive")
        self.aggregate, self.top_frac = aggregate, top_frac
        self.min_rms_db, self.batch_size = min_rms_db, batch_size

    def windows(self, audio: Audio) -> tuple[np.ndarray, np.ndarray]:
        """Return (windows [n, win], start time of each in seconds).

        Audio shorter than one window is repeated to fill it, as anti-spoofing
        models are trained. Otherwise the last window is pulled back to end
        exactly at the end of the audio, so nothing goes unscored."""
        x = resample(audio, self.sr).samples.astype(np.float32)
        if len(x) == 0:
            return np.empty((0, self.win), dtype=np.float32), np.empty(0)
        if len(x) < self.win:
            reps = int(np.ceil(self.win / len(x)))
            return np.tile(x, reps)[None, : self.win], np.zeros(1)
        starts = list(range(0, len(x) - self.win + 1, self.hop))
        if starts[-1] != len(x) - self.win:
            starts.append(len(x) - self.win)
        starts_a = np.asarray(starts)
        return np.stack([x[s : s + self.win] for s in starts]), starts_a / self.sr

    def _aggregate(self, scores: np.ndarray) -> float:
        if self.aggregate == "mean":
            return float(scores.mean())
        if self.aggregate == "max":
            return float(scores.max())
        k = max(1, int(np.ceil(self.top_frac * len(scores))))
        return float(np.sort(scores)[-k:].mean())

    def score(self, audio: Audio, window_threshold: float | None = None) -> WindowedResult:
        """Score a track. With a window threshold, also return the flagged
        spans: runs of adjacent windows scoring above it, merged.

        The window threshold is its own number. Window scores spread wider
        than their per-track mean, so a threshold calibrated on aggregated
        track scores flags windows in most genuine tracks.

        A track with no audible window gets a score of NaN, not 0.0: zero is
        a real value on a logit scale and would pass for a very high or very
        low score. Callers drop NaN tracks and count them."""
        windows, starts = self.windows(audio)
        n_all = len(windows)
        if n_all and self.min_rms_db is not None:
            rms_db = 20 * np.log10(np.sqrt((windows**2).mean(axis=1)) + 1e-12)
            keep = rms_db >= self.min_rms_db
            windows, starts = windows[keep], starts[keep]
        if len(windows) == 0:
            return WindowedResult(float("nan"), np.empty(0), np.empty(0), n_skipped=n_all)
        scores = np.concatenate([
            np.asarray(self.clip_scorer(windows[i : i + self.batch_size], self.sr), dtype=float)
            .reshape(-1)
            for i in range(0, len(windows), self.batch_size)
        ])
        if len(scores) != len(windows):
            raise ValueError(
                f"clip scorer returned {len(scores)} scores for {len(windows)} windows"
            )
        result = WindowedResult(self._aggregate(scores), scores, starts, n_all - len(windows))
        if window_threshold is not None:
            result.spans = self._spans(scores, starts, window_threshold)
        return result

    def _spans(self, scores: np.ndarray, starts: np.ndarray, threshold: float) -> list[Span]:
        win_s = self.win / self.sr
        spans: list[Span] = []
        previous_flagged = False
        for s, start in zip(scores, starts):
            flagged = s > threshold
            if flagged:
                end = float(start + win_s)
                # Extend the open span only when the previous scored window was
                # flagged too and this one overlaps or touches it. A clean or
                # skipped (silent) window in between starts a new span.
                if previous_flagged and start <= spans[-1].end_s + 1e-9:
                    spans[-1].end_s = max(spans[-1].end_s, end)
                    spans[-1].score = max(spans[-1].score, float(s))
                else:
                    spans.append(Span(float(start), end, float(s)))
            previous_flagged = bool(flagged)
        return spans
