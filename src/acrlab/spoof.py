"""Synthetic-voice (spoof) detection stage.

`SpoofStage` wraps any clip-level anti-spoofing model in `WindowedDetector`
and reports one finding per track. Scores are on the model's own scale, so
the stage flags nothing until it has a threshold: pass one, or call
`calibrate` with audio known to be genuine.

The model is supplied as a `ClipScorer`. `w2v2_aasist_scorer` builds one for
the W2V2-AASIST checkpoint (wav2vec 2.0 XLS-R front end, AASIST back end).
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Callable

import numpy as np

from .metrics import threshold_at_fpr
from .types import Audio, Finding
from .windowed import ClipScorer, WindowedDetector

# W2V2-AASIST was trained on 64,600-sample clips at 16 kHz.
W2V2_AASIST_SR = 16000
W2V2_AASIST_WIN_S = 64600 / 16000


class SpoofStage:
    name = "spoof"

    def __init__(
        self,
        clip_scorer: ClipScorer,
        *,
        threshold: float | None = None,
        sr: int = W2V2_AASIST_SR,
        win_s: float = W2V2_AASIST_WIN_S,
        hop_s: float | None = None,
        aggregate: str = "mean",
        preprocess: Callable[[Audio], Audio] | None = None,
        label: str = "synthetic_voice",
        **detector_options,
    ):
        """`preprocess` runs before windowing. For music, pass a vocal
        separator: a detector trained on speech should hear the voice, not
        the backing track, and silent stretches of the stem are skipped."""
        self.detector = WindowedDetector(
            clip_scorer, sr=sr, win_s=win_s, hop_s=hop_s, aggregate=aggregate, **detector_options
        )
        self.threshold, self.preprocess, self.label = threshold, preprocess, label

    def score(self, audio: Audio) -> float:
        """Track-level score; higher means more likely synthetic."""
        return self._result(audio).score

    def _result(self, audio: Audio):
        if self.preprocess is not None:
            audio = self.preprocess(audio)
        return self.detector.score(audio, self.threshold)

    def calibrate(self, genuine: list[Audio], fpr: float = 0.01) -> float:
        """Set the threshold so that at most `fpr` of this genuine audio is
        flagged. Calibrate on audio that looks like production traffic: the
        same codecs, genres and preprocessing."""
        scores = np.array([self.score(a) for a in genuine])
        self.threshold = threshold_at_fpr(scores, fpr)
        return self.threshold

    def run(self, audio: Audio) -> list[Finding]:
        result = self._result(audio)
        calibrated = self.threshold is not None
        return [
            Finding(
                self.name,
                self.label,
                result.score,
                calibrated and result.n_windows > 0 and result.score > self.threshold,
                {
                    "calibrated": calibrated,
                    "threshold": self.threshold,
                    "aggregate": self.detector.aggregate,
                    "n_windows": result.n_windows,
                    "n_skipped_silent": result.n_skipped,
                    "window_scores": result.window_scores.tolist(),
                    "spans": [(s.start_s, s.end_s, s.score) for s in result.spans],
                },
            )
        ]

    @classmethod
    def from_w2v2_aasist(cls, repo_dir: str | Path, **options) -> "SpoofStage":
        return cls(w2v2_aasist_scorer(repo_dir), **options)


def w2v2_aasist_scorer(repo_dir: str | Path) -> ClipScorer:
    """ClipScorer for a local copy of the SpeechAntiSpoofingBenchmarks/W2V2-AASIST
    model repository (it must contain `w2v2_aasist.py`, `_net.py`, the
    checkpoint and the XLS-R base weights the model card tells you to fetch).

    NOT RUN against the real model: this follows the interface on the model
    card (`W2V2AASIST().load()`, then `score_batch(list_of_audio,
    list_of_sample_rates)`, higher meaning more bona fide). The wiring is
    tested against a stub with that interface. Importing the repository
    executes its code, so only point this at a copy you trust.
    """
    repo_dir = str(Path(repo_dir).resolve())
    if not (Path(repo_dir) / "w2v2_aasist.py").exists():
        raise FileNotFoundError(f"no w2v2_aasist.py in {repo_dir}")
    if repo_dir not in sys.path:
        sys.path.insert(0, repo_dir)
    model = importlib.import_module("w2v2_aasist").W2V2AASIST()
    model.load()

    def score(windows: np.ndarray, sr: int) -> np.ndarray:
        bona_fide = model.score_batch([w for w in windows], [sr] * len(windows))
        return -np.asarray(bona_fide, dtype=float)  # flip: higher = more synthetic

    return score
