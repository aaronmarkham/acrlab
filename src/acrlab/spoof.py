"""Synthetic-voice (spoof) detection stage.

`SpoofStage` wraps any clip-level anti-spoofing model in `WindowedDetector`
and reports one finding per track. Scores are on the model's own scale, so
the stage flags nothing until it has a threshold: pass one, or call
`calibrate` with audio known to be genuine.

The model is supplied as a `ClipScorer`. Two are provided for the
W2V2-AASIST checkpoint (wav2vec 2.0 XLS-R front end, AASIST back end):
`w2v2_aasist_onnx_scorer`, which needs only onnxruntime, and
`w2v2_aasist_scorer`, the PyTorch reference path.
"""
from __future__ import annotations

import importlib
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from .metrics import threshold_at_fpr
from .types import Audio, Finding
from .windowed import ClipScorer, WindowedDetector, WindowedResult

# W2V2-AASIST scores exactly 64,600 samples at 16 kHz. Its wrapper does not
# resample (it ignores the sample rates it is given), so the 16 kHz resample
# in WindowedDetector is what makes other input rates correct. Do not change
# these for this model.
W2V2_AASIST_SR = 16000
W2V2_AASIST_SAMPLES = 64600
W2V2_AASIST_WIN_S = W2V2_AASIST_SAMPLES / W2V2_AASIST_SR


@dataclass
class Calibration:
    """What a threshold was derived from, so it can be audited."""

    fpr: float
    threshold: float          # track level
    window_threshold: float   # window level, for spans
    n_tracks: int             # genuine tracks that produced a score
    n_windows: int
    n_dropped: int            # genuine tracks with no audible window


class SpoofStage:
    name = "spoof"

    def __init__(
        self,
        clip_scorer: ClipScorer,
        *,
        threshold: float | None = None,
        window_threshold: float | None = None,
        sr: int = W2V2_AASIST_SR,
        win_s: float = W2V2_AASIST_WIN_S,
        hop_s: float | None = None,
        aggregate: str = "mean",
        preprocess: Callable[[Audio], Audio] | None = None,
        label: str = "synthetic_voice",
        **detector_options,
    ):
        """`threshold` decides whether a track is flagged. `window_threshold`
        decides which windows count toward the reported spans; it is a
        separate number because window scores spread wider than track
        scores. With `aggregate="max"` the two coincide, so it defaults to
        `threshold` there and to no spans otherwise.

        A flagged track can have no spans. Under "mean" or "top_k" a track
        is flagged when its windows are moderately high throughout, without
        any single window clearing the stricter window threshold. That
        means the evidence is spread across the track, not missing.

        `preprocess` runs before windowing. For music, pass a vocal
        separator: a detector trained on speech should hear the voice, not
        the backing track, and silent stretches of the stem are skipped."""
        self.detector = WindowedDetector(
            clip_scorer, sr=sr, win_s=win_s, hop_s=hop_s, aggregate=aggregate, **detector_options
        )
        self.threshold, self.window_threshold = threshold, window_threshold
        self.preprocess, self.label = preprocess, label
        self.calibration: Calibration | None = None

    def _window_threshold(self) -> float | None:
        if self.window_threshold is not None:
            return self.window_threshold
        return self.threshold if self.detector.aggregate == "max" else None

    def _result(self, audio: Audio, window_threshold: float | None = None) -> WindowedResult:
        if self.preprocess is not None:
            audio = self.preprocess(audio)
        return self.detector.score(audio, window_threshold)

    def score(self, audio: Audio) -> float:
        """Track-level score; higher means more likely synthetic. NaN when
        the track has no audible window to score."""
        return self._result(audio).score

    def calibrate(
        self, genuine: list[Audio], fpr: float = 0.01, allow_small: bool = False
    ) -> Calibration:
        """Set both thresholds so that at most `fpr` of this genuine audio is
        flagged: tracks for `threshold`, pooled windows for `window_threshold`.

        Tracks with no audible window are dropped and counted. Fewer than
        1 / fpr usable tracks cannot resolve the requested rate (the
        threshold would just be the highest genuine score), so that raises
        unless `allow_small` is set.

        Calibrate on audio that looks like production traffic: the same
        codecs, genres and preprocessing."""
        results = [self._result(a) for a in genuine]
        scored = [r for r in results if r.n_windows > 0]
        needed = math.ceil(1 / fpr) if fpr > 0 else 1
        if len(scored) < needed and not allow_small:
            raise ValueError(
                f"{len(scored)} usable genuine tracks cannot resolve a {fpr:.2%} "
                f"false-positive rate; need at least {needed} "
                f"({len(results) - len(scored)} had no audible window). "
                "Pass allow_small=True to calibrate anyway."
            )
        if not scored:
            raise ValueError("no genuine track produced a score")
        windows = np.concatenate([r.window_scores for r in scored])
        self.calibration = Calibration(
            fpr,
            threshold_at_fpr(np.array([r.score for r in scored]), fpr),
            threshold_at_fpr(windows, fpr),
            len(scored), len(windows), len(results) - len(scored),
        )
        self.threshold = self.calibration.threshold
        self.window_threshold = self.calibration.window_threshold
        return self.calibration

    def run(self, audio: Audio) -> list[Finding]:
        result = self._result(audio, self._window_threshold())
        calibrated = self.threshold is not None
        flagged = calibrated and result.n_windows > 0 and result.score > self.threshold
        return [
            Finding(
                self.name,
                self.label,
                result.score,
                flagged,
                {
                    "calibrated": calibrated,
                    "threshold": self.threshold,
                    "window_threshold": self._window_threshold(),
                    "aggregate": self.detector.aggregate,
                    "n_windows": result.n_windows,
                    "n_skipped_silent": result.n_skipped,
                    "window_scores": result.window_scores.tolist(),
                    # Spans locate concentrated evidence for a flag. An
                    # unflagged track reports none, whatever its windows did.
                    # A flagged track may also report none: see __init__.
                    "spans": [(s.start_s, s.end_s, s.score) for s in result.spans]
                    if flagged else [],
                },
            )
        ]

    @classmethod
    def from_w2v2_aasist_onnx(cls, onnx_path: str | Path, **options) -> "SpoofStage":
        _reject_geometry_overrides(options)
        return cls(w2v2_aasist_onnx_scorer(onnx_path), **options)

    @classmethod
    def from_w2v2_aasist(cls, repo_dir: str | Path, **options) -> "SpoofStage":
        _reject_geometry_overrides(options)
        return cls(w2v2_aasist_scorer(repo_dir), **options)


def _reject_geometry_overrides(options: dict) -> None:
    if options.get("sr", W2V2_AASIST_SR) != W2V2_AASIST_SR or (
        abs(options.get("win_s", W2V2_AASIST_WIN_S) - W2V2_AASIST_WIN_S) > 1e-9
    ):
        raise ValueError("W2V2-AASIST scores 64,600-sample windows at 16 kHz; sr and win_s are fixed")


def _bona_fide_to_spoof(output: np.ndarray, n: int) -> np.ndarray:
    """Model output -> spoof scores. Accepts two-class logits [n, 2] (index 1
    is bona fide) or a bona-fide score per clip [n]."""
    output = np.asarray(output, dtype=float)
    if output.ndim == 2 and output.shape == (n, 2):
        return -output[:, 1]
    if output.size == n:
        return -output.reshape(n)
    raise ValueError(f"unexpected model output shape {output.shape} for {n} clips")


def w2v2_aasist_onnx_scorer(onnx_path: str | Path, providers: list[str] | None = None) -> ClipScorer:
    """ClipScorer for the `w2v2-aasist.onnx` export in the model repository.
    Needs only onnxruntime (`pip install acrlab[spoof]`): no fairseq, no
    torch, no separate XLS-R base weights.

    Verified against the real export (repository revision 28cd183): input
    `wav [batch, 64600]`, output `logits [batch, 2]`. On 1,000 ASVspoof 2019
    LA test clips its scores matched the published PyTorch scores with
    correlation 0.999999, every sign in agreement, and a largest absolute
    difference of 0.20 on logits of about +-6. `scripts/check_w2v2_aasist.py`
    repeats that check. Compare with a tolerance, never for equality.
    """
    import onnxruntime as ort

    onnx_path = Path(onnx_path)
    if not onnx_path.exists():
        raise FileNotFoundError(onnx_path)
    session = ort.InferenceSession(str(onnx_path), providers=providers or ["CPUExecutionProvider"])
    model_input = session.get_inputs()[0]
    fixed_batch = model_input.shape[0] if isinstance(model_input.shape[0], int) else None

    def run(batch: np.ndarray) -> np.ndarray:
        out = session.run(None, {model_input.name: batch.astype(np.float32)})[0]
        return _bona_fide_to_spoof(out, len(batch))

    def score(windows: np.ndarray, sr: int) -> np.ndarray:
        if sr != W2V2_AASIST_SR or windows.shape[1] != W2V2_AASIST_SAMPLES:
            raise ValueError(
                f"W2V2-AASIST needs {W2V2_AASIST_SAMPLES} samples at {W2V2_AASIST_SR} Hz, "
                f"got {windows.shape[1]} at {sr} Hz"
            )
        if fixed_batch is None or fixed_batch == len(windows):
            return run(windows)
        return np.concatenate([run(windows[i : i + fixed_batch])
                               for i in range(0, len(windows), fixed_batch)])

    return score


def w2v2_aasist_scorer(repo_dir: str | Path) -> ClipScorer:
    """ClipScorer for the PyTorch wrapper in a local copy of the
    SpeechAntiSpoofingBenchmarks/W2V2-AASIST repository. This is the
    reference path and a heavy one: the wrapper imports `speech_spoof_bench`
    and fairseq 0.12.2 and needs the 3.8 GB `xlsr2_300m.pt` beside it (see
    the repository's implementation notes). Prefer the ONNX scorer for
    everyday runs; its agreement with the published PyTorch scores makes
    this path optional.

    NOT RUN against the real model. The interface was checked by reading
    the repository: `score_batch` returns logit index 1, bona fide, so the
    negation here is right. The wiring is tested against a stub. Importing
    the repository executes its code, so only point this at a copy you trust.
    """
    repo = Path(repo_dir).resolve()
    if not (repo / "w2v2_aasist.py").exists():
        raise FileNotFoundError(f"no w2v2_aasist.py in {repo}")
    # The wrapper imports its sibling `_net` by bare name. Evict copies cached
    # from a different folder, or a second repository would silently reuse
    # the first one's code.
    for name in ("w2v2_aasist", "_net"):
        cached = sys.modules.get(name)
        cached_file = getattr(cached, "__file__", None)
        if cached is not None and (cached_file is None or Path(cached_file).resolve().parent != repo):
            del sys.modules[name]
    if str(repo) in sys.path:
        sys.path.remove(str(repo))
    sys.path.insert(0, str(repo))
    model = importlib.import_module("w2v2_aasist").W2V2AASIST()
    model.load()

    def score(windows: np.ndarray, sr: int) -> np.ndarray:
        if sr != W2V2_AASIST_SR:
            raise ValueError(f"W2V2-AASIST does not resample; got {sr} Hz, need {W2V2_AASIST_SR}")
        bona_fide = model.score_batch([w for w in windows], [sr] * len(windows))
        return _bona_fide_to_spoof(bona_fide, len(windows))

    return score
