"""Independent pipeline stages for fingerprint and model-backed detection."""
from __future__ import annotations

from typing import Any

import numpy as np

from .audio import resample
from .fingerprint import Matcher
from .types import Audio, Finding
from .windowed import WindowedDetector


class FingerprintStage:
    """Match against a reference catalog.

    ``min_score`` is on the matcher's own scale: aligned hashes for
    ``FingerprintIndex`` and mean cosine similarity for ``EmbeddingIndex``.
    """

    name = "fingerprint"

    def __init__(self, index: Matcher, min_score: float = 20):
        self.index, self.min_score = index, min_score

    def run(self, audio: Audio) -> list[Finding]:
        return [
            Finding(
                self.name,
                match.track_id,
                float(match.score),
                match.score >= self.min_score,
                {"offset_s": match.offset_s, "coverage": match.coverage},
            )
            for match in self.index.query(audio, top_k=3)
        ]


def _tensor(audio: Audio, sample_rate: int):
    import torch

    samples = resample(audio, sample_rate).samples.astype(np.float32, copy=False)
    return torch.from_numpy(samples)


def _config_value(config: Any, name: str, default: Any) -> Any:
    if config is None:
        return default
    return config.get(name, default) if isinstance(config, dict) else getattr(config, name, default)


class WatermarkStage:
    """Detect AudioSeal's localized 16-bit speech watermark.

    Install with ``pip install acrlab[watermark]``. ``detector`` supports
    weights-free tests and custom AudioSeal-compatible checkpoints.
    """

    name = "watermark"

    def __init__(
        self,
        model: str = "audioseal_detector_16bits",
        threshold: float = 0.5,
        *,
        detector: Any | None = None,
    ):
        if detector is None:
            from audioseal import AudioSeal

            detector = AudioSeal.load_detector(model)
        self.detector = detector.eval() if hasattr(detector, "eval") else detector
        self.model_name = model
        self.threshold = threshold

    def run(self, audio: Audio) -> list[Finding]:
        import torch

        waveform = _tensor(audio, 16000)[None, None, :]  # batch, channels, samples
        with torch.inference_mode():
            probability, message = self.detector.detect_watermark(
                waveform, sample_rate=16000
            )
        score = float(probability.reshape(-1)[0].item())
        flagged = score >= self.threshold
        bits = (
            []
            if message is None or not flagged
            else message.reshape(-1).detach().cpu().tolist()
        )
        return [
            Finding(
                self.name,
                "audioseal",
                score,
                flagged,
                {
                    "message_bits": bits,
                    "message_valid": flagged,
                    "model": self.model_name,
                },
            )
        ]


class SyntheticSongStage:
    """Detect end-to-end synthetic songs with SONICS SpecTTTra.

    The official checkpoint emits one logit per clip because it is trained
    with ``BCEWithLogitsLoss``. This stage applies sigmoid, skips silent
    windows, and aggregates track scores through ``WindowedDetector``. The
    checkpoint supplies the sample rate and clip length, so both 5-second and
    120-second models use their expected input shape. Install with
    ``pip install acrlab[synthetic]``.
    """

    name = "synthetic_song"

    def __init__(
        self,
        model: str = "awsaf49/sonics-spectttra-gamma-5s",
        clip_s: float | None = None,
        threshold: float = 0.5,
        *,
        classifier: Any | None = None,
        hop_s: float | None = None,
        aggregate: str = "mean",
        top_frac: float = 0.2,
        min_rms_db: float | None = -50.0,
        batch_size: int = 8,
    ):
        if classifier is None:
            from sonics import HFAudioClassifier

            classifier = HFAudioClassifier.from_pretrained(model)
        self.model = classifier.eval() if hasattr(classifier, "eval") else classifier
        audio_config = _config_value(getattr(classifier, "config", None), "audio", None)
        self.sample_rate = int(_config_value(audio_config, "sample_rate", 16000))
        configured_samples = int(_config_value(audio_config, "max_len", 5 * self.sample_rate))
        self.clip_samples = (
            configured_samples if clip_s is None else int(clip_s * self.sample_rate)
        )
        if self.clip_samples < 1:
            raise ValueError("clip_s must produce at least one sample")
        self.clip_s = self.clip_samples / self.sample_rate
        self.model_name = model
        self.threshold = threshold
        self.detector = WindowedDetector(
            self._score_clips,
            sr=self.sample_rate,
            win_s=self.clip_s,
            hop_s=hop_s,
            aggregate=aggregate,
            top_frac=top_frac,
            min_rms_db=min_rms_db,
            batch_size=batch_size,
        )

    def _score_clips(self, windows: np.ndarray, sample_rate: int) -> np.ndarray:
        import torch

        if sample_rate != self.sample_rate or windows.shape[1] != self.clip_samples:
            raise ValueError(
                f"SONICS needs {self.clip_samples} samples at {self.sample_rate} Hz, "
                f"got {windows.shape[1]} at {sample_rate} Hz"
            )
        with torch.inference_mode():
            logits = self.model(torch.from_numpy(windows)).reshape(len(windows), -1)
            if logits.shape[1] != 1:
                raise ValueError(f"expected one SONICS logit per clip, got {tuple(logits.shape)}")
            return torch.sigmoid(logits[:, 0]).detach().cpu().numpy()

    def run(self, audio: Audio) -> list[Finding]:
        result = self.detector.score(audio, window_threshold=self.threshold)
        flagged = bool(np.isfinite(result.score) and result.score >= self.threshold)
        return [
            Finding(
                self.name,
                "ai_generated",
                result.score,
                flagged,
                {
                    "aggregate": self.detector.aggregate,
                    "clip_s": self.clip_s,
                    "model": self.model_name,
                    "n_skipped_silent": result.n_skipped,
                    "n_windows": result.n_windows,
                    "per_chunk": result.window_scores.tolist(),
                    "spans": [
                        (span.start_s, span.end_s, span.score) for span in result.spans
                    ]
                    if flagged
                    else [],
                    "window_starts_s": result.window_starts_s.tolist(),
                },
            )
        ]


class VoiceMatchStage:
    """Match a voice against enrolled SpeechBrain ECAPA embeddings.

    This answers "whose voice is this", not "is it synthetic". Run it on a
    separated vocal stem; a full music mix can mostly embed the backing track.
    Cosine thresholds depend on the recording domain and must be calibrated
    with the evaluation harness. With no threshold, scores are returned but
    nothing is flagged. Install with ``pip install acrlab[voice]``.
    """

    name = "voice_match"

    def __init__(
        self,
        threshold: float | None = None,
        source: str = "speechbrain/spkrec-ecapa-voxceleb",
        *,
        encoder: Any | None = None,
    ):
        if encoder is None:
            from speechbrain.inference.speaker import EncoderClassifier

            encoder = EncoderClassifier.from_hparams(source=source)
        self.encoder = encoder.eval() if hasattr(encoder, "eval") else encoder
        self.source = source
        self.threshold = threshold
        self.references: dict[str, np.ndarray] = {}

    def _embed(self, audio: Audio) -> np.ndarray:
        import torch

        with torch.inference_mode():
            embedding = self.encoder.encode_batch(_tensor(audio, 16000)[None, :])
        vector = embedding.squeeze().detach().cpu().numpy()
        return vector / (np.linalg.norm(vector) + 1e-12)

    def enroll(self, artist: str, audio: Audio) -> None:
        self.references[artist] = self._embed(audio)

    def run(self, audio: Audio) -> list[Finding]:
        query = self._embed(audio)
        findings = []
        for artist, reference in self.references.items():
            score = float(query @ reference)
            flagged = self.threshold is not None and score >= self.threshold
            findings.append(
                Finding(
                    self.name,
                    artist,
                    score,
                    flagged,
                    {
                        "calibrated": self.threshold is not None,
                        "model": self.source,
                        "threshold": self.threshold,
                    },
                )
            )
        return findings
