"""Pipeline stages.

FingerprintStage is tested. The three model-backed adapters below were
written from each project's documented API and have NOT been executed:
they need weights that are downloaded on first use. Treat them as starting
points and verify the call signatures against the installed versions.
"""
from __future__ import annotations

import numpy as np

from .audio import resample
from .fingerprint import Matcher
from .types import Audio, Finding


class FingerprintStage:
    """Match against a reference catalog. `min_score` is on the matcher's
    own scale: aligned hashes for FingerprintIndex, mean cosine similarity
    for EmbeddingIndex. Set it from the eval harness, not by eye."""

    name = "fingerprint"

    def __init__(self, index: Matcher, min_score: float = 20):
        self.index, self.min_score = index, min_score

    def run(self, audio: Audio) -> list[Finding]:
        return [
            Finding(self.name, m.track_id, float(m.score), m.score >= self.min_score,
                    {"offset_s": m.offset_s, "coverage": m.coverage})
            for m in self.index.query(audio, top_k=3)
        ]


def _tensor(audio: Audio, sr: int):
    import torch

    return torch.from_numpy(resample(audio, sr).samples.astype(np.float32))


class WatermarkStage:
    """UNVERIFIED adapter for AudioSeal (pip install acrlab[watermark])."""

    name = "watermark"

    def __init__(self, model: str = "audioseal_detector_16bits", threshold: float = 0.5):
        from audioseal import AudioSeal

        self.detector = AudioSeal.load_detector(model)
        self.threshold = threshold

    def run(self, audio: Audio) -> list[Finding]:
        wav = _tensor(audio, 16000)[None, None, :]  # (batch, channels, samples)
        prob, message = self.detector.detect_watermark(wav, 16000)
        prob = float(prob)
        return [Finding(self.name, "audioseal", prob, prob >= self.threshold,
                        {"message_bits": message.tolist()})]


class SyntheticSongStage:
    """UNVERIFIED adapter for SONICS SpecTTTra (pip install acrlab[synthetic]).

    The 5 s checkpoints are fast and weak; the 120 s ones are much stronger.
    Check the expected input length and output shape before trusting scores.
    """

    name = "synthetic_song"

    def __init__(self, model: str = "awsaf49/sonics-spectttra-gamma-5s",
                 clip_s: float = 5.0, threshold: float = 0.5):
        from sonics import HFAudioClassifier

        self.model = HFAudioClassifier.from_pretrained(model).eval()
        self.clip_s, self.threshold = clip_s, threshold

    def run(self, audio: Audio) -> list[Finding]:
        import torch

        wav = _tensor(audio, 16000)
        n = int(self.clip_s * 16000)
        chunks = [wav[i : i + n] for i in range(0, max(len(wav) - n + 1, 1), n)]
        chunks = [torch.nn.functional.pad(c, (0, n - len(c))) for c in chunks]
        with torch.no_grad():
            probs = torch.sigmoid(self.model(torch.stack(chunks))).flatten()
        score = float(probs.mean())
        return [Finding(self.name, "ai_generated", score, score >= self.threshold,
                        {"per_chunk": probs.tolist()})]


class VoiceMatchStage:
    """UNVERIFIED adapter for SpeechBrain ECAPA (pip install acrlab[voice]).

    Answers 'whose voice is this', not 'is it synthetic'. Run it on a
    separated vocal stem; a full mix will mostly embed the backing track.
    """

    name = "voice_match"

    def __init__(self, threshold: float = 0.5,
                 source: str = "speechbrain/spkrec-ecapa-voxceleb"):
        from speechbrain.inference.speaker import EncoderClassifier

        self.encoder = EncoderClassifier.from_hparams(source=source)
        self.threshold = threshold
        self.references: dict[str, np.ndarray] = {}

    def _embed(self, audio: Audio) -> np.ndarray:
        emb = self.encoder.encode_batch(_tensor(audio, 16000)[None, :])
        vec = emb.squeeze().detach().cpu().numpy()
        return vec / (np.linalg.norm(vec) + 1e-12)

    def enroll(self, artist: str, audio: Audio) -> None:
        self.references[artist] = self._embed(audio)

    def run(self, audio: Audio) -> list[Finding]:
        query = self._embed(audio)
        return [
            Finding(self.name, artist, float(query @ ref), float(query @ ref) >= self.threshold)
            for artist, ref in self.references.items()
        ]
