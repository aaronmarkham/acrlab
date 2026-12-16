from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from acrlab.stages import SyntheticSongStage, VoiceMatchStage, WatermarkStage
from acrlab.types import Audio


class FakeDetector:
    def eval(self):
        return self

    def detect_watermark(self, waveform, sample_rate):
        assert waveform.shape == (1, 1, 16)
        assert sample_rate == 16000
        return torch.tensor([0.75]), torch.tensor([[1, 0, 1, 0]])


def test_watermark_stage_uses_audioseal_shape_and_flattens_message():
    stage = WatermarkStage(detector=FakeDetector(), threshold=0.5)

    finding = stage.run(Audio(np.zeros(16, dtype=np.float32), 16000))[0]

    assert finding.score == 0.75
    assert finding.flagged
    assert finding.detail["message_bits"] == [1, 0, 1, 0]
    assert finding.detail["message_valid"]

    negative = WatermarkStage(detector=FakeDetector(), threshold=0.8).run(
        Audio(np.zeros(16, dtype=np.float32), 16000)
    )[0]
    assert not negative.flagged
    assert negative.detail["message_bits"] == []


class FakeSongClassifier:
    config = SimpleNamespace(audio=SimpleNamespace(sample_rate=8, max_len=8))

    def __init__(self):
        self.chunks = None

    def eval(self):
        return self

    def __call__(self, chunks):
        self.chunks = chunks.clone()
        return torch.linspace(-2.0, 2.0, len(chunks))[:, None]


def test_synthetic_song_stage_uses_windowed_detector_without_padding_silence():
    classifier = FakeSongClassifier()
    stage = SyntheticSongStage(classifier=classifier, threshold=0.49)
    audio = Audio(np.arange(17, dtype=np.float32), 8)

    finding = stage.run(audio)[0]

    assert stage.clip_s == 1.0
    assert classifier.chunks.shape == (4, 8)
    assert classifier.chunks[-1].tolist() == list(range(9, 17))
    assert finding.score == pytest.approx(0.5)
    assert finding.flagged
    assert len(finding.detail["per_chunk"]) == 4
    assert finding.detail["window_starts_s"] == [0.0, 0.5, 1.0, 1.125]

    silent = stage.run(Audio(np.zeros(16, dtype=np.float32), 8))[0]
    assert np.isnan(silent.score)
    assert not silent.flagged
    assert silent.detail["n_windows"] == 0
    assert silent.detail["n_skipped_silent"] == 3


class FakeVoiceEncoder:
    def eval(self):
        return self

    def encode_batch(self, waveforms):
        mean = waveforms.mean(dim=1)
        rms = torch.sqrt(torch.mean(waveforms**2, dim=1))
        return torch.stack([mean, rms], dim=-1)[:, None, :]


def test_voice_match_stage_enrolls_and_compares_normalized_embeddings():
    stage = VoiceMatchStage(encoder=FakeVoiceEncoder(), threshold=0.9)
    enrolled = Audio(np.ones(16, dtype=np.float32), 16000)
    stage.enroll("speaker-a", enrolled)

    same = stage.run(enrolled)[0]
    different = stage.run(Audio(-np.ones(16, dtype=np.float32), 16000))[0]

    assert same.score == pytest.approx(1.0)
    assert same.flagged
    assert different.score == pytest.approx(0.0, abs=1e-6)
    assert not different.flagged

    uncalibrated = VoiceMatchStage(encoder=FakeVoiceEncoder())
    uncalibrated.enroll("speaker-a", enrolled)
    score_only = uncalibrated.run(enrolled)[0]
    assert score_only.score == pytest.approx(1.0)
    assert not score_only.flagged
    assert not score_only.detail["calibrated"]
