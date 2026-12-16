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

    def eval(self):
        return self

    def __call__(self, chunks):
        assert chunks.shape == (3, 8)
        assert torch.count_nonzero(chunks[-1, 1:]) == 0
        return torch.tensor([[-2.0], [0.0], [2.0]])


def test_synthetic_song_stage_uses_config_and_scores_all_chunks():
    stage = SyntheticSongStage(classifier=FakeSongClassifier(), threshold=0.5)
    audio = Audio(np.arange(17, dtype=np.float32), 8)

    finding = stage.run(audio)[0]

    assert stage.clip_s == 1.0
    assert finding.score == pytest.approx(0.5)
    assert finding.flagged
    assert finding.detail["logits"] == [-2.0, 0.0, 2.0]
    assert len(finding.detail["per_chunk"]) == 3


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
