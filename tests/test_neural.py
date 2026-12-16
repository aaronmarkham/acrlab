"""LAION neural fingerprint adapter.

The happy path runs the real model on real audio and skips when the pinned
weights are not already on disk (tests never download 321 MB). Stand-ins are
used only for the failure cases: wrong geometry and a corrupt weights file.
"""
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchaudio")

from acrlab import neural
from acrlab.audio import crop, load
from acrlab.degrade import noise, speed

REAL = sorted(Path(__file__).resolve().parents[1].joinpath("data", "quick_samples").glob("*.flac"))


def _weights_or_skip() -> Path:
    path = neural.default_weights_path()
    if not path.exists():
        pytest.skip(f"LAION weights not present at {path}; run neural.fetch_laion_weights() first")
    return path


class Identity(torch.nn.Module):
    def forward(self, x):
        return torch.nn.functional.normalize(x[:, :128], dim=-1)


def test_embedder_rejects_wrong_geometry():
    embed = neural.laion_embedder(model=Identity())
    with pytest.raises(ValueError, match="16000"):
        embed(np.zeros((2, 8000), dtype=np.float32), 16000)
    with pytest.raises(ValueError, match="16000 Hz"):
        embed(np.zeros((2, 16000), dtype=np.float32), 8000)


def test_embedder_batches_and_returns_unit_vectors():
    embed = neural.laion_embedder(model=Identity(), batch_size=3)
    out = embed(np.random.default_rng(0).normal(size=(7, 16000)).astype(np.float32), 16000)
    assert out.shape == (7, 128)
    np.testing.assert_allclose(np.linalg.norm(out, axis=1), 1.0, rtol=1e-5)


def test_corrupt_weights_are_refused(tmp_path):
    bad = tmp_path / "model.pt"
    bad.write_bytes(b"not the checkpoint")
    with pytest.raises(ValueError, match="SHA-256"):
        neural.fetch_laion_weights(bad)


@pytest.fixture(scope="module")
def real_index():
    weights = _weights_or_skip()
    if len(REAL) < 4:
        pytest.skip("needs data/quick_samples")
    index = neural.laion_index(weights)
    tracks = {p.stem: load(p) for p in REAL[:3]}
    for track_id, audio in tracks.items():
        index.add(track_id, audio)
    return index, tracks


def test_real_model_identifies_degraded_real_recordings(real_index):
    index, tracks = real_index
    for track_id, audio in tracks.items():
        for degrade in (lambda a: a, noise(10), speed(1.02)):
            match = index.query(degrade(crop(audio, 8.0, 5.0)), top_k=1)[0]
            assert match.track_id == track_id
            assert abs(match.offset_s - 8.0) <= 0.5


def test_real_model_scores_unindexed_recording_below_indexed_ones(real_index):
    index, tracks = real_index
    unindexed = index.query(crop(load(REAL[3]), 8.0, 5.0), top_k=1)[0].score
    indexed = min(index.query(crop(a, 8.0, 5.0), top_k=1)[0].score for a in tracks.values())
    assert unindexed < indexed - 0.2


def test_explicit_weights_path_is_checksummed(tmp_path):
    """A loadable checkpoint with the right config but other weights is refused."""
    from acrlab._laion_model import Fingerprinter

    fake = tmp_path / "model.pt"
    torch.save({"cfg": {"arch": "FPTransformer", "stem": "patch", "block": "fused",
                        "d": 64, "layers": 1, "heads": 4, "ffn": 2, "dim_out": 128},
                "model": Fingerprinter(64, 1, 4, 2, 128).state_dict()}, fake)
    with pytest.raises(ValueError, match="SHA-256"):
        neural.load_laion_fingerprinter(fake)
    with pytest.raises(ValueError, match="SHA-256"):
        neural.laion_index(fake)
    assert neural.load_laion_fingerprinter(fake, verify=False) is not None


def test_interrupted_download_leaves_no_partial_file(tmp_path, monkeypatch):
    class Dropping:
        def __enter__(self):
            return self
        def __exit__(self, *exc):
            return False
        def read(self, _n):
            raise ConnectionResetError("dropped")

    monkeypatch.setattr(neural.urllib.request, "urlopen", lambda *a, **k: Dropping())
    target = tmp_path / "cache" / "model.pt"
    with pytest.raises(ConnectionResetError):
        neural.fetch_laion_weights(target)
    assert list(target.parent.iterdir()) == []
