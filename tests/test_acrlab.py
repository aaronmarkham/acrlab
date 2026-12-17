import numpy as np
import pytest

from acrlab import FingerprintIndex, Pipeline
from acrlab.audio import crop
from acrlab.degrade import noise, speed
from acrlab.metrics import eer, recall_at_fpr
from acrlab.stages import FingerprintStage
from acrlab.synth import make_track


def build_index(n=5):
    index = FingerprintIndex()
    tracks = {f"t{i}": make_track(i, duration_s=20) for i in range(n)}
    for track_id, audio in tracks.items():
        index.add(track_id, audio)
    return index, tracks


def test_identifies_noisy_crop_and_offset():
    index, tracks = build_index()
    query = noise(10)(crop(tracks["t3"], 7.0, 5.0))
    best = index.query(query)[0]
    assert best.track_id == "t3"
    assert abs(best.offset_s - 7.0) < 0.1


def test_unknown_track_scores_far_below_known():
    index, tracks = build_index()
    known = index.query(crop(tracks["t1"], 3.0, 5.0))[0].score
    unknown = index.query(crop(make_track(999, duration_s=20), 3.0, 5.0))
    assert not unknown or unknown[0].score < known / 5


def test_speed_change_breaks_exact_matching():
    index, tracks = build_index()
    clean = index.query(crop(tracks["t2"], 5.0, 5.0))[0].score
    fast = index.query(speed(1.10)(crop(tracks["t2"], 5.0, 5.0)))
    assert not fast or fast[0].score < clean / 5


def test_metrics():
    pos, neg = np.array([5.0, 6, 7, 8]), np.array([1.0, 2, 3, 4])
    assert eer(pos, neg) == 0.0
    assert recall_at_fpr(pos, neg, 0.01) == 1.0
    assert 0.4 <= eer(np.array([1.0, 2, 3, 4]), np.array([1.0, 2, 3, 4])) <= 0.6


def test_metrics_reject_empty_scores():
    with pytest.raises(ValueError, match="positive scores are empty"):
        eer(np.array([]), np.array([1.0]))
    with pytest.raises(ValueError, match="negative scores are empty"):
        recall_at_fpr(np.array([1.0]), np.array([]))


def test_pipeline_reports_stage_errors():
    class Broken:
        name = "broken"

        def run(self, audio):
            raise RuntimeError("no weights")

    index, tracks = build_index(2)
    findings = Pipeline([FingerprintStage(index), Broken()]).run(crop(tracks["t0"], 2.0, 5.0))
    assert findings[0].label == "t0" and findings[0].flagged
    assert findings[-1].label == "error"
