from acrlab import EmbeddingIndex, FingerprintIndex, spectral_embedder
from acrlab.audio import crop
from acrlab.degrade import identity, noise, pitch
from acrlab.evaluate import evaluate_fingerprinter
from acrlab.synth import make_track


def build(n=6):
    index = EmbeddingIndex(spectral_embedder(), hop_s=0.125, query_stride=4)
    tracks = {f"t{i}": make_track(i, duration_s=20) for i in range(n)}
    for track_id, audio in tracks.items():
        index.add(track_id, audio)
    return index, tracks


def test_identifies_noisy_crop_and_offset():
    index, tracks = build()
    best = index.query(noise(10)(crop(tracks["t4"], 6.3, 5.0)))[0]
    assert best.track_id == "t4"
    assert abs(best.offset_s - 6.3) <= 0.125
    assert 0 < best.score <= 1.0


def test_unknown_track_scores_below_known():
    index, tracks = build()
    known = index.query(crop(tracks["t1"], 3.0, 5.0))[0].score
    unknown = index.query(crop(make_track(999, duration_s=20), 3.0, 5.0))[0].score
    assert unknown < 0.8 * known


def test_empty_and_short_inputs():
    index = EmbeddingIndex(spectral_embedder())
    track = make_track(0, duration_s=5)
    assert index.query(track) == []
    index.add("t0", track)
    assert index.query(crop(track, 0, 0.5)) == []


def test_same_harness_scores_both_matchers():
    emb, tracks = build()
    lm = FingerprintIndex()
    for track_id, audio in tracks.items():
        lm.add(track_id, audio)
    distractors = [make_track(500 + i, duration_s=20) for i in range(6)]
    suite = {"clean": identity, "pitch +1 st": pitch(1.0)}
    emb_rows = evaluate_fingerprinter(emb, tracks, distractors, suite)
    lm_rows = evaluate_fingerprinter(lm, tracks, distractors, suite)
    assert emb_rows[0].top1 == lm_rows[0].top1 == 1.0
    assert emb_rows[1].top1 > lm_rows[1].top1
