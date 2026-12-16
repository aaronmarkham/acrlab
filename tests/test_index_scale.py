"""The vectorised index must behave exactly like the original loop version,
which is kept here as the reference implementation."""
from collections import Counter

import numpy as np

from acrlab import FingerprintIndex, LandmarkFingerprinter
from acrlab.audio import crop
from acrlab.degrade import noise, speed
from acrlab.synth import make_track
from acrlab.types import Audio


def reference_hashes(fp, audio):
    t, f = fp.peaks(audio)
    out_h, out_t = [], []
    for i in range(len(t)):
        paired = 0
        for j in range(i + 1, len(t)):
            dt = t[j] - t[i]
            if dt > fp.dt_max:
                break
            df = f[j] - f[i]
            if dt < 1 or abs(df) > fp.df_max:
                continue
            out_h.append((int(f[i]) << 12) | (int(df + fp.df_max) << 6) | int(dt))
            out_t.append(int(t[i]))
            paired += 1
            if paired == fp.fan_out:
                break
    return np.asarray(out_h, dtype=np.int64), np.asarray(out_t, dtype=np.int64)


def reference_scores(fp, tracks, query):
    """Best aligned-hash count per track, by brute force."""
    postings = {}
    for tid, audio in tracks.items():
        for h, t in zip(*map(np.ndarray.tolist, reference_hashes(fp, audio))):
            postings.setdefault(h, []).append((tid, t))
    votes = Counter()
    for h, t in zip(*map(np.ndarray.tolist, reference_hashes(fp, query))):
        for tid, ref_t in postings.get(h, ()):
            votes[(tid, ref_t - t)] += 1
    best = {}
    for (tid, _), count in votes.items():
        best[tid] = max(best.get(tid, 0), count)
    return best


def test_hashes_match_reference_exactly():
    fp = LandmarkFingerprinter()
    for seed in range(4):
        audio = make_track(seed, duration_s=12)
        h, t = fp.hashes(audio)
        ref_h, ref_t = reference_hashes(fp, audio)
        assert len(h) > 100
        np.testing.assert_array_equal(h, ref_h)
        np.testing.assert_array_equal(t, ref_t)


def test_hashes_of_silence_and_tiny_input():
    fp = LandmarkFingerprinter()
    assert len(fp.hashes(Audio(np.zeros(100, dtype=np.float32), 8000))[0]) == 0
    assert len(fp.hashes(Audio(np.zeros(16000, dtype=np.float32), 8000))[0]) == 0


def test_query_scores_match_reference():
    index = FingerprintIndex()
    tracks = {f"t{i}": make_track(i, duration_s=15) for i in range(6)}
    for tid, audio in tracks.items():
        index.add(tid, audio)
    for query in (
        noise(5)(crop(tracks["t2"], 4.0, 5.0)),
        speed(1.03)(crop(tracks["t4"], 2.0, 5.0)),
        crop(make_track(77, duration_s=15), 3.0, 5.0),
    ):
        expected = reference_scores(index.fp, tracks, query)
        got = {m.track_id: m.score for m in index.query(query, top_k=len(tracks))}
        assert got == expected


def test_tracks_added_after_a_query_are_searchable():
    index = FingerprintIndex()
    a, b = make_track(1, duration_s=15), make_track(2, duration_s=15)
    index.add("a", a)
    assert index.query(crop(a, 3.0, 5.0))[0].track_id == "a"
    index.add("b", b)
    assert index.query(crop(b, 3.0, 5.0))[0].track_id == "b"
    assert index.query(crop(a, 3.0, 5.0))[0].track_id == "a"


def test_save_and_load_round_trip(tmp_path):
    index = FingerprintIndex(LandmarkFingerprinter(fan_out=3))
    tracks = {f"t{i}": make_track(i, duration_s=15) for i in range(3)}
    for tid, audio in tracks.items():
        index.add(tid, audio)
    path = tmp_path / "catalog.npz"
    index.save(path)
    loaded = FingerprintIndex.load(path)
    assert len(loaded) == 3 and loaded.n_hashes == index.n_hashes
    assert loaded.fp.fan_out == 3
    query = noise(10)(crop(tracks["t1"], 5.0, 5.0))
    assert loaded.query(query) == index.query(query)
