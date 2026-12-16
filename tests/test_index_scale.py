"""The vectorised index must behave exactly like the original loop version,
which is kept here as the reference implementation."""
import threading
from collections import Counter

import numpy as np
import pytest

from acrlab import FingerprintIndex, LandmarkFingerprinter, Match
from acrlab.audio import crop
from acrlab.degrade import lowpass, noise, speed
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


def reference_query(fp, tracks, query, top_k):
    """The original dict-and-Counter query, ported line for line."""
    names, postings = list(tracks), {}
    for tid, audio in enumerate(tracks.values()):
        for h, t in zip(*map(np.ndarray.tolist, reference_hashes(fp, audio))):
            postings.setdefault(h, []).append((tid, t))
    hashes, frames = map(np.ndarray.tolist, reference_hashes(fp, query))
    votes = Counter()
    for h, t in zip(hashes, frames):
        for tid, ref_t in postings.get(h, ()):
            votes[(tid, ref_t - t)] += 1
    best = {}
    for (tid, offset), count in votes.items():
        if count > best.get(tid, (0, 0))[0]:
            best[tid] = (count, offset)
    ranked = sorted(best.items(), key=lambda kv: -kv[1][0])[:top_k]
    return [
        Match(names[tid], float(count), offset * fp.frame_s, count / len(hashes))
        for tid, (count, offset) in ranked
    ]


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


def queries_for(tracks):
    return [
        noise(5)(crop(tracks["t2"], 4.0, 5.0)),
        speed(1.03)(crop(tracks["t4"], 2.0, 5.0)),
        lowpass(2000)(crop(tracks["t0"], 6.0, 5.0)),
        crop(make_track(77, duration_s=15), 3.0, 5.0),
    ]


def test_query_matches_reference_ranking_scores_and_offsets():
    index = FingerprintIndex()
    tracks = {f"t{i}": make_track(i, duration_s=15) for i in range(6)}
    for tid, audio in tracks.items():
        index.add(tid, audio)
    for query in queries_for(tracks):
        for top_k in (1, len(tracks)):
            assert index.query(query, top_k) == reference_query(index.fp, tracks, query, top_k)


def test_interleaved_adds_give_the_same_results_as_batch():
    tracks = {f"t{i}": make_track(i, duration_s=15) for i in range(6)}
    batch, interleaved = FingerprintIndex(), FingerprintIndex()
    probe = crop(tracks["t0"], 1.0, 3.0)
    for tid, audio in tracks.items():
        batch.add(tid, audio)
        interleaved.add(tid, audio)
        interleaved.query(probe)  # forces a merge after every add
    for query in queries_for(tracks):
        assert interleaved.query(query, len(tracks)) == batch.query(query, len(tracks))


def test_concurrent_adds_and_queries():
    tracks = {f"t{i}": make_track(i, duration_s=10) for i in range(8)}
    index = FingerprintIndex()
    index.add("t0", tracks["t0"])
    probe = crop(tracks["t0"], 2.0, 4.0)
    expected = index.query(probe)[0].score
    failures = []

    def reader():
        for _ in range(20):
            best = index.query(probe)[0]
            if (best.track_id, best.score) != ("t0", expected):
                failures.append(best)

    def writer():
        for tid in list(tracks)[1:]:
            index.add(tid, tracks[tid])

    threads = [threading.Thread(target=reader) for _ in range(3)] + [threading.Thread(target=writer)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert not failures
    assert len(index) == 8
    assert index.query(crop(tracks["t7"], 2.0, 4.0))[0].track_id == "t7"


def test_flat_signals_produce_no_hashes():
    fp = LandmarkFingerprinter()
    dc = Audio(np.full(16000, 0.5, dtype=np.float32), 8000)
    assert len(fp.hashes(dc)[0]) == 0


def test_hash_field_limits_are_enforced():
    LandmarkFingerprinter(dt_max=63, df_max=31)
    for bad in ({"dt_max": 64}, {"dt_max": 0}, {"df_max": 32}, {"df_max": -1}):
        with pytest.raises(ValueError):
            LandmarkFingerprinter(**bad)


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


@pytest.mark.parametrize("name", ["catalog.npz", "catalog.idx", "catalog"])
def test_save_and_load_agree_on_the_file_name(tmp_path, name):
    index = FingerprintIndex()
    track = make_track(5, duration_s=10)
    index.add("t5", track)
    written = index.save(tmp_path / name)
    assert written.exists() and written.suffix == ".npz"
    loaded = FingerprintIndex.load(tmp_path / name)
    assert loaded.query(crop(track, 2.0, 4.0)) == index.query(crop(track, 2.0, 4.0))


def test_empty_index_round_trips(tmp_path):
    FingerprintIndex().save(tmp_path / "empty")
    loaded = FingerprintIndex.load(tmp_path / "empty")
    assert len(loaded) == 0 and loaded.query(make_track(1, duration_s=5)) == []


def test_save_reads_track_names_under_the_lock(tmp_path):
    """Names and arrays must come from one locked moment, or an add landing
    in between is saved by name with none of its hashes."""
    index = FingerprintIndex()
    index.add("a", make_track(1, duration_s=8))
    lock = index._lock

    class Guarded(list):
        reads_while_unlocked = 0

        def __iter__(self):
            type(self).reads_while_unlocked += not lock.locked()
            return super().__iter__()

    index._tracks = Guarded(index._tracks)
    index.save(tmp_path / "guarded")
    assert Guarded.reads_while_unlocked == 0


def test_saves_during_concurrent_adds_are_self_consistent(tmp_path):
    tracks = [make_track(i, duration_s=6) for i in range(12)]
    index = FingerprintIndex()
    index.add("t0", tracks[0])
    saved = []

    def writer():
        for i, audio in enumerate(tracks[1:], start=1):
            index.add(f"t{i}", audio)

    thread = threading.Thread(target=writer)
    thread.start()
    while thread.is_alive():
        saved.append(index.save(tmp_path / f"snap{len(saved)}"))
    thread.join()
    saved.append(index.save(tmp_path / "final"))
    for path in saved:
        loaded = FingerprintIndex.load(path)
        tids_with_hashes = set(np.unique(loaded._arrays[1]).tolist())
        assert tids_with_hashes == set(range(len(loaded)))  # every named track has hashes
    assert len(FingerprintIndex.load(saved[-1])) == 12
