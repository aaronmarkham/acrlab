"""Version identification. No model weights: the embedder is the chroma
baseline, and covers are synthetic (new key, tempo and instrument)."""
import numpy as np
import pytest
import soundfile as sf

from acrlab import FingerprintIndex, VersionIndex, VersionStage
from acrlab.cli import main
from acrlab.degrade import identity, noise, pitch, tempo, version_suite
from acrlab.metrics import mean_average_precision, mean_rank_of_first_match
from acrlab.synth import make_cover, make_song, render
from acrlab.types import Audio
from acrlab.versionid import (
    chroma,
    chroma_2dftm_embedder,
    evaluate_versions,
    format_version_table,
    load_work_folders,
    similarity_matrix,
)


@pytest.fixture(scope="module")
def catalog():
    tracks, works = [], []
    for work in range(8):
        song = make_song(work)
        tracks += [render(song), make_cover(song, 100 * work), make_cover(song, 100 * work + 1)]
        works += [f"work{work}"] * 3
    return tracks, works


# --- synthesiser -----------------------------------------------------------

def test_songs_are_deterministic_and_covers_differ_in_key_and_tempo():
    song = make_song(3)
    assert make_song(3) == song and make_song(4) != song
    original, cover = render(song), make_cover(song, 1)
    np.testing.assert_array_equal(render(song).samples, original.samples)
    assert abs(cover.duration - original.duration) > 0.5          # tempo moved
    assert not np.allclose(chroma(original).mean(axis=1), chroma(cover).mean(axis=1), atol=0.05)


# --- chroma and embedding --------------------------------------------------

def test_chroma_finds_the_pitch_class():
    t = np.arange(4 * 8000) / 8000
    a440 = Audio(np.sin(2 * np.pi * 440 * t).astype(np.float32), 8000)
    profile = chroma(a440).mean(axis=1)
    assert profile.argmax() == 9 and profile[9] > 0.9             # A is pitch class 9


def test_chroma_ignores_broadband_noise():
    song = render(make_song(1))
    clean, noisy = chroma(song), chroma(noise(10)(song))
    frames = min(clean.shape[1], noisy.shape[1])
    cosine = (clean[:, :frames] * noisy[:, :frames]).sum(axis=0)
    assert np.median(cosine) > 0.9


def test_embedding_is_key_invariant():
    """Transposing by whole semitones only rotates the chroma rows."""
    song = make_song(2)
    embed = chroma_2dftm_embedder(scales=(1.0,))
    unit = lambda v: v[0] / np.linalg.norm(v[0])  # noqa: E731
    base = unit(embed(render(song)))
    for semitones in (1, 5, -4):
        assert base @ unit(embed(render(song, transpose=semitones))) > 0.97
    assert base @ unit(embed(render(make_song(9)))) < 0.9


def test_several_time_scales_absorb_a_tempo_change():
    song = make_song(5)
    slow, fast = render(song, bpm=100), render(song, bpm=125)
    one, many = VersionIndex(chroma_2dftm_embedder(scales=(1.0,))), VersionIndex()
    one.add("slow", slow)
    many.add("slow", slow)
    assert many.query(fast)[0].score > one.query(fast)[0].score
    assert many.add("again", slow) == 5                          # one vector per scale


def test_short_and_silent_audio_embed_without_error():
    embed = chroma_2dftm_embedder()
    assert embed(Audio(np.zeros(100, dtype=np.float32), 8000)).shape == (5, 12 * 64)
    assert np.isfinite(embed(Audio(np.zeros(16000, dtype=np.float32), 8000))).all()


# --- index and stage -------------------------------------------------------

def test_index_finds_a_cover_that_fingerprinting_cannot(catalog):
    tracks, works = catalog
    originals = {works[i]: tracks[i] for i in range(0, len(tracks), 3)}
    versions, landmark = VersionIndex(), FingerprintIndex()
    for work, audio in originals.items():
        versions.add(work, audio)
        landmark.add(work, audio)
    cover = tracks[3 * 4 + 1]                                     # a cover of work4
    best = versions.query(cover)[0]
    assert best.track_id == "work4" and (best.offset_s, best.coverage) == (0.0, 1.0)
    assert [m.track_id for m in versions.query(cover, top_k=3)][0] == "work4"
    exact = landmark.query(tracks[3 * 4])[0]
    found = landmark.query(cover)
    assert exact.track_id == "work4"
    assert not found or found[0].score < exact.score / 20         # no shared audio


def test_empty_index_and_model_style_embedder():
    assert VersionIndex().query(render(make_song(0))) == []
    index = VersionIndex(lambda audio: np.array([1.0, 0.0]))       # one 1-D vector per track
    assert index.add("a", render(make_song(0))) == 1
    assert index.query(render(make_song(1)))[0].score == pytest.approx(1.0)


def test_stage_flags_only_with_a_threshold(catalog):
    tracks, works = catalog
    index = VersionIndex()
    for i in range(0, len(tracks), 3):
        index.add(works[i], tracks[i])
    cover = tracks[3 * 2 + 1]
    uncalibrated = VersionStage(index).run(cover)
    assert uncalibrated[0].label == "work2" and not any(f.flagged for f in uncalibrated)
    assert uncalibrated[0].detail["calibrated"] is False
    findings = VersionStage(index, threshold=uncalibrated[1].score).run(cover)
    assert [f.flagged for f in findings] == [True, False, False]


# --- retrieval metrics -----------------------------------------------------

def test_map_and_mr1_on_a_known_ranking():
    groups = np.array([0, 0, 1, 1, 2])
    perfect = (groups[:, None] == groups[None, :]).astype(float)
    assert mean_average_precision(perfect, groups) == 1.0
    assert mean_rank_of_first_match(perfect, groups) == 1.0
    # Query 0 ranks its one right answer (item 1) third: AP = 1/3.
    sims = perfect.copy()
    sims[0] = [0, 0.1, 0.9, 0.8, 0.0]
    assert mean_average_precision(sims, groups) == pytest.approx((1 / 3 + 3) / 4)
    assert mean_rank_of_first_match(sims, groups) == pytest.approx((3 + 3) / 4)


def test_ties_are_not_resolved_by_dataset_order():
    """All-equal scores must look like chance, not like a perfect or
    worst-case ranking, even though versions sit next to each other."""
    groups = np.repeat(np.arange(20), 2)
    tied = np.zeros((40, 40))
    scores = [mean_average_precision(tied, groups, seed=s) for s in range(20)]
    assert 0.05 < np.mean(scores) < 0.2
    assert mean_average_precision(tied, groups, seed=1) == mean_average_precision(tied, groups, seed=1)


def test_metric_input_checks():
    with pytest.raises(ValueError, match="square"):
        mean_average_precision(np.zeros((2, 3)), np.array([0, 0]))
    with pytest.raises(ValueError, match="no query"):
        mean_average_precision(np.zeros((3, 3)), np.array([0, 1, 2]))
    with pytest.raises(ValueError, match="NaN"):
        mean_rank_of_first_match(np.full((2, 2), np.nan), np.array([0, 0]))


# --- evaluation ------------------------------------------------------------

SUITE = {"clean": identity, "pitch +1 st": pitch(1.0), "tempo +10%": tempo(1.10)}


def test_version_id_beats_fingerprinting_on_covers(catalog):
    tracks, works = catalog
    chroma_rows = evaluate_versions(VersionIndex(), tracks, works, SUITE)
    landmark_rows = evaluate_versions(FingerprintIndex(), tracks, works, {"clean": identity})
    assert [r.degradation for r in chroma_rows] == list(SUITE)
    assert (chroma_rows[0].n_tracks, chroma_rows[0].n_queries) == (24, 24)
    assert all(r.map > 0.8 and r.mr1 < 2 for r in chroma_rows)     # key and tempo edits included
    assert landmark_rows[0].map < 0.4 < chroma_rows[0].map
    assert chroma_rows[0].eer < 0.2 < landmark_rows[0].eer
    table = format_version_table(chroma_rows)
    assert table.splitlines()[0].startswith("| degradation | MAP | MR1")
    assert len(table.splitlines()) == 2 + len(SUITE)


def test_similarity_matrix_fills_missing_references_with_zero():
    class OnlyFirst:
        def query(self, audio, top_k=5):
            from acrlab import Match
            return [Match("0", 0.7, 0.0, 1.0)]

    sims = similarity_matrix(OnlyFirst(), [None, None], ["0", "1"])
    np.testing.assert_array_equal(sims, [[0.7, 0.0], [0.7, 0.0]])


def test_evaluate_versions_input_checks(catalog):
    tracks, works = catalog
    used = VersionIndex()
    used.add("x", tracks[0])
    with pytest.raises(ValueError, match="empty index"):
        evaluate_versions(used, tracks, works, SUITE)
    with pytest.raises(ValueError, match="differ in length"):
        evaluate_versions(VersionIndex(), tracks, works[:-1], SUITE)
    with pytest.raises(ValueError, match="two versions"):
        evaluate_versions(VersionIndex(), tracks[:2], ["a", "b"], SUITE)


def test_version_suite_has_the_rows_that_break_fingerprinting():
    assert {"clean", "pitch +1 st", "tempo +10%", "speed +10%"} <= set(version_suite())


# --- datasets and CLI ------------------------------------------------------

def write_folders(root):
    for work in range(3):
        song = make_song(work)
        folder = root / f"Song_{work}"
        folder.mkdir(parents=True)
        for k, audio in enumerate([render(song), make_cover(song, 10 * work)]):
            sf.write(folder / f"artist{k}.wav", audio.samples, audio.sr)
    (root / "Song_0" / "broken.mp3").write_bytes(b"not audio")
    (root / "Song_0" / "notes.txt").write_text("ignored")
    (root / "README").write_text("ignored")


def test_load_work_folders(tmp_path):
    write_folders(tmp_path)
    tracks, works, unreadable = load_work_folders(tmp_path)
    assert works == ["Song_0"] * 2 + ["Song_1"] * 2 + ["Song_2"] * 2 and len(tracks) == 6
    assert [p.name for p, _ in unreadable] == ["broken.mp3"]
    assert len(load_work_folders(tmp_path, limit_works=2)[0]) == 4
    with pytest.raises(ValueError, match="not a directory"):
        load_work_folders(tmp_path / "missing")


def test_cli_on_folders_and_synthetic(tmp_path, capsys):
    write_folders(tmp_path)
    main(["eval-versions", str(tmp_path)])
    out, err = capsys.readouterr()
    assert "6 tracks, 3 works" in out and "| clean |" in out and "broken.mp3" in err
    main(["eval-versions", "--works", "3", "--versions", "2"])
    assert "synthetic: 6 tracks, 3 works" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main(["eval-versions", "--versions", "1"])
