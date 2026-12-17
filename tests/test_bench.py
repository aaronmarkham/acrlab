"""Detector scoreboard. Model-backed detectors are replaced by stand-ins
with known behaviour; the weights-free matchers run for real."""
import json

import numpy as np
import pytest

from acrlab import bench, cli
from acrlab.bench import (
    DETECTORS,
    Detector,
    bench_set,
    bench_track,
    format_bench,
    format_set,
    load_folder,
    select_detectors,
)
from acrlab.chain import parse_chain
from acrlab.playback import write_wav
from acrlab.synth import make_song, make_track, render
from acrlab.types import Audio, Finding


@pytest.fixture(scope="module")
def track():
    return make_track(1, duration_s=20.0)


@pytest.fixture(scope="module")
def background():
    return {f"bg{i}": make_track(50 + i, duration_s=20.0) for i in range(4)}


class LevelStage:
    """Stand-in scoring stage: the 'detector' fires on loud audio."""

    name = "level"

    def __init__(self, threshold=0.05, calibrated=True):
        self.threshold, self.calibrated = threshold, calibrated

    def run(self, audio):
        score = float(np.sqrt(np.mean(audio.samples**2)))
        flagged = self.calibrated and score > self.threshold
        return [Finding(self.name, "loud", score, flagged, {"calibrated": self.calibrated})]


def stage_detector(name="level", **options):
    return Detector(name, "score", lambda: LevelStage(**options), "stand-in")


def by_name(result):
    return {row.detector: row for row in result.rows}


# --- selection ---------------------------------------------------------------

def test_default_detectors_need_no_weights():
    assert [d.name for d in select_detectors()] == ["landmark", "spectral", "chroma"]
    assert select_detectors("default") == select_detectors(None)
    assert {d.name for d in select_detectors("all")} == set(DETECTORS)
    assert [d.name for d in select_detectors("chroma, landmark")] == ["chroma", "landmark"]
    for bad in ("nope", "landmark,nope", ""):
        with pytest.raises(ValueError, match="choose from"):
            select_detectors(bad)


# --- one track ---------------------------------------------------------------

def test_harmless_transformation_is_still_detected(track, background):
    result = bench_track(track, parse_chain("gain=-6"), background=background,
                         start_s=4, duration_s=8, track_name="t.wav")
    rows = by_name(result)
    assert set(rows) == {"landmark", "spectral", "chroma"}
    assert all(r.detected_clean and r.detected and not r.evaded for r in result.rows)
    assert rows["landmark"].retained == pytest.approx(1.0, abs=0.05)
    assert "top match" in rows["landmark"].note
    assert (result.track, result.transformation, result.n_background) == ("t.wav", "gain=-6", 4)
    assert (result.start_s, result.duration_s) == (4, pytest.approx(8.0))
    assert "Evades 0 of 3" in format_bench(result)


def test_pitch_and_tempo_evade_the_fingerprint_but_not_version_id():
    tune = render(make_song(1))                            # melodic, so version ID has something to hold
    others = {f"bg{i}": render(make_song(50 + i)) for i in range(4)}
    result = bench_track(tune, parse_chain("pitch=1,tempo=1.08"), background=others,
                         start_s=4, duration_s=8)
    rows = by_name(result)
    assert rows["landmark"].evaded and rows["landmark"].retained < 0.1
    assert rows["chroma"].detected and rows["chroma"].transformed > rows["chroma"].floor
    text = format_bench(result)
    assert "EVADED" in text and "landmark" in text.splitlines()[-1]


def test_rank_floor_and_notes(track, background):
    target_clip = track.samples[:2000]

    class Scripted:
        """A matcher that answers the target's queries with one ranking and
        every unrelated query with another."""

        def __init__(self, for_target, for_others):
            self.for_target, self.for_others = for_target, for_others

        def add(self, track_id, audio):
            return 1

        def query(self, audio, top_k=5):
            from acrlab import Match
            is_target = abs(np.corrcoef(audio.samples[:2000], target_clip)[0, 1]) > 0.99
            ranking = self.for_target if is_target else self.for_others
            return [Match(track_id, score, 0.0, 1.0) for track_id, score in ranking]

    def run(for_target, for_others=(("bg:bg0", 9.0),)):
        detector = Detector("s", "identify", lambda: Scripted(for_target, for_others), "scripted")
        return bench_track(track, parse_chain("gain=-1"), detectors=[detector],
                           background=background, duration_s=5).rows[0]

    top = run([(bench.TARGET, 8.0), ("bg:bg0", 2.0)])
    assert top.detected and top.floor == 0.0 and top.note == "top match, 4.0x the runner-up"
    alone = run([(bench.TARGET, 8.0)])
    assert alone.detected and alone.note == "top match, nothing else scored"
    second = run([("bg:bg0", 9.0), (bench.TARGET, 3.0)])
    assert not second.detected and second.transformed == 3.0 and "ranked 2 of 5" in second.note
    absent = run([("bg:bg0", 9.0)])
    assert not absent.detected and absent.transformed == 0.0 and "not among" in absent.note
    assert absent.retained is None                        # clean score was 0: no ratio

    # Ranked first, but unrelated audio scores the original just as high: not a detection.
    lucky = run([(bench.TARGET, 3.0), ("bg:bg0", 2.0)], for_others=[("bg:bg0", 9.0), (bench.TARGET, 3.0)])
    assert lucky.floor == 3.0 and not lucky.detected and not lucky.detected_clean
    assert "no stronger than unrelated audio (3 vs floor 3)" in lucky.note
    clear = run([(bench.TARGET, 3.1), ("bg:bg0", 2.0)], for_others=[("bg:bg0", 9.0), (bench.TARGET, 3.0)])
    assert clear.detected


def test_a_collapsed_score_is_not_a_detection(track, background):
    """The case that motivated the floor. After pitch and tempo change the
    landmark matcher keeps under 1% of its score. With five candidates it
    can still rank the original first by a hash or two, which is luck."""
    row = bench_track(track, parse_chain("pitch=2,tempo=1.15"), background=background,
                      start_s=4, duration_s=8, detectors=select_detectors("landmark")).rows[0]
    assert row.clean > 100 and row.retained < 0.02
    assert row.floor >= 2 and row.transformed <= row.floor
    assert row.evaded


def test_floor_uses_many_unrelated_clips(background):
    clips = bench._null_windows(background, 8.0)
    assert len(clips) == 32 and all(c.duration == pytest.approx(8.0) for c in clips)
    short = {"a": make_track(1, duration_s=5.0)}
    assert len(bench._null_windows(short, 8.0)) == 1       # shorter than the clip: used once, whole
    assert bench._null_windows({}, 8.0) == []


def test_scoring_stage_verdicts(track, background):
    quiet = parse_chain("gain=-40")
    flagged = bench_track(track, quiet, detectors=[stage_detector()], background=background).rows[0]
    assert flagged.kind == "score" and flagged.detected_clean and not flagged.detected
    assert flagged.evaded and flagged.note == "no longer flagged"
    assert flagged.retained == pytest.approx(0.01, rel=0.05)

    still = bench_track(track, parse_chain("gain=-1"), detectors=[stage_detector()],
                        background=background).rows[0]
    assert still.detected and still.note == "still flagged"

    never = bench_track(track, quiet, detectors=[stage_detector(threshold=5.0)],
                        background=background).rows[0]
    assert never.detected_clean is False and not never.evaded
    assert "nothing to evade" in never.note

    uncalibrated = bench_track(track, quiet, detectors=[stage_detector(calibrated=False)],
                               background=background).rows[0]
    assert uncalibrated.detected is None and uncalibrated.detected_clean is None
    assert uncalibrated.note == "no threshold set: scores only" and uncalibrated.clean > 0


def test_a_copy_of_the_track_in_the_background_is_left_out(track, background):
    """Benching your own variant of a recording that is also in the
    background: left in, the copy is the runner-up and sets the floor."""
    variant = parse_chain("gain=-3,noise=40")(track)          # a re-levelled, slightly noisy copy
    crowded = {**background, "the-original": variant}
    chain = parse_chain("noise=20")

    kept = bench_track(track, chain, background=crowded, start_s=4, duration_s=8,
                       detectors=select_detectors("landmark"), drop_duplicates=False)
    row = kept.rows[0]
    assert row.floor > 0.3 * row.clean and not row.detected       # measured against the copy
    assert kept.dropped_background == [] and kept.n_background == 5

    result = bench_track(track, chain, background=crowded, start_s=4, duration_s=8,
                         detectors=select_detectors("landmark"))
    assert [name for name, _, _ in result.dropped_background] == ["the-original"]
    name, score, own = result.dropped_background[0]
    assert score >= 0.5 * own and result.n_background == 4
    assert result.rows[0].detected and result.rows[0].floor < 0.05 * result.rows[0].clean
    assert "left out of the background: the-original" in format_bench(result)
    assert "the-original" in crowded                               # the caller's dict is untouched

    clean = bench_track(track, chain, background=background, start_s=4, duration_s=8,
                        detectors=select_detectors("landmark"))
    assert clean.dropped_background == [] and clean.rows[0].floor == result.rows[0].floor

    only_copy = bench_track(track, chain, background={"copy": track}, duration_s=8,
                            detectors=select_detectors("landmark"))
    assert only_copy.n_background == 0 and "nothing is left to rank against" in format_bench(only_copy)
    assert bench.near_duplicates(track, crop_first(track), {}) == []


def crop_first(audio):
    from acrlab.audio import crop
    return crop(audio, 0.0, 5.0)


def test_unavailable_detectors_are_skipped_with_a_reason(track, background):
    def missing():
        raise ModuleNotFoundError("No module named 'audioseal'")

    detectors = [Detector("needs_weights", "score", missing, "x"), *select_detectors("landmark")]
    result = bench_track(track, parse_chain("gain=-1"), detectors=detectors, background=background)
    assert [r.detector for r in result.rows] == ["landmark"]
    assert result.skipped == [("needs_weights", "ModuleNotFoundError: No module named 'audioseal'")]
    assert "skipped needs_weights" in format_bench(result)


def test_model_detectors_skip_cleanly_when_not_installed(track, background, monkeypatch):
    """Whatever is missing in this environment must not break the scoreboard."""
    monkeypatch.delenv("ACRLAB_W2V2_AASIST_ONNX", raising=False)
    result = bench_track(track, parse_chain("gain=-1"), background=background,
                         detectors=select_detectors("landmark,spoof"), duration_s=5)
    assert [r.detector for r in result.rows] == ["landmark"]
    assert result.skipped[0][0] == "spoof" and "ACRLAB_W2V2_AASIST_ONNX" in result.skipped[0][1]


def test_clip_must_be_inside_the_track(track, background):
    for bad in ({"start_s": 25}, {"start_s": -1}, {"duration_s": 0}):
        with pytest.raises(ValueError, match="outside"):
            bench_track(track, parse_chain("gain=-1"), background=background, **bad)


def test_result_serialises(track, background):
    result = bench_track(track, parse_chain("gain=-6"), background=background, duration_s=5,
                         detectors=[*select_detectors("landmark"), stage_detector()])
    payload = json.loads(json.dumps(result.to_dict()))
    assert payload["transformation"] == "gain=-6"
    assert [r["detector"] for r in payload["rows"]] == ["landmark", "level"]
    assert payload["rows"][0]["detected"] is True


# --- a set -------------------------------------------------------------------

def test_set_reports_rates_per_detector():
    tracks = {f"t{i}": make_track(i, duration_s=15.0) for i in range(6)}
    result = bench_set(tracks, parse_chain("pitch=1,tempo=1.08"), duration_s=6,
                       detectors=[*select_detectors("landmark,chroma"), stage_detector()])
    rows = {r.detector: r for r in result.rows}
    assert rows["landmark"].detected_clean == 1.0 and rows["landmark"].detected < 0.5
    assert rows["landmark"].evaded == pytest.approx(1 - rows["landmark"].detected)
    assert rows["chroma"].detected > rows["landmark"].detected
    assert rows["level"].detected_clean == 1.0 and rows["level"].evaded == 0.0
    assert all(r.n == 6 for r in result.rows) and result.n_tracks == 6
    text = format_set(result)
    assert "6 tracks, one 6s clip each" in text and "evaded" in text
    assert json.loads(json.dumps(result.to_dict()))["rows"][0]["detector"] == "landmark"


def test_set_is_deterministic_and_needs_two_tracks():
    tracks = {f"t{i}": make_track(i, duration_s=12.0) for i in range(3)}
    chain = parse_chain("noise=5")
    first = bench_set(tracks, chain, duration_s=5, seed=3, detectors=select_detectors("landmark"))
    again = bench_set(tracks, chain, duration_s=5, seed=3, detectors=select_detectors("landmark"))
    assert first.rows == again.rows
    with pytest.raises(ValueError, match="at least two"):
        bench_set({"only": tracks["t0"]}, chain)


def test_set_with_uncalibrated_stage_reports_no_rates():
    tracks = {f"t{i}": make_track(i, duration_s=8.0) for i in range(2)}
    row = bench_set(tracks, parse_chain("gain=-6"), duration_s=4,
                    detectors=[stage_detector(calibrated=False)]).rows[0]
    assert (row.detected_clean, row.detected, row.evaded) == (None, None, None)
    assert row.mean_retained == pytest.approx(0.5, rel=0.05)
    assert " -" in format_set(bench_set(tracks, parse_chain("gain=-6"), duration_s=4,
                                        detectors=[stage_detector(calibrated=False)]))


# --- folders and CLI ---------------------------------------------------------

def write_set(root, n=3):
    for i in range(n):
        write_wav(root / "album" / f"song{i}.wav", make_track(i, duration_s=12.0))
    (root / "album" / "broken.mp3").write_bytes(b"not audio")
    (root / "notes.txt").write_text("ignored")
    return root


def test_load_folder(tmp_path):
    tracks, unreadable = load_folder(write_set(tmp_path))
    assert sorted(tracks) == [f"album/song{i}.wav" for i in range(3)]
    without = load_folder(tmp_path, exclude=tmp_path / "album" / "song1.wav")[0]
    assert sorted(without) == ["album/song0.wav", "album/song2.wav"]
    assert all(a.sr == bench.BENCH_SR for a in tracks.values())
    assert [p.name for p, _ in unreadable] == ["broken.mp3"]
    assert len(load_folder(tmp_path, limit=2)[0]) == 2
    with pytest.raises(ValueError, match="not a directory"):
        load_folder(tmp_path / "missing")


def test_default_background_excludes_the_target_and_has_a_fallback(monkeypatch, tmp_path):
    everything = bench.default_background()
    assert len(everything) >= 2
    some_file = next(iter(sorted((bench.Path(bench.__file__).resolve().parents[2]
                                  / "data" / "quick_samples").glob("*.flac"))), None)
    if some_file is not None:
        assert len(bench.default_background(exclude=some_file)) == len(everything) - 1
    monkeypatch.setattr(bench, "__file__", str(tmp_path / "a" / "b" / "bench.py"))
    fallback = bench.default_background()
    assert all(name.startswith("synthetic-") for name in fallback) and len(fallback) == 8


def test_cli_bench_track_set_and_json(tmp_path, capsys):
    folder = write_set(tmp_path)
    song = str(folder / "album" / "song0.wav")
    cli.main(["bench", song, "--chain", "pitch=1,tempo=1.08", "--background", str(folder),
              "--start", "2", "--duration", "6"])
    out, err = capsys.readouterr()
    assert "song0.wav: pitch=1,tempo=1.08" in out and "EVADED" in out and "broken.mp3" in err

    cli.main(["bench", song, "--chain", "gain=-3", "--background", str(folder), "--json",
              "--detectors", "landmark", "--duration", "5"])
    payload = json.loads(capsys.readouterr().out)
    assert payload["rows"][0]["detector"] == "landmark" and payload["rows"][0]["detected"]

    cli.main(["bench", "--set", str(folder), "--chain", "pitch=1,tempo=1.08", "--duration", "5"])
    assert "3 tracks, one 5s clip each" in capsys.readouterr().out
    cli.main(["bench", "--set", str(folder), "--chain", "gain=-3", "--json", "--limit", "2",
              "--detectors", "landmark", "--duration", "5"])
    assert json.loads(capsys.readouterr().out)["n_tracks"] == 2

    cli.main(["bench", "--chain", "gain=-3", "--duration", "5", "--detectors", "landmark"])
    assert "synthetic-0: gain=-3" in capsys.readouterr().out
    cli.main(["bench", "--list-detectors"])
    listing = capsys.readouterr().out
    assert "landmark" in listing and "opt-in" in listing

    for bad in (["bench", song],                                              # no candidate
                ["bench", song, "--chain", "gain=-3", "--set", str(folder)],
                ["bench", song, "--chain", "gain=-3", "--detectors", "nope"],
                ["bench", song, "--chain", "flange=1"],
                ["bench", song, "--chain", "gain=-3", "--start", "99"],
                ["bench", str(folder / "missing.wav"), "--chain", "gain=-3"],
                ["bench", "--set", str(folder / "missing"), "--chain", "gain=-3"]):
        with pytest.raises(SystemExit):
            cli.main(bad)
