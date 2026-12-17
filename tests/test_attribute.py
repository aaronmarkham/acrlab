"""Sample detection and attribution, on synthetic recordings with samples
planted at known places."""
import json

import numpy as np
import pytest

from acrlab import EmbeddingIndex, FingerprintIndex, cli, spectral_embedder
from acrlab.attribute import (
    UNATTRIBUTED,
    AttributionReport,
    SampleFinder,
    Segment,
    allocate,
    find_loops,
    format_report,
)
from acrlab.audio import crop
from acrlab.planted import (
    Plant,
    format_benchmark,
    plant,
    random_plants,
    related_recordings,
    run_benchmark,
    score_case,
)
from acrlab.playback import write_wav
from acrlab.synth import make_track
from acrlab.types import Audio


@pytest.fixture(scope="module")
def catalog():
    return {f"c{i}": make_track(20 + i, duration_s=20.0) for i in range(5)}


@pytest.fixture(scope="module")
def host():
    return make_track(7, duration_s=30.0)


@pytest.fixture(scope="module")
def finder(catalog):
    return SampleFinder(FingerprintIndex(), catalog)


def seg(reference, start, end, ref_start=0.0, strength=None):
    return Segment(reference, start, end, ref_start, ref_start + end - start, 10.0, strength)


# --- alignments on the index -------------------------------------------------

def test_alignments_report_each_use_with_its_extent(catalog, host):
    index = FingerprintIndex()
    for name, audio in catalog.items():
        index.add(name, audio)
    track, _ = plant(host, catalog, [Plant("c1", 5.0, 3.0, 4.0, 6.0), Plant("c1", 5.0, 3.0, 12.0, 6.0)])
    # Offsets are exact, so one use can land in two neighbouring offsets;
    # pooling them is the caller's job (SampleFinder does it).
    strong = [a for a in index.alignments(track) if a.score >= 10]
    assert {a.track_id for a in strong} == {"c1"}
    first = [a for a in strong if a.start_s < 8]
    second = [a for a in strong if a.start_s >= 8]
    assert first and second and len(strong) <= 4
    # query second t lines up with reference second t + delta
    assert all(a.delta_s == pytest.approx(1.0, abs=0.05) for a in first)
    assert all(a.delta_s == pytest.approx(-7.0, abs=0.05) for a in second)
    assert min(a.start_s for a in first) == pytest.approx(4.0, abs=0.2)
    assert min(a.start_s for a in second) == pytest.approx(12.0, abs=0.2)
    assert max(a.end_s for a in first) == pytest.approx(7.0, abs=0.5)
    # `query` only ever reports one of them
    assert sum(m.track_id == "c1" for m in index.query(track, top_k=5)) == 1


def test_alignments_split_at_gaps_and_handle_empty_input(catalog):
    index = FingerprintIndex()
    index.add("c0", catalog["c0"])
    source = catalog["c0"]
    # The same reference stretch continuing after 5 s of silence keeps one
    # offset, and must come back as two runs, not one long one.
    gap = np.zeros(5 * source.sr, dtype=np.float32)
    query = Audio(np.concatenate([crop(source, 2.0, 2.0).samples, gap,
                                  crop(source, 9.0, 2.0).samples]), source.sr)
    runs = sorted((a for a in index.alignments(query) if a.score >= 20), key=lambda a: a.start_s)
    assert len(runs) == 2 and runs[0].end_s < 3.0 and runs[1].start_s > 6.5
    assert runs[0].delta_s == pytest.approx(runs[1].delta_s, abs=0.05) == pytest.approx(2.0, abs=0.05)
    assert len([a for a in index.alignments(query, max_gap_s=10.0) if a.score >= 20]) == 1
    assert index.alignments(Audio(np.zeros(16000, dtype=np.float32), 8000)) == []
    assert FingerprintIndex().alignments(source) == []
    assert all(a.score >= 4 for a in index.alignments(source, min_votes=4))


# --- finding -----------------------------------------------------------------

def test_finds_each_use_with_timecodes(finder, catalog, host):
    plants = [Plant("c1", 5.0, 3.0, 4.0), Plant("c1", 5.0, 3.0, 12.0), Plant("c3", 8.0, 4.0, 20.0, -6.0)]
    track, truth = plant(host, catalog, plants)
    report = finder.report(track)
    assert [s.reference for s in report.segments] == ["c1", "c1", "c3"]
    for found, true in zip(report.segments, truth):
        assert found.track_start == pytest.approx(true.track_start, abs=0.5)
        assert found.track_end == pytest.approx(true.track_end, abs=0.5)
        assert found.ref_start == pytest.approx(true.ref_start + (found.track_start - true.track_start), abs=0.05)
        assert 0 < found.strength <= 1 and found.score > finder.floor
    assert report.duration == 30.0 and report.floor == finder.floor
    assert report.attributed_seconds == pytest.approx(10.0, abs=1.5)
    by_name = {r.reference: r for r in report.references}
    assert by_name["c1"].uses == 2 and by_name["c3"].uses == 1
    assert by_name["c1"].seconds == pytest.approx(6.0, abs=1.0)
    assert by_name["c1"].share == pytest.approx(by_name["c1"].seconds / 30.0)
    assert [r.reference for r in report.references] == ["c1", "c3"]      # most seconds first


def test_repeated_use_is_reported_as_a_loop(finder, catalog, host):
    track, _ = plant(host, catalog, [Plant("c2", 3.0, 2.0, at) for at in (2.0, 9.0, 16.0, 23.0)])
    report = finder.report(track)
    assert len(report.loops) == 1
    loop = report.loops[0]
    assert (loop.reference, loop.uses) == ("c2", 4)
    # A start can come out late when the host is loud at that moment.
    assert loop.track_starts == pytest.approx([2.0, 9.0, 16.0, 23.0], abs=0.8)
    assert loop.ref_start == pytest.approx(3.0, abs=0.4) and loop.ref_end == pytest.approx(5.0, abs=0.4)
    assert "used 4 times" in format_report(report)


def test_clean_host_and_unrelated_audio_report_nothing(finder, host):
    report = finder.report(host)
    assert report.segments == [] and report.references == [] and report.attributed_share == 0.0
    assert "No catalog audio found" in format_report(report)
    assert allocate(report, "time") == {UNATTRIBUTED: 1.0} and allocate(report, "uses") == {}


def test_echoes_of_a_recording_within_itself_are_not_extra_uses():
    from acrlab.attribute import _drop_shadowed
    main = Segment("a", 0.0, 20.0, 0.0, 20.0, 1000.0)
    echo = Segment("a", 1.3, 2.2, 15.2, 16.1, 8.0)          # a later verse lining up weakly
    other = Segment("b", 1.3, 2.2, 3.0, 3.9, 8.0)           # a different recording: kept
    partly = Segment("a", 19.5, 22.0, 3.0, 5.5, 8.0)        # mostly outside the strong one: kept
    rival = Segment("a", 5.0, 6.0, 9.0, 10.0, 400.0)        # not five times weaker: kept
    assert _drop_shadowed([main, echo, other, partly, rival]) == [main, other, partly, rival]


def test_whole_recording_is_fully_attributed(finder, catalog):
    report = finder.report(catalog["c4"])
    assert [s.reference for s in report.segments] == ["c4"]
    assert report.attributed_share > 0.9 and report.segments[0].strength == pytest.approx(1.0)
    assert report.segments[0].ref_start == pytest.approx(report.segments[0].track_start, abs=0.05)


def test_strength_falls_as_the_sample_gets_quieter(finder, catalog, host):
    def strength(level_db):
        track, _ = plant(host, catalog, [Plant("c0", 4.0, 6.0, 10.0, level_db)])
        segments = finder.find(track)
        return segments[0].strength if segments else 0.0

    loud, level, quiet = strength(12.0), strength(0.0), strength(-9.0)
    assert loud > level > quiet


def test_segments_survive_chunk_borders(catalog, host):
    """The track is read in overlapping chunks; a sample across a border is one segment."""
    small = SampleFinder(FingerprintIndex(), catalog, window_s=8.0, hop_s=6.0)
    track, _ = plant(host, catalog, [Plant("c1", 2.0, 8.0, 9.0, 3.0)])     # spans the border at 12 s to 14 s
    segments = small.find(track)
    assert len(segments) == 1
    assert segments[0].track_start == pytest.approx(9.0, abs=0.5)
    assert segments[0].track_end == pytest.approx(17.0, abs=0.6)


def test_related_catalog_recordings_are_listed_and_do_not_set_the_floor(catalog):
    related = dict(catalog)
    # c9 contains ten seconds of c0: the kind of pair a real catalog has.
    mixed, _ = plant(make_track(99, duration_s=20.0), {"c0": catalog["c0"]}, [Plant("c0", 2.0, 10.0, 5.0, 6.0)])
    related["c9"] = mixed
    plain = SampleFinder(FingerprintIndex(), catalog)
    with_pair = SampleFinder(FingerprintIndex(), related)
    assert plain.related == []
    assert {(a, b) for a, b, _ in with_pair.related} == {("c0", "c9"), ("c9", "c0")}
    assert with_pair.floor <= plain.floor + 2          # one pair did not raise the floor to its own score
    assert with_pair.related[0][2] > 5 * with_pair.floor
    assert related_recordings(related, lambda c: SampleFinder(FingerprintIndex(), c)) == ["c9"]
    assert related_recordings(catalog, lambda c: SampleFinder(FingerprintIndex(), c)) == []


def test_stray_matches_at_the_null_level_are_not_called_related():
    """Regression for the review of PR #24: with the bar at the floor, about
    half of any catalog was 'related' to something."""
    recordings = {f"r{i}": make_track(200 + i, duration_s=20.0) for i in range(12)}
    finder = SampleFinder(FingerprintIndex(), recordings)
    assert finder.related == []
    assert finder.related_bar >= 6                               # three times (median stray + margin)
    assert related_recordings(recordings, lambda c: SampleFinder(FingerprintIndex(), c)) == []


def test_floor_quantile_trades_recall_for_false_segments(catalog):
    strict = SampleFinder(FingerprintIndex(), catalog, quantile=1.0)
    default = SampleFinder(FingerprintIndex(), catalog)
    loose = SampleFinder(FingerprintIndex(), catalog, quantile=0.5)
    assert strict.floor >= default.floor >= loose.floor
    with pytest.raises(ValueError, match="quantile"):
        SampleFinder(FingerprintIndex(), catalog, quantile=0.0)


def test_floor_is_raised_for_a_reference_the_track_keeps_brushing(catalog):
    from acrlab.fingerprint import Alignment

    finder = SampleFinder(FingerprintIndex(), catalog, floor=4.0)

    def strays(reference, twos, threes, extra=()):
        scores = [2.0] * twos + [3.0] * threes + list(extra)
        return [Alignment(reference, 0.1 * k, score, k, k + 0.3) for k, score in enumerate(scores)]

    # Too few weak matches to measure anything: the catalog floor stands.
    assert finder._track_floors(strays("quiet", 6, 2)) == {}
    # Many, falling off by about a quarter each step, as measured on real audio:
    # 89 * 0.27**(f - 1) / 0.73 < 0.05  ->  f = 7
    busy = finder._track_floors(strays("busy", 89, 24))
    assert busy == {"busy": 7.0}
    # A real use among them (hundreds of hashes) does not move the estimate.
    assert finder._track_floors(strays("busy", 89, 24, extra=[400.0, 350.0])) == busy
    # More weak matches, or a slower fall-off, means a higher floor.
    busier = finder._track_floors(strays("busy", 300, 81))
    slower = finder._track_floors(strays("busy", 89, 45))
    assert busier["busy"] > 7 and slower["busy"] > 7
    # Each reference is judged on its own.
    assert set(finder._track_floors(strays("busy", 89, 24) + strays("quiet", 6, 2))) == {"busy"}
    # A floor already above the estimate is left alone.
    high = SampleFinder(FingerprintIndex(), catalog, floor=20.0)
    assert high._track_floors(strays("busy", 89, 24)) == {}


def test_report_lists_raised_floors(finder, catalog, host):
    track, _ = plant(host, catalog, [Plant("c1", 5.0, 3.0, 4.0)])
    report = finder.report(track)
    assert isinstance(report.raised_floors, dict)
    assert all(value > finder.floor for value in report.raised_floors.values())
    assert json.loads(json.dumps(report.to_dict()))["raised_floors"] == report.raised_floors


def test_finder_input_checks(catalog):
    with pytest.raises(TypeError, match="alignments"):
        SampleFinder(EmbeddingIndex(spectral_embedder()), catalog)
    used = FingerprintIndex()
    used.add("x", catalog["c0"])
    with pytest.raises(ValueError, match="empty index"):
        SampleFinder(used, catalog)
    with pytest.raises(ValueError, match="catalog is empty"):
        SampleFinder(FingerprintIndex(), {})
    with pytest.raises(ValueError, match="at least two"):
        SampleFinder(FingerprintIndex(), {"only": catalog["c0"]})
    assert SampleFinder(FingerprintIndex(), {"only": catalog["c0"]}, floor=5).floor == 5.0
    with pytest.raises(ValueError, match="hop_s"):
        SampleFinder(FingerprintIndex(), catalog, window_s=5.0, hop_s=6.0)


# --- loops and allocation ----------------------------------------------------

def test_find_loops_groups_by_source_span():
    segments = [seg("a", 0, 2, 10.0), seg("a", 5, 7, 10.1), seg("a", 9, 11, 30.0),
                seg("b", 12, 14, 10.0), seg("a", 15, 16, 10.5)]
    loops = find_loops(segments)
    assert len(loops) == 1
    assert (loops[0].reference, loops[0].uses, loops[0].track_starts) == ("a", 3, [0, 5, 15])
    assert find_loops([seg("a", 0, 2, 10.0), seg("b", 5, 7, 10.0)]) == []


def report_of(segments, duration=20.0):
    from acrlab.attribute import ReferenceUse
    report = AttributionReport(duration, segments)
    for reference in sorted({s.reference for s in segments}):
        own = [s for s in segments if s.reference == reference]
        seconds = sum(s.duration for s in own)
        report.references.append(ReferenceUse(reference, seconds, seconds / duration, len(own), None))
    return report


def test_allocation_rules_disagree_by_design():
    # a: one 8 s lift. b: four 1 s hits.
    report = report_of([seg("a", 0, 8)] + [seg("b", t, t + 1) for t in (10, 12, 14, 16)])
    by_time = allocate(report, "time")
    assert by_time == pytest.approx({"a": 0.4, "b": 0.2, UNATTRIBUTED: 0.4})
    assert allocate(report, "uses") == pytest.approx({"a": 0.2, "b": 0.8})
    assert sum(by_time.values()) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="choose from time, uses"):
        allocate(report, "strength")


def test_overlapping_samples_split_the_shared_time():
    report = report_of([seg("a", 0, 6), seg("b", 4, 10)])       # 2 s of overlap
    shares = allocate(report, "time")
    assert shares == pytest.approx({"a": 0.25, "b": 0.25, UNATTRIBUTED: 0.5})
    assert sum(r.share for r in report.references) == pytest.approx(0.6)   # raw shares double-count it


def test_report_serialises(finder, catalog, host):
    track, _ = plant(host, catalog, [Plant("c1", 5.0, 3.0, 4.0)])
    payload = json.loads(json.dumps(finder.report(track).to_dict()))
    assert payload["segments"][0]["reference"] == "c1"
    assert 0 < payload["attributed_share"] < 0.2 and payload["window_s"] == 30.0


# --- planting and scoring ----------------------------------------------------

def test_plant_reports_the_truth_and_respects_level(catalog, host):
    track, truth = plant(host, catalog, [Plant("c0", 3.0, 2.0, 5.0, -6.0), Plant("c1", 1.0, 2.0, 29.0)])
    assert (truth[0].track_start, truth[0].track_end) == (5.0, 7.0)
    assert (truth[0].ref_start, truth[0].ref_end) == (3.0, 5.0)
    assert truth[1].track_end == pytest.approx(30.0)                      # cut at the end of the host
    added = track.samples[5 * 8000 : 7 * 8000] - host.samples[5 * 8000 : 7 * 8000]
    host_rms = np.sqrt(np.mean(host.samples**2))
    assert np.sqrt(np.mean(added**2)) == pytest.approx(host_rms * 10 ** (-6 / 20), rel=0.05)
    np.testing.assert_array_equal(track.samples[: 4 * 8000], host.samples[: 4 * 8000])
    edited, edited_truth = plant(host, catalog, [Plant("c0", 3.0, 2.0, 5.0, 0.0, "speed=1.25")])
    assert edited_truth[0].track_end == pytest.approx(5.0 + 2.0 / 1.25, abs=0.01)
    with pytest.raises(ValueError, match="sample rate"):
        plant(Audio(host.samples, 16000), catalog, [Plant("c0", 3.0, 2.0, 5.0)])


def test_random_plants_do_not_overlap_and_loops_repeat(catalog):
    rng = np.random.default_rng(0)
    plants = random_plants(catalog, 30.0, rng, count=4, length_s=2.0, level_db=-3.0, chain="mp3=64k")
    assert all(b.at_s >= a.at_s + 2.0 for a, b in zip(plants, plants[1:]))
    assert all(p.at_s + 2.0 <= 30.0 and (p.level_db, p.chain) == (-3.0, "mp3=64k") for p in plants)
    loop = random_plants(catalog, 30.0, rng, count=4, length_s=2.0, loop=True)
    assert len({(p.reference, p.ref_start) for p in loop}) == 1
    with pytest.raises(ValueError, match="too short"):
        random_plants(catalog, 10.0, rng, count=4, length_s=8.0)


def test_score_case():
    from acrlab.planted import Truth
    truth = [Truth("a", 5.0, 7.0, 0, 2), Truth("a", 12.0, 14.0, 0, 2), Truth("b", 20.0, 24.0, 0, 4)]
    found = [seg("a", 5.2, 7.0), seg("b", 20.0, 21.0),      # b: only a quarter covered, not located
             seg("c", 1.0, 2.0),                            # a reference that was never planted
             seg("a", 25.0, 26.0)]                          # right reference, wrong place
    score = score_case(found, truth, 30.0)
    assert (score.n_truth, score.found, score.false_segments) == (3, 1, 2)
    assert score.onset_errors == pytest.approx([0.2]) and score.ious == pytest.approx([0.9])
    assert score.true_share == pytest.approx(8 / 30) and score.reported_share == pytest.approx(4.8 / 30)
    empty = score_case([], [], 30.0)
    assert (empty.found, empty.false_segments, empty.true_share) == (0, 0, 0.0)


def test_benchmark_runs_and_shows_the_known_limits():
    recordings = {f"r{i}": make_track(40 + i, duration_s=24.0) for i in range(4)}

    def make_finder(catalog):
        # Three synthetic recordings from one generator are a thin sample to
        # set a floor from, so leave more room than the default.
        return SampleFinder(FingerprintIndex(), catalog, margin=4.0)

    conditions = [
        ("loud", {"level_db": 6.0}),
        ("pitched", {"level_db": 6.0, "chain": "pitch=1"}),
        ("nothing planted", {"count": 0}),
    ]
    rows = run_benchmark(recordings, make_finder,
                         conditions=conditions, plants_per_track=2, seed=3, repeats=2)
    by_name = {r.condition: r for r in rows}
    assert by_name["loud"].n == 16 and by_name["loud"].recall > 0.8
    assert by_name["loud"].onset_error_s < 0.3 and by_name["loud"].iou > 0.7
    assert by_name["pitched"].recall < 0.2                     # landmark hashes do not survive a pitch shift
    assert by_name["nothing planted"].n == 0 and by_name["nothing planted"].false_per_minute == 0.0
    table = format_benchmark(rows)
    assert table.count("\n") == 4 and "| nothing planted | 0 | - | - | - | 0.00 | 0.0 pts |" in table
    # One found in three hundred must not print as "0%" beside an onset error.
    from acrlab.planted import BenchmarkRow
    rare = format_benchmark([BenchmarkRow("pitched", 288, 1 / 288, 0.23, 0.75, 0.2, 0.19)])
    assert "| pitched | 288 | <1% | 0.23 s | 0.75 |" in rare
    none = format_benchmark([BenchmarkRow("pitched", 288, 0.0, None, None, 0.2, 0.19)])
    assert "| pitched | 288 | 0% | - | - |" in none
    with pytest.raises(ValueError, match="at least three"):
        run_benchmark({"a": recordings["r0"], "b": recordings["r1"]}, make_finder)
    # A condition that does not fit the hosts is skipped, not fatal.
    too_long = run_benchmark(recordings, make_finder, conditions=[("8 s", {"length_s": 8.0})])
    assert too_long[0].n == 0


# --- CLI ---------------------------------------------------------------------

def test_cli_attribute(tmp_path, capsys, catalog, host):
    folder = tmp_path / "catalog"
    for name, audio in catalog.items():
        write_wav(folder / f"{name}.wav", audio)
    track, _ = plant(host, catalog, [Plant("c1", 5.0, 3.0, 4.0, 3.0), Plant("c1", 5.0, 3.0, 12.0, 3.0)])
    song = write_wav(tmp_path / "song.wav", track)

    cli.main(["attribute", str(song), "--catalog", str(folder)])
    out = capsys.readouterr().out
    assert "song.wav: 0:30.00 long" in out and "c1.wav" in out and "used 2 times" in out
    assert "allocation by time: c1.wav" in out and "unattributed" in out

    cli.main(["attribute", str(song), "--catalog", str(folder), "--rule", "uses"])
    assert "allocation by uses: c1.wav 100.0%" in capsys.readouterr().out

    cli.main(["attribute", str(song), "--catalog", str(folder), "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert len(payload["segments"]) == 2 and set(payload["allocation"]) == {"time", "uses"}
    assert payload["loops"][0]["uses"] == 2 and payload["related_catalog_recordings"] == []

    cli.main(["attribute", str(folder / "c0.wav"), "--catalog", str(folder)])   # the track is left out of its catalog
    assert "No catalog audio found" in capsys.readouterr().out

    for bad in (["attribute"],
                ["attribute", str(song), "--benchmark", "--catalog", str(folder)],
                ["attribute", str(song), "--catalog", str(tmp_path / "missing")],
                ["attribute", str(tmp_path / "missing.wav"), "--catalog", str(folder)]):
        with pytest.raises(SystemExit):
            cli.main(bad)


def test_cli_benchmark(tmp_path, capsys):
    folder = tmp_path / "catalog"
    for i in range(4):
        write_wav(folder / f"r{i}.wav", make_track(60 + i, duration_s=30.0))
    cli.main(["attribute", "--benchmark", "--catalog", str(folder), "--repeats", "1"])
    out = capsys.readouterr().out
    assert "4 recordings, each in turn the host" in out
    assert "| baseline: 2 s, -6 dB, unedited | 12 |" in out and "| nothing planted | 0 |" in out


def test_calibration_ignores_recordings_past_the_null_budget():
    """Recordings a hair under a round length leave a sliver of budget. That
    sliver must not be spent on near-empty crops, each of which scores zero
    and drags the floor to 1 (seen on 200 FMA clips of 29.977 s)."""
    class Spy(SampleFinder):
        scored: list[float] = []

        def _candidates(self, track):
            self.scored.append(track.duration)
            return super()._candidates(track)

    catalog = {f"r{i:02d}": make_track(200 + i, duration_s=6.1) for i in range(12)}
    finder = Spy(FingerprintIndex(), catalog, null_seconds=25.0)    # four recordings, and 0.6 s left over
    assert len(Spy.scored) == 4 and min(Spy.scored) == pytest.approx(6.1)
    assert finder.floor > 1.0

    Spy.scored = []
    Spy(FingerprintIndex(), catalog, null_seconds=20.0)             # three whole, then 1.7 s: too short to use
    assert len(Spy.scored) == 3
    Spy.scored = []
    Spy(FingerprintIndex(), {"long": make_track(1, duration_s=40.0), "other": make_track(2, duration_s=40.0)},
        null_seconds=30.0)                                           # a long recording is still cropped to fit
    assert Spy.scored == [pytest.approx(30.0)]
