"""Spoof stage tests. No model weights: the clip scorers here are stand-ins
with known behaviour, and the W2V2-AASIST wiring runs against a stub that
has the interface documented on the model card."""
import numpy as np
import pytest
import soundfile as sf

from acrlab.degrade import identity, lowpass, spoof_suite
from acrlab.evaluate import evaluate_detector
from acrlab.labeled import ALL, ScoreCache, evaluate_labeled, read_manifest
from acrlab.metrics import eer, recall_at_fpr, threshold_at_fpr
from acrlab.spoof import SpoofStage, w2v2_aasist_onnx_scorer, w2v2_aasist_scorer
from acrlab.synth import make_track
from acrlab.types import Audio
from acrlab.windowed import WindowedDetector

SR = 16000


def level_scorer(windows, sr):
    """Scores a window by its mean level, so tests can dial scores directly."""
    return np.abs(windows).mean(axis=1)


def constant(level, seconds):
    return np.full(int(seconds * SR), level, dtype=np.float32)


def hf_ratio_scorer(windows, sr):
    """Stand-in 'artifact detector': share of energy above 5 kHz."""
    spectrum = np.abs(np.fft.rfft(windows, axis=1)) ** 2
    freqs = np.fft.rfftfreq(windows.shape[1], 1 / sr)
    return spectrum[:, freqs > 5000].sum(axis=1) / (spectrum.sum(axis=1) + 1e-12)


def genuine(seed, seconds=6.0):
    return make_track(seed, duration_s=seconds, sr=SR)


def fake(seed, seconds=6.0):
    """A genuine track plus a faint 6.5 kHz tone, as the 'synthesis artifact'."""
    base = genuine(seed, seconds)
    t = np.arange(len(base.samples)) / SR
    return Audio((base.samples + 0.05 * np.sin(2 * np.pi * 6500 * t)).astype(np.float32), SR)


# --- windowing -------------------------------------------------------------

def test_windows_cover_the_whole_track_with_an_end_aligned_tail():
    det = WindowedDetector(level_scorer, sr=SR, win_s=4.0, hop_s=2.0)
    windows, starts = det.windows(Audio(constant(0.1, 9.0), SR))
    assert windows.shape == (4, 4 * SR)
    np.testing.assert_allclose(starts, [0.0, 2.0, 4.0, 5.0])


def test_short_audio_is_repeated_to_one_window():
    det = WindowedDetector(level_scorer, sr=SR, win_s=4.0)
    ramp = np.linspace(0.1, 0.2, SR, dtype=np.float32)
    windows, starts = det.windows(Audio(ramp, SR))
    assert windows.shape == (1, 4 * SR)
    np.testing.assert_array_equal(windows[0, SR : 2 * SR], ramp)


def test_input_is_resampled_to_the_model_rate():
    seen = {}

    def scorer(windows, sr):
        seen["shape"], seen["sr"] = windows.shape, sr
        return np.zeros(len(windows))

    WindowedDetector(scorer, sr=SR, win_s=1.0).score(make_track(0, duration_s=3, sr=8000))
    assert seen["sr"] == SR and seen["shape"][1] == SR


@pytest.mark.parametrize("aggregate,expected", [("mean", 0.3), ("max", 0.9), ("top_k", 0.9)])
def test_aggregation(aggregate, expected):
    # Four non-overlapping 1 s windows at levels 0.1, 0.1, 0.1, 0.9.
    audio = Audio(np.concatenate([constant(0.1, 3.0), constant(0.9, 1.0)]), SR)
    det = WindowedDetector(level_scorer, sr=SR, win_s=1.0, hop_s=1.0,
                           aggregate=aggregate, top_frac=0.25)
    assert det.score(audio).score == pytest.approx(expected, abs=1e-6)


def test_silent_windows_are_skipped_not_scored():
    audio = Audio(np.concatenate([constant(0.0, 2.0), constant(0.5, 1.0), constant(0.0, 2.0)]), SR)
    result = WindowedDetector(level_scorer, sr=SR, win_s=1.0, hop_s=1.0).score(audio)
    assert result.n_windows == 1 and result.n_skipped == 4
    assert result.score == pytest.approx(0.5)


def test_all_silent_audio_has_no_score():
    result = WindowedDetector(level_scorer, sr=SR, win_s=1.0).score(Audio(constant(0.0, 3.0), SR))
    assert np.isnan(result.score) and result.n_windows == 0 and result.n_skipped > 0


def test_spans_localise_a_flagged_passage():
    audio = Audio(
        np.concatenate([constant(0.1, 3.0), constant(0.9, 2.0), constant(0.1, 3.0),
                        constant(0.9, 1.0)]), SR)
    det = WindowedDetector(level_scorer, sr=SR, win_s=1.0, hop_s=1.0)
    spans = det.score(audio, window_threshold=0.5).spans
    assert [(s.start_s, s.end_s) for s in spans] == [(3.0, 5.0), (8.0, 9.0)]
    assert det.score(audio).spans == []  # no threshold, no spans
    assert det.score(audio, window_threshold=0.9).spans == []  # strictly above, like flagging


def test_bad_scorer_output_and_options_are_rejected():
    with pytest.raises(ValueError):
        WindowedDetector(lambda w, sr: np.zeros(1), sr=SR, win_s=1.0, hop_s=1.0).score(
            Audio(constant(0.1, 3.0), SR))
    with pytest.raises(ValueError):
        WindowedDetector(level_scorer, aggregate="median")


# --- stage -----------------------------------------------------------------

def test_stage_flags_nothing_until_calibrated():
    stage = SpoofStage(hf_ratio_scorer, win_s=2.0)
    finding = stage.run(fake(1))[0]
    assert finding.score > 0 and not finding.flagged
    assert finding.detail["calibrated"] is False


def test_calibration_holds_the_false_positive_rate():
    stage = SpoofStage(hf_ratio_scorer, win_s=2.0)
    calibration = [genuine(i) for i in range(20)]
    cal = stage.calibrate(calibration, fpr=0.05)
    assert cal.threshold == stage.threshold and cal.window_threshold == stage.window_threshold
    assert (cal.n_tracks, cal.n_dropped) == (20, 0) and cal.n_windows > 20
    flagged_genuine = sum(stage.run(a)[0].flagged for a in calibration)
    assert flagged_genuine <= 1  # 5% of 20
    finding = stage.run(fake(99))[0]
    assert finding.flagged and finding.detail["spans"]


def logit_scorer(windows, sr):
    """Stand-in on the real model's scale: genuine audio sits around -4, and
    each window's score depends only on its content."""
    seeds = (np.abs(windows).sum(axis=1) * 1e6).astype(np.int64)
    return np.array([-4 + 1.5 * np.random.default_rng(s).standard_normal() for s in seeds])


def test_silent_tracks_do_not_move_the_threshold():
    tracks = [genuine(i) for i in range(40)]
    silent = [Audio(constant(0.0, 6.0), SR)] * 2
    clean = SpoofStage(logit_scorer, win_s=1.0, hop_s=1.0).calibrate(tracks, fpr=0.025)
    mixed = SpoofStage(logit_scorer, win_s=1.0, hop_s=1.0).calibrate(tracks + silent, fpr=0.025)
    assert clean.threshold < -2          # in the genuine range, nowhere near 0.0
    assert mixed.threshold == clean.threshold
    assert (mixed.n_tracks, mixed.n_dropped) == (40, 2)


def test_calibration_refuses_too_few_tracks():
    stage = SpoofStage(hf_ratio_scorer, win_s=2.0)
    few = [genuine(i) for i in range(5)]
    with pytest.raises(ValueError, match="need at least 100"):
        stage.calibrate(few, fpr=0.01)
    assert stage.threshold is None
    assert stage.calibrate(few, fpr=0.01, allow_small=True).n_tracks == 5
    with pytest.raises(ValueError, match="no genuine track"):
        SpoofStage(hf_ratio_scorer).calibrate([Audio(constant(0.0, 6.0), SR)], allow_small=True)


def test_genuine_tracks_report_no_spans():
    """Window scores spread wider than their per-track mean. Spans use their
    own threshold and appear only on flagged tracks."""
    stage = SpoofStage(logit_scorer, win_s=1.0, hop_s=1.0, aggregate="mean")
    tracks = [genuine(i, seconds=20.0) for i in range(20)]
    cal = stage.calibrate(tracks, fpr=0.05)
    assert cal.window_threshold > cal.threshold
    findings = [stage.run(a)[0] for a in tracks]
    # The old behaviour: a window above the *track* threshold in most genuine tracks.
    assert sum(max(f.detail["window_scores"]) > cal.threshold for f in findings) >= 18
    assert all(f.detail["spans"] == [] for f in findings if not f.flagged)
    assert sum(f.flagged for f in findings) <= 1


def test_window_threshold_defaults():
    assert SpoofStage(level_scorer, threshold=0.5, aggregate="max")._window_threshold() == 0.5
    assert SpoofStage(level_scorer, threshold=0.5, aggregate="mean")._window_threshold() is None
    assert SpoofStage(level_scorer, threshold=0.5, window_threshold=0.8)._window_threshold() == 0.8


def test_silent_track_is_unscored_and_unflagged():
    stage = SpoofStage(level_scorer, threshold=-10.0, win_s=1.0)
    finding = stage.run(Audio(constant(0.0, 3.0), SR))[0]
    assert np.isnan(finding.score) and not finding.flagged and finding.detail["n_windows"] == 0


def test_metrics_reject_nan_and_the_harness_drops_it():
    with pytest.raises(ValueError, match="NaN"):
        eer(np.array([1.0, np.nan]), np.array([0.0]))
    with pytest.raises(ValueError, match="NaN"):
        recall_at_fpr(np.array([1.0]), np.array([0.0, np.nan]))
    stage = SpoofStage(hf_ratio_scorer, win_s=2.0)
    silent = Audio(constant(0.0, 6.0), SR)
    rows = evaluate_detector(stage.score, [fake(1), fake(2), silent], [genuine(3), silent],
                             {"clean": identity})
    assert (rows[0].n_pos, rows[0].n_neg, rows[0].eer) == (2, 1, 0.0)


def test_preprocess_runs_before_scoring():
    calls = []

    def keep_first_half(audio):
        calls.append(audio.duration)
        return Audio(audio.samples[: len(audio.samples) // 2], audio.sr)

    stage = SpoofStage(hf_ratio_scorer, win_s=1.0, hop_s=1.0, preprocess=keep_first_half)
    assert stage.run(genuine(3, seconds=8.0))[0].detail["n_windows"] == 4
    assert calls == [8.0]


def test_harness_shows_a_detector_that_depends_on_high_frequencies():
    stage = SpoofStage(hf_ratio_scorer, win_s=2.0)
    rows = evaluate_detector(
        stage.score, [fake(i) for i in range(12)], [genuine(100 + i) for i in range(12)],
        {"clean": identity, "lowpass 4 kHz": lowpass(4000)},
    )
    assert rows[0].eer == 0.0
    assert rows[1].eer > 0.25  # the cue is gone; the detector is guessing


def test_threshold_at_fpr():
    neg = np.arange(100.0)
    assert threshold_at_fpr(neg, 0.01) == 98.0   # only 99 exceeds it
    assert threshold_at_fpr(neg, 0.0) == 99.0    # nothing exceeds it
    assert threshold_at_fpr(neg, 1.0) == float("-inf")


# --- W2V2-AASIST wiring ----------------------------------------------------

STUB = '''
import numpy as np

class W2V2AASIST:
    loaded = False
    calls = []

    def load(self):
        type(self).loaded = True

    def score_batch(self, audios, sample_rates):
        assert type(self).loaded
        type(self).calls.append(([a.shape for a in audios], list(sample_rates)))
        return [float(-np.abs(a).mean()) for a in audios]   # higher = more bona fide
'''


def test_w2v2_aasist_scorer_follows_the_model_card_interface(tmp_path, monkeypatch):
    (tmp_path / "w2v2_aasist.py").write_text(STUB)
    monkeypatch.delitem(__import__("sys").modules, "w2v2_aasist", raising=False)
    stage = SpoofStage.from_w2v2_aasist(tmp_path)
    quiet, loud = Audio(constant(0.1, 9.0), SR), Audio(constant(0.6, 9.0), SR)
    assert stage.score(loud) > stage.score(quiet)   # sign flipped: higher = more synthetic
    import w2v2_aasist

    shapes, rates = w2v2_aasist.W2V2AASIST.calls[0]
    assert set(shapes) == {(64600,)} and set(rates) == {16000}


def test_second_repository_does_not_reuse_the_first(tmp_path, monkeypatch):
    sys = __import__("sys")
    for name in ("w2v2_aasist", "_net"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    for folder, sign in (("a", "-"), ("b", "+")):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "_net.py").write_text(f"SIGN = {sign}1.0\n")
        (tmp_path / folder / "w2v2_aasist.py").write_text(
            "import numpy as np\nimport _net\n"
            "class W2V2AASIST:\n"
            "    def load(self): pass\n"
            "    def score_batch(self, audios, srs):\n"
            "        return [_net.SIGN * float(np.abs(a).mean()) for a in audios]\n")
    window = np.full((1, 64600), 0.5, dtype=np.float32)
    first = w2v2_aasist_scorer(tmp_path / "a")
    second = w2v2_aasist_scorer(tmp_path / "b")
    assert first(window, SR)[0] == pytest.approx(0.5)     # a: bona fide -0.5, negated
    assert second(window, SR)[0] == pytest.approx(-0.5)   # b really is b


def test_w2v2_aasist_geometry_is_fixed(tmp_path):
    (tmp_path / "w2v2_aasist.py").write_text(STUB)
    with pytest.raises(ValueError, match="fixed"):
        SpoofStage.from_w2v2_aasist(tmp_path, sr=8000)
    with pytest.raises(ValueError, match="fixed"):
        SpoofStage.from_w2v2_aasist_onnx(tmp_path / "missing.onnx", win_s=2.0)


def toy_onnx(path, output, batch):
    """A tiny ONNX model with the real one's input shape: bona-fide evidence
    is minus the mean absolute level, returned as two-class logits or as a
    single score per clip."""
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper

    nodes = [
        helper.make_node("Abs", ["audio"], ["abs"]),
        helper.make_node("ReduceMean", ["abs"], ["level"], axes=[1], keepdims=1),
        helper.make_node("Neg", ["level"], ["bona"]),
    ]
    if output == "logits":
        nodes.append(helper.make_node("Concat", ["level", "bona"], ["out"], axis=1))
        out_shape = [batch, 2]
    else:
        nodes.append(helper.make_node("Identity", ["bona"], ["out"]))
        out_shape = [batch, 1]
    graph = helper.make_graph(
        nodes, "toy",
        [helper.make_tensor_value_info("audio", TensorProto.FLOAT, [batch, 64600])],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, out_shape)],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.save(model, str(path))
    return path


@pytest.mark.parametrize("output", ["logits", "score"])
@pytest.mark.parametrize("batch", ["n", 1])
def test_onnx_scorer_handles_output_layouts_and_fixed_batch(tmp_path, output, batch):
    pytest.importorskip("onnxruntime")
    scorer = w2v2_aasist_onnx_scorer(toy_onnx(tmp_path / "m.onnx", output, batch))
    windows = np.stack([np.full(64600, level, dtype=np.float32) for level in (0.1, 0.6, 0.3)])
    np.testing.assert_allclose(scorer(windows, SR), [0.1, 0.6, 0.3], rtol=1e-3)  # float32 mean
    with pytest.raises(ValueError, match="64600"):
        scorer(windows[:, :48000], SR)
    with pytest.raises(ValueError, match="16000"):
        scorer(windows, 8000)


def test_onnx_stage_end_to_end(tmp_path):
    pytest.importorskip("onnxruntime")
    stage = SpoofStage.from_w2v2_aasist_onnx(toy_onnx(tmp_path / "m.onnx", "logits", "n"))
    quiet, loud = Audio(constant(0.1, 9.0), SR), Audio(constant(0.6, 9.0), SR)
    assert stage.score(loud) > stage.score(quiet)
    with pytest.raises(FileNotFoundError):
        w2v2_aasist_onnx_scorer(tmp_path / "missing.onnx")


def test_w2v2_aasist_scorer_needs_the_repo(tmp_path):
    with pytest.raises(FileNotFoundError):
        w2v2_aasist_scorer(tmp_path)


# --- labelled evaluation ---------------------------------------------------

def write_set(tmp_path):
    lines = ["path,label,group"]
    for i in range(6):
        for label, make in (("spoof", fake), ("bonafide", genuine)):
            group = "seen" if i < 3 else "unseen"
            name = f"{label}_{i}.wav"
            sf.write(tmp_path / name, make(i + (0 if label == "spoof" else 50), 4.0).samples, SR)
            lines.append(f"{name},{label},{group}")
    sf.write(tmp_path / "extra.wav", fake(77, 4.0).samples, SR)
    lines.append("extra.wav,fake,only_positives")
    (tmp_path / "manifest.csv").write_text("\n".join(lines) + "\n")
    return tmp_path / "manifest.csv"


SUITE = {"clean": identity, "lowpass 4 kHz": lowpass(4000)}


def test_evaluate_labeled_reports_overall_and_per_group(tmp_path):
    items = read_manifest(write_set(tmp_path))
    assert len(items) == 13 and sum(i.positive for i in items) == 7
    stage = SpoofStage(hf_ratio_scorer, win_s=2.0)
    result = evaluate_labeled(stage.score, items, SUITE)
    assert set(result.groups) == {ALL, "seen", "unseen"}
    assert result.skipped_groups == ["only_positives"]
    top = result.groups[ALL][0]
    assert top.eer == 0.0 and (top.n_pos, top.n_neg) == (7, 6)
    assert result.groups["unseen"][0].n_pos == 3
    assert result.groups[ALL][1].eer > 0.25
    assert result.coverage().startswith("13 of 13 files scored")


def test_unreadable_and_silent_files_are_left_out_and_listed(tmp_path):
    manifest = write_set(tmp_path)
    (tmp_path / "bad.wav").write_bytes(b"this is not audio")
    sf.write(tmp_path / "silent.wav", constant(0.0, 4.0), SR)
    with manifest.open("a") as handle:
        handle.write("bad.wav,spoof,seen\nmissing.wav,bonafide,seen\nsilent.wav,bonafide,seen\n")
    stage = SpoofStage(hf_ratio_scorer, win_s=2.0)
    result = evaluate_labeled(stage.score, read_manifest(manifest), SUITE)
    assert sorted(p.name for p, _ in result.unreadable) == ["bad.wav", "missing.wav"]
    assert all(error for _, error in result.unreadable)
    assert [p.name for p in result.unscored] == ["silent.wav"]
    top = result.groups[ALL][0]
    assert (top.n_pos, top.n_neg, top.eer) == (7, 6, 0.0)   # same table as without them
    assert result.coverage() == "13 of 16 files scored (2 unreadable, 1 with no audible window)"


def test_scorer_errors_are_not_swallowed(tmp_path):
    items = read_manifest(write_set(tmp_path))

    def broken(audio):
        raise ValueError("model shape mismatch")

    with pytest.raises(ValueError, match="shape mismatch"):
        evaluate_labeled(broken, items, SUITE)


def test_score_cache_makes_reruns_free(tmp_path):
    items = read_manifest(write_set(tmp_path))
    sf.write(tmp_path / "silent.wav", constant(0.0, 4.0), SR)
    items.append(type(items[0])(tmp_path / "silent.wav", False, "seen"))
    stage = SpoofStage(hf_ratio_scorer, win_s=2.0)
    calls = []

    def counting(audio):
        calls.append(1)
        return stage.score(audio)

    cache_path = tmp_path / "cache" / "scores.json"
    first = evaluate_labeled(counting, items, SUITE, cache=ScoreCache(cache_path), scorer_id="hf/mean")
    assert len(calls) == 14 * 2
    second = evaluate_labeled(counting, items, SUITE, cache=ScoreCache(cache_path), scorer_id="hf/mean")
    assert len(calls) == 14 * 2                       # nothing rescored, NaN included
    assert second.groups == first.groups and second.unscored == first.unscored
    evaluate_labeled(counting, items, SUITE, cache=ScoreCache(cache_path), scorer_id="hf/max")
    assert len(calls) == 14 * 4                       # a different scorer id is a miss
    sf.write(items[0].path, fake(123, 4.0).samples, SR)
    evaluate_labeled(counting, items, SUITE, cache=ScoreCache(cache_path), scorer_id="hf/mean")
    assert len(calls) == 14 * 4 + 2                   # a changed file is rescored
    with pytest.raises(ValueError, match="scorer_id"):
        evaluate_labeled(counting, items, SUITE, cache=ScoreCache(cache_path))


def test_spoof_suite_is_short():
    suite = spoof_suite()
    assert {"clean", "noise 10 dB", "lowpass 4 kHz"} <= set(suite) and len(suite) <= 5


def test_manifest_errors_are_specific(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("path,label\na.wav,maybe\n")
    with pytest.raises(ValueError, match="bad.csv:2"):
        read_manifest(bad)
    bad.write_text("file,label\na.wav,spoof\n")
    with pytest.raises(ValueError, match="path"):
        read_manifest(bad)


# --- cache durability ------------------------------------------------------

def test_interrupted_run_keeps_its_scores(tmp_path):
    items = read_manifest(write_set(tmp_path))
    stage = SpoofStage(hf_ratio_scorer, win_s=2.0)
    cache_path = tmp_path / "scores.json"
    calls = []

    def interrupted(audio):
        if len(calls) == 6:
            raise KeyboardInterrupt
        calls.append(1)
        return stage.score(audio)

    with pytest.raises(KeyboardInterrupt):
        evaluate_labeled(interrupted, items, SUITE, cache=ScoreCache(cache_path),
                         scorer_id="hf", save_every=1000)
    assert len(ScoreCache(cache_path)) == 6          # saved on the way out

    def counting(audio):
        calls.append(1)
        return stage.score(audio)

    evaluate_labeled(counting, items, SUITE, cache=ScoreCache(cache_path), scorer_id="hf")
    assert len(calls) == 13 * 2                      # only the missing 20 were scored


def test_cache_is_saved_periodically(tmp_path):
    items = read_manifest(write_set(tmp_path))
    stage = SpoofStage(hf_ratio_scorer, win_s=2.0)
    cache_path = tmp_path / "scores.json"
    seen = []

    def watching(audio):
        seen.append(len(ScoreCache(cache_path)) if cache_path.exists() else 0)
        return stage.score(audio)

    evaluate_labeled(watching, items, SUITE, cache=ScoreCache(cache_path),
                     scorer_id="hf", save_every=4)
    assert seen[8] == 8 and seen[-1] == 24           # on disk after every 4 files


def test_cache_save_is_atomic_and_tolerates_a_corrupt_file(tmp_path, monkeypatch):
    path = tmp_path / "scores.json"
    audio_file = tmp_path / "a.wav"
    sf.write(audio_file, constant(0.1, 1.0), SR)
    cache = ScoreCache(path)
    cache.put("id", "clean", audio_file, 1.5)
    cache.save()
    good = path.read_text()

    cache.put("id", "noise", audio_file, 2.5)
    monkeypatch.setattr("acrlab.labeled.json.dump",
                        lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError):
        cache.save()
    monkeypatch.undo()
    assert path.read_text() == good                  # previous version intact
    assert [p.name for p in tmp_path.iterdir() if p.suffix == ".tmp"] == []

    path.write_text(good[: len(good) // 2])          # truncated by some other crash
    with pytest.warns(UserWarning, match="unreadable score cache"):
        recovered = ScoreCache(path)
    assert len(recovered) == 0 and recovered.get("id", "clean", audio_file) is None


def test_flagged_track_can_have_no_spans():
    stage = SpoofStage(level_scorer, threshold=0.3, window_threshold=0.8,
                       aggregate="mean", win_s=1.0, hop_s=1.0)
    finding = stage.run(Audio(constant(0.5, 6.0), SR))[0]   # every window at 0.5
    assert finding.flagged and finding.detail["spans"] == []


# --- reference-score check script -----------------------------------------

def test_check_script_on_a_synthetic_dataset(tmp_path):
    """The script's inputs, rebuilt in miniature: an ONNX model, a parquet
    shard with `audio`, `label` and `notes` columns, and a scores.txt."""
    pytest.importorskip("onnxruntime")
    pa = pytest.importorskip("pyarrow")
    import importlib.util
    import io
    import json
    import pathlib

    import pyarrow.parquet as pq

    spec = importlib.util.spec_from_file_location(
        "check_w2v2_aasist",
        pathlib.Path(__file__).parent.parent / "scripts" / "check_w2v2_aasist.py")
    check = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(check)

    model = toy_onnx(tmp_path / "m.onnx", "logits", "n")
    rng = np.random.default_rng(0)
    rows, lines = [], []
    for i in range(12):
        spoof = i % 2
        level = 0.6 if spoof else 0.1                 # toy model: louder = more synthetic
        n = 30000 if i < 6 else 70000                 # some shorter than one window
        samples = (level * np.sign(rng.standard_normal(n))).astype(np.float32)
        buffer = io.BytesIO()
        sf.write(buffer, samples, SR, format="WAV", subtype="FLOAT")
        rows.append({"audio": {"bytes": buffer.getvalue()}, "label": spoof,
                     "notes": json.dumps({"utterance_id": f"U{i}"})})
        lines.append(f"U{i} {-level:.6f}")            # published bona-fide logit
    pq.write_table(pa.Table.from_pylist(rows), tmp_path / "shard.parquet")
    (tmp_path / "scores.txt").write_text("\n".join(lines) + "\n")

    args = ["--onnx", str(model), "--scores", str(tmp_path / "scores.txt"),
            "--parquet", str(tmp_path / "shard.parquet"), "--clips", "12"]
    result = check.compare(*args[1::2][:3], clips=12)
    assert result["clips"] == 12 and result["tiled_short_clips"] == 6
    assert result["max_abs_diff"] < 1e-3 and result["sign_agreement"] == 1.0
    assert result["eer_ours"] == result["eer_published"] == 0.0
    assert check.main(args) == 0

    (tmp_path / "scores.txt").write_text(                 # wrong sign in the reference
        "\n".join(f"{uid} {-float(score)}" for uid, score in map(str.split, lines)) + "\n")
    assert check.main(args) == 1
