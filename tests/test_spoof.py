"""Spoof stage tests. No model weights: the clip scorers here are stand-ins
with known behaviour, and the W2V2-AASIST wiring runs against a stub that
has the interface documented on the model card."""
import numpy as np
import pytest
import soundfile as sf

from acrlab.degrade import identity, lowpass
from acrlab.evaluate import evaluate_detector
from acrlab.labeled import ALL, evaluate_labeled, read_manifest
from acrlab.metrics import threshold_at_fpr
from acrlab.spoof import SpoofStage, w2v2_aasist_scorer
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


def test_all_silent_audio_scores_zero_with_no_windows():
    result = WindowedDetector(level_scorer, sr=SR, win_s=1.0).score(Audio(constant(0.0, 3.0), SR))
    assert result.score == 0.0 and result.n_windows == 0 and result.n_skipped > 0


def test_spans_localise_a_flagged_passage():
    audio = Audio(
        np.concatenate([constant(0.1, 3.0), constant(0.9, 2.0), constant(0.1, 3.0),
                        constant(0.9, 1.0)]), SR)
    det = WindowedDetector(level_scorer, sr=SR, win_s=1.0, hop_s=1.0)
    spans = det.score(audio, threshold=0.5).spans
    assert [(s.start_s, s.end_s) for s in spans] == [(3.0, 5.0), (8.0, 9.0)]
    assert det.score(audio).spans == []  # no threshold, no spans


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
    threshold = stage.calibrate(calibration, fpr=0.05)
    assert threshold == stage.threshold
    flagged_genuine = sum(stage.run(a)[0].flagged for a in calibration)
    assert flagged_genuine <= 1  # 5% of 20
    finding = stage.run(fake(99))[0]
    assert finding.flagged and finding.detail["spans"]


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


def test_evaluate_labeled_reports_overall_and_per_group(tmp_path):
    items = read_manifest(write_set(tmp_path))
    assert len(items) == 13 and sum(i.positive for i in items) == 7
    stage = SpoofStage(hf_ratio_scorer, win_s=2.0)
    results, skipped = evaluate_labeled(
        stage.score, items, {"clean": identity, "lowpass 4 kHz": lowpass(4000)})
    assert set(results) == {ALL, "seen", "unseen"} and skipped == ["only_positives"]
    assert results[ALL][0].eer == 0.0 and (results[ALL][0].n_pos, results[ALL][0].n_neg) == (7, 6)
    assert results["unseen"][0].n_pos == 3
    assert results[ALL][1].eer > 0.25


def test_manifest_errors_are_specific(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("path,label\na.wav,maybe\n")
    with pytest.raises(ValueError, match="bad.csv:2"):
        read_manifest(bad)
    bad.write_text("file,label\na.wav,spoof\n")
    with pytest.raises(ValueError, match="path"):
        read_manifest(bad)
