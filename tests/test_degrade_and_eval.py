import numpy as np
import pytest

from acrlab import FingerprintIndex
from acrlab.audio import crop
from acrlab.degrade import codec, codec_available, default_suite, identity, noise, pitch, tempo
from acrlab.evaluate import (
    Row,
    evaluate_detector,
    evaluate_fingerprinter,
    format_table,
    format_terminal_table,
    stage_scorer,
)
from acrlab.stages import FingerprintStage
from acrlab.synth import make_track
from acrlab.types import Audio

SR = 8000


def sine(freq, seconds=3.0):
    t = np.arange(int(seconds * SR)) / SR
    return Audio((0.5 * np.sin(2 * np.pi * freq * t)).astype(np.float32), SR)


def dominant_hz(audio):
    spectrum = np.abs(np.fft.rfft(audio.samples))
    return np.fft.rfftfreq(len(audio.samples), 1 / audio.sr)[np.argmax(spectrum)]


def test_pitch_moves_frequency_and_keeps_duration():
    out = pitch(12)(sine(440))
    assert abs(dominant_hz(out) - 880) < 10
    assert abs(out.duration - 3.0) < 0.15


def test_tempo_moves_duration_and_keeps_frequency():
    out = tempo(1.25)(sine(440))
    assert abs(dominant_hz(out) - 440) < 5
    assert abs(out.duration - 3.0 / 1.25) < 0.15


@pytest.mark.parametrize("name,bitrate", [("mp3", "32k"), ("opus", "16k")])
def test_codec_round_trip_keeps_content(name, bitrate):
    if not codec_available(name):
        pytest.skip(f"ffmpeg has no {name} encoder")
    out = codec(name, bitrate)(sine(440))
    assert out.sr == SR
    assert abs(dominant_hz(out) - 440) < 5
    assert abs(out.duration - 3.0) < 0.2


def test_evaluate_detector_with_any_scorer():
    # Toy detector: loudness. Separable when clean, useless once hard
    # clipping flattens both classes to the same level.
    rng = np.random.default_rng(0)
    loud = [Audio(rng.normal(0, 0.3, SR).astype(np.float32), SR) for _ in range(20)]
    quiet = [Audio(rng.normal(0, 0.1, SR).astype(np.float32), SR) for _ in range(20)]
    rms = lambda a: float(np.sqrt(np.mean(a.samples**2)))  # noqa: E731
    rows = evaluate_detector(rms, loud, quiet, {"clean": identity, "hard clip": lambda a: Audio(np.sign(a.samples), a.sr)})
    assert rows[0].eer == 0.0 and rows[0].top1 is None
    assert rows[1].eer > 0.2
    assert "top-1" not in format_table(rows)


def test_stage_scorer_wraps_a_stage():
    index = FingerprintIndex()
    track = make_track(1, duration_s=20)
    index.add("known", track)
    scorer = stage_scorer(FingerprintStage(index), label="known")
    assert scorer(noise(10)(crop(track, 4.0, 5.0))) > 20
    assert scorer(crop(make_track(2, duration_s=20), 4.0, 5.0)) < 10


def test_default_suite_has_new_rows():
    suite = default_suite()
    assert {"tempo +5%", "pitch +1 st", "speed +5%", "hard clipping 30% peak"} <= set(suite)
    assert "clip 30%" not in suite


def test_terminal_table_highlights_strength_and_failure():
    rows = [
        Row("clean", 0.0, 1.0, 40, 40, top1=1.0),
        Row("pitch +0.5 st", 0.34, 0.33, 40, 40, top1=0.57),
        Row("speed +5%", 0.49, 0.0, 40, 40, top1=0.05),
    ]

    output = format_terminal_table(rows)

    assert "Clean" in output and "100% ██████████" in output
    assert "Pitch · +0.5 semitone" in output
    assert "● strong" in output and "● degraded" in output and "● broken" in output
    assert "Summary: 1 strong · 1 degraded · 1 broken" in output
    assert "Weakest transformation: Speed · +5%" in output
    assert "\033[" not in output


def test_terminal_table_omits_identification_column_for_detector():
    rows = [Row("clean", 0.05, 0.9, 20, 20)]

    output = format_terminal_table(rows, color=True)

    assert "Top-1 match" not in output
    assert "\033[32m● strong\033[0m" in output


def test_evaluators_reject_empty_inputs_without_numpy_warnings():
    audio = sine(440)
    with pytest.raises(ValueError, match="positives are empty"):
        evaluate_detector(lambda _audio: 0.0, [], [audio], {"clean": identity})
    with pytest.raises(ValueError, match="negatives are empty"):
        evaluate_detector(lambda _audio: 0.0, [audio], [], {"clean": identity})
    with pytest.raises(ValueError, match="references are empty"):
        evaluate_fingerprinter(FingerprintIndex(), {}, [audio], {"clean": identity})
    with pytest.raises(ValueError, match="distractors are empty"):
        evaluate_fingerprinter(FingerprintIndex(), {"track": audio}, [], {"clean": identity})


def test_terminal_and_markdown_tables_render_unavailable_metrics():
    row = Row("clean", float("nan"), float("nan"), 0, 0, top1=float("nan"))

    terminal = format_terminal_table([row])
    markdown = format_table([row])

    assert "● unavailable" in terminal
    assert "Summary: 0 strong · 0 degraded · 0 broken · 1 unavailable" in terminal
    assert "Weakest transformation: unavailable" in terminal
    assert "n/a" in terminal
    assert "| clean | n/a | n/a | n/a |" in markdown


def test_detector_keeps_other_rows_when_one_degradation_is_unscorable():
    def scorer(audio):
        return float("nan") if not np.any(audio.samples) else float(np.mean(np.abs(audio.samples)))

    positives = [sine(440), sine(660)]
    negatives = [sine(220), sine(330)]
    suite = {
        "clean": identity,
        "silenced": lambda audio: Audio(np.zeros_like(audio.samples), audio.sr),
    }

    clean, silenced = evaluate_detector(scorer, positives, negatives, suite)

    assert np.isfinite(clean.eer)
    assert (silenced.n_pos, silenced.n_neg) == (0, 0)
    assert np.isnan(silenced.eer) and np.isnan(silenced.recall_at_fpr)
    assert "● unavailable" in format_terminal_table([clean, silenced])
