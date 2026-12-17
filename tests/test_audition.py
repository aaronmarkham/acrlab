from pathlib import Path

import numpy as np
import pytest

from acrlab import cli
from acrlab.audio import load
from acrlab.playback import PlaybackUnavailable, player_command, write_wav
from acrlab.synth import make_track


def test_player_command_prefers_native_mac_player():
    command = player_command(
        "clip.wav", platform="darwin", finder=lambda name: f"/bin/{name}"
    )
    assert command == ["afplay", "clip.wav"]


def test_player_command_uses_ffplay_fallback():
    command = player_command(
        "clip.wav",
        platform="linux",
        finder=lambda name: "/bin/ffplay" if name == "ffplay" else None,
    )
    assert command == [
        "ffplay", "-nodisp", "-autoexit", "-loglevel", "error", "clip.wav"
    ]


def test_player_command_reports_missing_player():
    with pytest.raises(PlaybackUnavailable, match="no supported audio player"):
        player_command("clip.wav", platform="linux", finder=lambda _name: None)


def test_audition_plays_original_then_degraded(monkeypatch, capsys):
    played = []

    def capture(path):
        assert Path(path).exists()
        played.append(load(path))

    monkeypatch.setattr(cli, "play", capture)
    cli.main([
        "audition", "--effect", "speed +5%", "--duration", "0.5", "--no-interactive"
    ])

    assert len(played) == 2
    assert played[0].duration == pytest.approx(0.5, abs=0.01)
    assert played[1].duration < played[0].duration
    assert "Playing original" in capsys.readouterr().out


def test_audition_saves_original_and_degraded(monkeypatch, tmp_path):
    monkeypatch.setattr(cli, "play", lambda _path: None)
    cli.main([
        "audition",
        "--effect", "noise 10 dB",
        "--duration", "0.25",
        "--save-dir", str(tmp_path),
        "--no-interactive",
    ])

    saved = sorted(tmp_path.glob("*.wav"))
    assert [path.name for path in saved] == [
        "synthetic-0-noise-10-db.wav",
        "synthetic-0-original.wav",
    ]
    original, noisy = (load(tmp_path / name) for name in [
        "synthetic-0-original.wav", "synthetic-0-noise-10-db.wav"
    ])
    assert original.sr == noisy.sr
    assert not np.array_equal(original.samples, noisy.samples)


def test_list_effects_does_not_play(monkeypatch, capsys):
    monkeypatch.setattr(cli, "play", lambda _path: pytest.fail("playback should not run"))
    cli.main(["audition", "--list-effects"])
    output = capsys.readouterr().out
    assert "clean" in output
    assert "speed +5%" in output


def test_interactive_mode_selects_and_replays(monkeypatch, capsys):
    class InteractiveInput:
        @staticmethod
        def isatty():
            return True

    responses = iter(["1", "o", "d", "q"])
    played = []
    monkeypatch.setattr(cli.sys, "stdin", InteractiveInput())
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(responses))
    monkeypatch.setattr(cli, "play", lambda path: played.append(Path(path).name))

    cli.main(["audition", "--duration", "0.25"])

    assert played == ["original.wav", "degraded.wav", "original.wav", "degraded.wav"]
    assert "Choose a degradation" in capsys.readouterr().out


def test_demo_passes_selected_output_format(monkeypatch):
    captured = {}

    def capture(_references, _distractors, _fpr, _matcher, output_format):
        captured["format"] = output_format

    monkeypatch.setattr(cli, "_report", capture)
    cli.main(["demo", "--tracks", "1", "--format", "markdown"])

    assert captured == {"format": "markdown"}


def test_eval_dataset_uses_environment_root(monkeypatch, tmp_path):
    for index in range(6):
        write_wav(tmp_path / "nested" / f"track-{index}.wav", make_track(index, 0.25))

    captured = {}

    def capture(references, distractors, _fpr, matcher, output_format):
        captured.update(
            reference_ids=list(references),
            distractors=len(distractors),
            matcher=matcher,
            output_format=output_format,
        )

    monkeypatch.setenv("ACRLAB_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(cli, "_report", capture)
    cli.main([
        "eval-dataset", "--tracks", "2", "--seed", "7",
        "--matcher", "spectral", "--format", "markdown",
    ])

    expected_references, _ = cli._load_dataset(tmp_path, tracks=2, seed=7)
    assert captured == {
        "reference_ids": list(expected_references),
        "distractors": 2,
        "matcher": "spectral",
        "output_format": "markdown",
    }


def test_eval_fp_rejects_empty_audio_directories(tmp_path, capsys):
    references = tmp_path / "references"
    distractors = tmp_path / "distractors"
    references.mkdir()
    distractors.mkdir()

    with pytest.raises(SystemExit, match="2"):
        cli.main(["eval-fp", str(references), str(distractors)])

    assert f"no supported audio files in {references}" in capsys.readouterr().err
