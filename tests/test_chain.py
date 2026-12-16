"""Stackable transformations and saved recipes."""
import json
from pathlib import Path

import numpy as np
import pytest

from acrlab import FingerprintIndex, cli
from acrlab.audio import crop, load
from acrlab.chain import (
    STEPS,
    Chain,
    ChainError,
    ChainWarning,
    Recipe,
    describe_steps,
    list_recipes,
    load_recipe,
    parse_chain,
    save_recipe,
)
from acrlab.degrade import codec_available, identity, pitch, tempo
from acrlab.evaluate import evaluate_fingerprinter
from acrlab.synth import make_track
from acrlab.types import Audio

REPO_RECIPES = Path(__file__).resolve().parents[1] / "recipes"


@pytest.fixture(scope="module")
def track():
    return make_track(3, duration_s=4.0)


# --- parsing -----------------------------------------------------------------

def test_parse_canonicalises_and_round_trips():
    chain = parse_chain(" Pitch = +0.70 | tempo=1.040 , lowpass=6000.0,mp3=64K ")
    assert str(chain) == "pitch=0.7,tempo=1.04,lowpass=6000,mp3=64k"
    assert parse_chain(str(chain)) == chain and len(chain) == 4
    assert repr(chain) == "Chain('pitch=0.7,tempo=1.04,lowpass=6000,mp3=64k')"
    assert hash(chain) == hash(parse_chain(str(chain)))


@pytest.mark.parametrize("text,message", [
    ("", "empty chain"),
    (" , ", "empty chain"),
    ("pitch", "name=value"),
    ("pitch=", "name=value"),
    ("flange=2", "unknown step 'flange'"),
    ("pich=1", "did you mean pitch"),
    ("pitch=fast", "expected a number"),
    ("pitch=40", "out of range, -12 to 12 semitones"),
    ("tempo=nan", "out of range"),
    ("mp3=64", "expected a bitrate such as 64k"),
    ("mp3=fast", "expected a bitrate"),
    ("mp3=0k", "out of range, 8k to 320k"),
    ("mp3=999k", "out of range, 8k to 320k"),
    ("opus=5k", "out of range, 6k to 510k"),
])
def test_parse_errors_name_the_problem(text, message):
    with pytest.raises(ChainError, match=message):
        parse_chain(text)


def test_steps_repeat_and_order_matters(track):
    assert str(parse_chain("noise=20,noise=20")) == "noise=20,noise=20"
    filtered_then_clipped = parse_chain("lowpass=800,clip=0.2")(track)
    clipped_then_filtered = parse_chain("clip=0.2,lowpass=800")(track)
    assert not np.allclose(filtered_then_clipped.samples, clipped_then_filtered.samples, atol=1e-3)


def test_chain_is_the_composition_of_its_steps(track):
    chain = parse_chain("pitch=1,tempo=1.1")
    expected = tempo(1.1)(pitch(1.0)(track))
    np.testing.assert_array_equal(chain(track).samples, expected.samples)


def test_then_and_without_last():
    base = parse_chain("pitch=0.5")
    longer = base.then("tempo=1.03").then(parse_chain("noise=30"))
    assert str(longer) == "pitch=0.5,tempo=1.03,noise=30"
    assert str(longer.without_last()) == "pitch=0.5,tempo=1.03"
    assert str(base) == "pitch=0.5"                       # chains are immutable
    with pytest.raises(ChainError, match="at least one step"):
        base.without_last()


# --- steps -------------------------------------------------------------------

@pytest.mark.parametrize("name", sorted(STEPS))
def test_every_step_runs_at_its_documented_example(name):
    track = make_track(3, duration_s=2.0, sr=32000)   # wide enough for every filter to bite
    spec = STEPS[name]
    if not spec.numeric and not codec_available(name):
        pytest.skip(f"ffmpeg has no {name} encoder")
    out = parse_chain(f"{name}={spec.example}")(track)
    assert out.sr == track.sr and np.isfinite(out.samples).all() and len(out.samples) > 0
    assert out.samples.dtype == np.float32
    assert not np.array_equal(out.samples, track.samples)
    assert name in describe_steps()


def test_length_preserving_steps_keep_the_length(track):
    for text in ("reverb=1.5", "bandlimit=4000", "highpass=300", "gain=6", "lowpass=2000"):
        assert len(parse_chain(text)(track).samples) == len(track.samples), text


def test_filters_adapt_to_the_sample_rate(track):
    """One recipe has to work on audio decoded at 8 kHz and at 16 kHz."""
    with pytest.warns(ChainWarning):
        np.testing.assert_array_equal(parse_chain("lowpass=6000")(track).samples, track.samples)
    with pytest.warns(ChainWarning):
        np.testing.assert_array_equal(parse_chain("bandlimit=16000")(track).samples, track.samples)
    with pytest.warns(ChainWarning):
        assert np.isfinite(parse_chain("highpass=8000")(track).samples).all()
    wide = Audio(np.random.default_rng(0).normal(0, 0.1, 32000).astype(np.float32), 16000)
    assert not np.array_equal(parse_chain("lowpass=6000")(wide).samples, wide.samples)


def test_filters_do_what_they_say():
    sr = 8000
    t = np.arange(2 * sr) / sr
    low, high = np.sin(2 * np.pi * 200 * t), np.sin(2 * np.pi * 3000 * t)
    mix = Audio((0.4 * low + 0.4 * high).astype(np.float32), sr)

    def level(audio, hz):
        spectrum = np.abs(np.fft.rfft(audio.samples))
        return spectrum[int(hz * len(audio.samples) / sr)]

    for text, kept, removed in (("lowpass=1000", 200, 3000), ("highpass=1000", 3000, 200),
                                ("bandlimit=2000", 200, 3000)):
        out = parse_chain(text)(mix)
        assert level(out, kept) > 0.7 * level(mix, kept), text
        assert level(out, removed) < 0.05 * level(mix, removed), text
    assert parse_chain("gain=-6")(mix).samples.std() == pytest.approx(mix.samples.std() * 10 ** (-6 / 20), rel=1e-4)


def test_limited_steps_are_reported_not_silent(track):
    """A step that does nothing at the audio's rate must say so: otherwise a
    row identical to clean reads as 'robust to a 6 kHz low-pass'."""
    chain = parse_chain("lowpass=6000,bandlimit=11025")
    assert chain.limits(8000) == ["lowpass=6000 has no effect at 8000 Hz",
                                  "bandlimit=11025 has no effect at 8000 Hz"]
    assert chain.is_noop(8000) and chain.limits(32000) == [] and not chain.is_noop(32000)
    mixed = parse_chain("pitch=1,lowpass=6000,highpass=5000")
    assert mixed.limits(8000) == ["lowpass=6000 has no effect at 8000 Hz",
                                  "highpass=5000 is clamped to 3600 Hz at 8000 Hz"]
    assert not mixed.is_noop(8000)                        # pitch still runs
    assert parse_chain("lowpass=4000").limits(8000) != []  # at Nyquist exactly: nothing left to remove
    assert parse_chain("lowpass=3999").limits(8000) == []
    assert parse_chain("bandlimit=8000").limits(8000) != []
    assert parse_chain("pitch=1,mp3=64k").limits(8000) == []

    with pytest.warns(ChainWarning, match="has no effect at 8000 Hz") as caught:
        chain(track)
    assert len(caught) == 2
    import warnings as std_warnings
    with std_warnings.catch_warnings():
        std_warnings.simplefilter("error")                 # second call at the same rate is quiet
        chain(track)
        parse_chain("pitch=1")(track)


def test_reverb_adds_a_tail_without_clipping():
    click = np.zeros(8000, dtype=np.float32)
    click[100] = 0.9
    wet = parse_chain("reverb=0.5")(Audio(click, 8000)).samples
    assert np.abs(wet[101:4000]).sum() > 0 and np.abs(wet).max() <= 1.0
    assert np.abs(wet[6000:]).max() < 0.01 * np.abs(wet[101:1000]).max()   # it decays


# --- recipes -----------------------------------------------------------------

def test_recipe_save_load_list(tmp_path):
    recipe = Recipe("pitch-nudge", parse_chain("pitch=0.5,tempo=1.03"), "barely audible")
    path = save_recipe(recipe, tmp_path)
    assert json.loads(path.read_text()) == {
        "acrlab_recipe": 1, "name": "pitch-nudge",
        "chain": "pitch=0.5,tempo=1.03", "notes": "barely audible",
    }
    assert load_recipe("pitch-nudge", tmp_path) == recipe
    assert load_recipe(path) == recipe                          # by path too
    save_recipe(Recipe("a2", parse_chain("noise=30")), tmp_path)
    (tmp_path / "broken.json").write_text("{not json")
    (tmp_path / "old.json").write_text(json.dumps({"name": "old", "chain": "flange=2"}))
    assert [r.name for r in list_recipes(tmp_path)] == ["a2", "pitch-nudge"]
    assert list_recipes(tmp_path / "missing") == []


def test_recipe_is_not_overwritten_by_accident(tmp_path):
    save_recipe(Recipe("mine", parse_chain("pitch=1")), tmp_path)
    with pytest.raises(ChainError, match="already exists"):
        save_recipe(Recipe("mine", parse_chain("pitch=2")), tmp_path)
    assert str(load_recipe("mine", tmp_path).chain) == "pitch=1"
    save_recipe(Recipe("mine", parse_chain("pitch=2")), tmp_path, overwrite=True)
    assert str(load_recipe("mine", tmp_path).chain) == "pitch=2"


@pytest.mark.parametrize("name", ["", "Has Space", "../escape", "UPPER", "-lead", "a" * 65])
def test_recipe_names_are_restricted(name, tmp_path):
    with pytest.raises(ChainError, match="recipe name"):
        save_recipe(Recipe(name, parse_chain("pitch=1")), tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_recipe_load_errors(tmp_path, monkeypatch):
    save_recipe(Recipe("one", parse_chain("pitch=1")), tmp_path)
    with pytest.raises(ChainError, match="available: one"):
        load_recipe("two", tmp_path)
    (tmp_path / "bad.json").write_text("[]")
    with pytest.raises(ChainError, match="not a valid recipe"):
        load_recipe(tmp_path / "bad.json")
    monkeypatch.setenv("ACRLAB_RECIPE_DIR", str(tmp_path))
    assert load_recipe("one").name == "one"                     # environment default


def test_recipe_applies_like_its_chain(track):
    recipe = Recipe("r", parse_chain("gain=-6"))
    np.testing.assert_array_equal(recipe(track).samples, recipe.chain(track).samples)


def test_bundled_recipes_load_and_run(track):
    recipes = list_recipes(REPO_RECIPES)
    assert {"nightcore", "pitch-nudge", "phone-rip"} <= {r.name for r in recipes}
    assert all(r.notes for r in recipes)
    for recipe in recipes:
        if any(not STEPS[s.name].numeric and not codec_available(s.name) for s in recipe.chain.steps):
            continue
        assert np.isfinite(recipe(track).samples).all()


# --- harness -----------------------------------------------------------------

def test_a_chain_is_one_more_row_in_the_harness():
    refs = {f"t{i}": make_track(i, duration_s=15) for i in range(5)}
    distractors = [make_track(100 + i, duration_s=15) for i in range(5)]
    index = FingerprintIndex()
    for track_id, audio in refs.items():
        index.add(track_id, audio)
    chain = parse_chain("pitch=1,tempo=1.05")
    rows = evaluate_fingerprinter(index, refs, distractors, {"clean": identity, str(chain): chain})
    assert [r.degradation for r in rows] == ["clean", "pitch=1,tempo=1.05"]
    assert rows[0].top1 == 1.0 and rows[1].top1 < 0.5           # the stack defeats landmark matching


# --- CLI ---------------------------------------------------------------------

def test_cli_recipe_save_list_show(tmp_path, capsys):
    directory = ["--recipe-dir", str(tmp_path)]
    cli.main(["recipe", "save", "nudge", "pitch=0.50,tempo=1.03", "--notes", "subtle", *directory])
    assert "Saved recipe nudge: pitch=0.5,tempo=1.03" in capsys.readouterr().out
    cli.main(["recipe", "list", *directory])
    assert "nudge" in capsys.readouterr().out
    cli.main(["recipe", "show", "nudge", *directory])
    assert "chain: pitch=0.5,tempo=1.03\nnotes: subtle" in capsys.readouterr().out
    cli.main(["recipe", "steps"])
    assert "reverb=0.4" in capsys.readouterr().out
    cli.main(["recipe", "list", "--recipe-dir", str(tmp_path / "none")])
    assert "No recipes in" in capsys.readouterr().out
    for bad in (["recipe", "save", "nudge", "pitch=1", *directory],      # exists
                ["recipe", "save", "x", "flange=1", *directory],
                ["recipe", "save", "x", *directory],
                ["recipe", "show", *directory],
                ["recipe", "show", "missing", *directory]):
        with pytest.raises(SystemExit):
            cli.main(bad)
    cli.main(["recipe", "save", "nudge", "pitch=1", "--force", *directory])
    assert str(load_recipe("nudge", tmp_path).chain) == "pitch=1"


def test_cli_evaluates_a_chain_or_a_recipe_at_scale(tmp_path, capsys):
    save_recipe(Recipe("nudge", parse_chain("pitch=1,tempo=1.05")), tmp_path)
    cli.main(["demo", "--tracks", "4", "--format", "markdown", "--chain", "pitch=1,tempo=1.05"])
    by_chain = capsys.readouterr().out
    assert "| clean |" in by_chain and "| pitch=1,tempo=1.05 |" in by_chain
    assert by_chain.count("\n| ") == 3                           # header, clean, candidate: nothing else
    cli.main(["demo", "--tracks", "4", "--format", "markdown",
              "--recipe", "nudge", "--recipe-dir", str(tmp_path)])
    by_recipe = capsys.readouterr().out
    assert "| nudge |" in by_recipe
    assert by_recipe.splitlines()[-1].split("|")[2:] == by_chain.splitlines()[-1].split("|")[2:]
    cli.main(["demo", "--tracks", "4", "--chain", "pitch=1"])     # terminal format accepts it too
    assert "Pitch=1" in capsys.readouterr().out
    for bad in (["demo", "--chain", "pitch=99"],
                ["demo", "--chain", "pitch=1", "--recipe", "nudge", "--recipe-dir", str(tmp_path)],
                ["demo", "--recipe", "missing", "--recipe-dir", str(tmp_path)]):
        with pytest.raises(SystemExit):
            cli.main(bad)


def test_report_is_called_as_before_without_a_candidate(monkeypatch):
    calls = []
    monkeypatch.setattr(cli, "_report", lambda *args, **kwargs: calls.append((len(args), kwargs)))
    cli.main(["demo", "--tracks", "1"])
    cli.main(["demo", "--tracks", "1", "--chain", "pitch=1"])
    assert calls[0] == (5, {})
    assert list(calls[1][1]) == ["candidate"]
    name, chain = calls[1][1]["candidate"]
    assert name == "pitch=1" and str(chain) == "pitch=1"


def test_cli_labels_and_warns_about_limited_steps(capsys, tmp_path):
    """The synthetic demo audio is 8 kHz, where a 6 kHz low-pass does nothing."""
    cli.main(["demo", "--tracks", "3", "--format", "markdown", "--chain", "lowpass=6000"])
    out, err = capsys.readouterr()
    assert "| lowpass=6000 (no-op at 8 kHz) |" in out
    assert err.count("acrlab: warning: lowpass=6000 has no effect at 8000 Hz") == 1

    cli.main(["demo", "--tracks", "3", "--format", "markdown",
              "--chain", "pitch=1,bandlimit=11025,highpass=5000"])
    out, err = capsys.readouterr()
    assert "(bandlimit=11025, highpass=5000 limited at 8 kHz) |" in out
    assert "bandlimit=11025 has no effect" in err and "highpass=5000 is clamped to 3600 Hz" in err

    cli.main(["demo", "--tracks", "3", "--format", "markdown", "--chain", "lowpass=2000"])
    out, err = capsys.readouterr()
    assert "| lowpass=2000 |" in out and "warning" not in err

    monkey_play = []
    import acrlab.cli as cli_module
    original_play = cli_module.play
    cli_module.play = lambda path: monkey_play.append(path)
    try:
        cli.main(["audition", "--chain", "lowpass=6000", "--duration", "0.5", "--no-interactive"])
    finally:
        cli_module.play = original_play
    assert "lowpass=6000 has no effect at 8000 Hz" in capsys.readouterr().err


def test_audition_plays_a_chain_and_saves_it(monkeypatch, tmp_path, capsys):
    played = []
    monkeypatch.setattr(cli, "play", lambda path: played.append(load(path)))
    cli.main(["audition", "--chain", "speed=1.25,gain=-6", "--duration", "0.8", "--no-interactive",
              "--save-recipe", "fast", "--recipe-dir", str(tmp_path), "--save-dir", str(tmp_path)])
    assert played[1].duration == pytest.approx(0.8 / 1.25, abs=0.02)
    assert str(load_recipe("fast", tmp_path).chain) == "speed=1.25,gain=-6"
    assert (tmp_path / "synthetic-0-speed-1-25-gain-6.wav").exists()
    cli.main(["audition", "--recipe", "fast", "--recipe-dir", str(tmp_path),
              "--duration", "0.8", "--no-interactive"])
    assert "Playing fast" in capsys.readouterr().out
    for bad in (["audition", "--chain", "pitch=1", "--effect", "speed +5%", "--no-interactive"],
                ["audition", "--effect", "speed +5%", "--save-recipe", "x", "--no-interactive",
                 "--recipe-dir", str(tmp_path)],
                ["audition", "--chain", "bogus=1", "--no-interactive"],
                ["audition", "--chain", "pitch=1", "--save-recipe", "fast", "--no-interactive",
                 "--recipe-dir", str(tmp_path)]):                         # exists, no --force
        with pytest.raises(SystemExit):
            cli.main(bad)


def test_audition_tinker_loop(monkeypatch, tmp_path, capsys):
    """Set a chain, add to it, drop a step, survive a typo, save the result."""
    class Tty:
        @staticmethod
        def isatty():
            return True

    answers = iter([
        "c speed=1.5",          # replace the chain
        "+ gain=-6",            # stack another step
        "+",                    # prompt for the steps instead
        "noise=20",
        "+ flange=3",           # typo: reported, chain unchanged
        "-",                    # drop noise
        "w keeper",             # save under a name
        "d", "q",
    ])
    durations = []
    monkeypatch.setattr(cli.sys, "stdin", Tty())
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(answers))
    monkeypatch.setattr(cli, "play", lambda path: durations.append(round(load(path).duration, 2)))
    cli.main(["audition", "--chain", "pitch=0.5", "--duration", "1.2", "--recipe-dir", str(tmp_path)])

    output = capsys.readouterr().out
    assert str(load_recipe("keeper", tmp_path).chain) == "speed=1.5,gain=-6"
    assert "unknown step 'flange'" in output
    assert "chain: speed=1.5,gain=-6,noise=20" in output
    # original, pitch; then speed x3 re-renders (0.8 s each), drop, replay
    assert durations == pytest.approx([1.2, 1.2, 0.8, 0.8, 0.8, 0.8, 0.8], abs=0.02)


def test_tinker_loop_starts_from_a_preset_too(monkeypatch, tmp_path, capsys):
    class Tty:
        @staticmethod
        def isatty():
            return True

    answers = iter(["w", "-", "c tempo=1.1", "w", "from-preset", "w from-preset", "n", "q"])
    monkeypatch.setattr(cli.sys, "stdin", Tty())
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(answers))
    monkeypatch.setattr(cli, "play", lambda path: None)
    cli.main(["audition", "--effect", "noise 10 dB", "--duration", "0.5",
              "--recipe-dir", str(tmp_path)])
    output = capsys.readouterr().out
    assert "Presets are not chains" in output and "Nothing to drop" in output
    assert str(load_recipe("from-preset", tmp_path).chain) == "tempo=1.1"
    assert "already exists" in output                            # second save declined
