"""Stackable transformations and saved recipes.

A chain is an ordered list of steps written as text:

    pitch=0.7,tempo=1.04,lowpass=6000,mp3=64k

It is shell-safe (no quotes needed), reads left to right, and round-trips:
`str(parse_chain(text))` is the canonical form. A `Chain` is itself a
`Degradation`, so it drops into every harness in this package as one more
row of a suite.

A recipe is a named chain with notes, saved as a small JSON file so a
candidate transformation can be auditioned on one track, tinkered with,
and then run against a whole catalog.
"""
from __future__ import annotations

import difflib
import json
import os
import re
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from scipy.signal import butter, fftconvolve, resample_poly, sosfilt

from . import degrade
from .degrade import Degradation
from .types import Audio

RECIPE_FORMAT = 1
_NAME = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_BITRATE = re.compile(r"^(\d{1,3})k$")
_HIGHPASS_LIMIT = 0.45   # of the sample rate


class ChainError(ValueError):
    """A chain or recipe that cannot be parsed, built or found."""


class ChainWarning(UserWarning):
    """A step that has no effect, or a reduced one, at the audio's sample rate."""


# --- steps that degrade.py does not have -------------------------------------

def _highpass(cutoff_hz: float) -> Degradation:
    def apply(audio: Audio) -> Audio:
        cutoff = min(cutoff_hz, _HIGHPASS_LIMIT * audio.sr)
        sos = butter(4, cutoff, btype="high", fs=audio.sr, output="sos")
        return Audio(sosfilt(sos, audio.samples).astype(np.float32), audio.sr)

    return apply


def _lowpass(cutoff_hz: float) -> Degradation:
    """Like degrade.lowpass, but a cutoff above Nyquist is a no-op instead of
    an error, so one recipe works on audio decoded at any rate."""

    def apply(audio: Audio) -> Audio:
        if cutoff_hz >= 0.5 * audio.sr:
            return audio
        return degrade.lowpass(cutoff_hz)(audio)

    return apply


def _gain(db: float) -> Degradation:
    def apply(audio: Audio) -> Audio:
        return Audio((audio.samples * 10 ** (db / 20)).astype(np.float32), audio.sr)

    return apply


def _reverb(rt60_s: float, wet: float = 0.3, seed: int = 0) -> Degradation:
    """Convolve with exponentially decaying noise: a plain room, `rt60_s`
    seconds to fall 60 dB, mixed 30% wet. Output length is unchanged."""

    def apply(audio: Audio) -> Audio:
        n = max(int(rt60_s * audio.sr), 1)
        t = np.arange(n) / audio.sr
        impulse = np.random.default_rng(seed).standard_normal(n) * 10 ** (-3 * t / rt60_s)
        impulse /= np.sqrt(np.sum(impulse**2)) + 1e-12
        tail = fftconvolve(audio.samples, impulse)[: len(audio.samples)]
        mixed = (1 - wet) * audio.samples + wet * tail
        peak = float(np.max(np.abs(mixed))) + 1e-12
        return Audio((mixed * min(1.0, 0.99 / peak)).astype(np.float32), audio.sr)

    return apply


def _bandlimit(rate_hz: float) -> Degradation:
    """Resample down to `rate_hz` and back: what a low-rate re-upload does."""

    def apply(audio: Audio) -> Audio:
        rate = int(round(rate_hz))
        if rate >= audio.sr:
            return audio
        g = int(np.gcd(rate, audio.sr))
        down = resample_poly(audio.samples, rate // g, audio.sr // g)
        up = resample_poly(down, audio.sr // g, rate // g)[: len(audio.samples)]
        return Audio(up.astype(np.float32), audio.sr)

    return apply


def _codec(name: str) -> Callable[[str], Degradation]:
    return lambda bitrate: degrade.codec(name, bitrate)


# --- registry ----------------------------------------------------------------

@dataclass(frozen=True)
class StepSpec:
    name: str
    build: Callable
    unit: str
    low: float | None = None
    high: float | None = None
    example: str = ""
    help: str = ""
    numeric: bool = True          # False: the value is a bitrate such as 64k
    # (value, sample rate) -> why the step does less than it says at that rate, or None
    limited: Callable[[float, int], str | None] | None = None

    def canonical(self, raw: str) -> str:
        """Validate one value and return its canonical text."""
        raw = raw.strip()
        if not self.numeric:
            match = _BITRATE.match(raw.lower())
            if not match:
                raise ChainError(f"{self.name}={raw}: expected a bitrate such as {self.example}")
            if not self.low <= int(match.group(1)) <= self.high:
                raise ChainError(
                    f"{self.name}={raw}: out of range, {self.low:g}k to {self.high:g}k"
                )
            return f"{int(match.group(1))}k"
        try:
            value = float(raw)
        except ValueError:
            raise ChainError(f"{self.name}={raw}: expected a number ({self.unit})") from None
        if not np.isfinite(value) or not self.low <= value <= self.high:
            raise ChainError(
                f"{self.name}={raw}: out of range, {self.low:g} to {self.high:g} {self.unit}"
            )
        return f"{value:g}"

    def make(self, value: str) -> Degradation:
        return self.build(float(value) if self.numeric else value)


def _above_nyquist(value: float, sr: int) -> str | None:
    return "has no effect" if value >= 0.5 * sr else None


def _at_or_above_rate(value: float, sr: int) -> str | None:
    return "has no effect" if int(round(value)) >= sr else None


def _highpass_clamped(value: float, sr: int) -> str | None:
    limit = _HIGHPASS_LIMIT * sr
    return f"is clamped to {limit:g} Hz" if value > limit else None


STEPS: dict[str, StepSpec] = {
    s.name: s
    for s in (
        StepSpec("pitch", degrade.pitch, "semitones", -12, 12, "0.7", "shift pitch, keep tempo"),
        StepSpec("tempo", degrade.tempo, "x", 0.5, 2.0, "1.04", "change tempo, keep pitch"),
        StepSpec("speed", degrade.speed, "x", 0.5, 2.0, "1.05", "play faster or slower: tempo and pitch together"),
        StepSpec("noise", degrade.noise, "dB SNR", -10, 80, "30", "add white noise at this signal-to-noise ratio"),
        StepSpec("lowpass", _lowpass, "Hz", 100, 24000, "6000", "remove content above this frequency",
                 limited=_above_nyquist),
        StepSpec("highpass", _highpass, "Hz", 20, 8000, "200", "remove content below this frequency",
                 limited=_highpass_clamped),
        StepSpec("bandlimit", _bandlimit, "Hz", 2000, 48000, "11025", "resample down to this rate and back",
                 limited=_at_or_above_rate),
        StepSpec("clip", degrade.clip, "of peak", 0.01, 1.0, "0.5", "hard-clip at this fraction of the peak"),
        StepSpec("gain", _gain, "dB", -40, 40, "-6", "scale the level"),
        StepSpec("reverb", _reverb, "s RT60", 0.05, 5.0, "0.4", "add a room, 30% wet"),
        # Outside these bounds ffmpeg quietly picks a bitrate it supports, so
        # the audio would not be what the label says.
        StepSpec("mp3", _codec("mp3"), "bitrate", 8, 320, "64k", "MP3 encode and decode (needs ffmpeg)",
                 numeric=False),
        StepSpec("opus", _codec("opus"), "bitrate", 6, 510, "24k", "Opus encode and decode (needs ffmpeg)",
                 numeric=False),
    )
}


def describe_steps() -> str:
    lines = []
    for spec in STEPS.values():
        span = (f"{spec.low:g} to {spec.high:g} {spec.unit}" if spec.numeric
                else f"{spec.low:g}k to {spec.high:g}k")
        lines.append(f"{spec.name + '=' + spec.example:<18}{span:<24}{spec.help}")
    return "\n".join(lines)


# --- chains ------------------------------------------------------------------

@dataclass(frozen=True)
class Step:
    name: str
    value: str  # canonical text

    def __str__(self) -> str:
        return f"{self.name}={self.value}"


class Chain:
    """An ordered stack of steps. Calling it applies them left to right."""

    def __init__(self, steps: tuple[Step, ...]):
        if not steps:
            raise ChainError("a chain needs at least one step")
        self.steps = tuple(steps)
        self._functions = [STEPS[s.name].make(s.value) for s in self.steps]
        self._warned: set[int] = set()

    def __call__(self, audio: Audio) -> Audio:
        if audio.sr not in self._warned:
            self._warned.add(audio.sr)
            for message in self.limits(audio.sr):
                warnings.warn(message, ChainWarning, stacklevel=2)
        for function in self._functions:
            audio = function(audio)
        return audio

    def limits(self, sr: int) -> list[str]:
        """Steps that do less than they say on audio at this sample rate,
        one message each. Filters adapt to the rate so that one recipe runs
        anywhere, and this is what keeps that from being silent."""
        messages = []
        for step in self.steps:
            check = STEPS[step.name].limited
            reason = check(float(step.value), sr) if check else None
            if reason:
                messages.append(f"{step} {reason} at {sr} Hz")
        return messages

    def is_noop(self, sr: int) -> bool:
        """True when every step has no effect at this sample rate, so the
        output equals the input."""
        return all(
            (check := STEPS[s.name].limited) is not None
            and check(float(s.value), sr) == "has no effect"
            for s in self.steps
        )

    def __str__(self) -> str:
        return ",".join(str(s) for s in self.steps)

    def __repr__(self) -> str:
        return f"Chain({str(self)!r})"

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Chain) and self.steps == other.steps

    def __hash__(self) -> int:
        return hash(self.steps)

    def __len__(self) -> int:
        return len(self.steps)

    def then(self, more: "Chain | str") -> "Chain":
        """This chain followed by another."""
        more = parse_chain(more) if isinstance(more, str) else more
        return Chain(self.steps + more.steps)

    def without_last(self) -> "Chain":
        return Chain(self.steps[:-1])


def parse_chain(text: str) -> Chain:
    """Parse `name=value,name=value`. `|` is accepted in place of the comma.
    A step may repeat, and order matters: `mp3=64k,pitch=1` re-encodes
    first and shifts second."""
    parts = [p.strip() for p in re.split(r"[,|]", text) if p.strip()]
    if not parts:
        raise ChainError("empty chain; write steps as name=value, e.g. pitch=0.7,tempo=1.04")
    steps = []
    for part in parts:
        name, sep, raw = part.partition("=")
        name = name.strip().lower()
        if not sep or not raw.strip():
            raise ChainError(f"{part!r}: write each step as name=value, e.g. pitch=0.7")
        if name not in STEPS:
            close = difflib.get_close_matches(name, STEPS, n=1)
            hint = f"; did you mean {close[0]}?" if close else ""
            raise ChainError(f"unknown step {name!r}{hint} Available: {', '.join(STEPS)}")
        steps.append(Step(name, STEPS[name].canonical(raw)))
    return Chain(tuple(steps))


# --- recipes -----------------------------------------------------------------

@dataclass(frozen=True)
class Recipe:
    name: str
    chain: Chain
    notes: str = ""

    def __call__(self, audio: Audio) -> Audio:
        return self.chain(audio)


def recipe_dir(directory: str | Path | None = None) -> Path:
    """`directory`, else `ACRLAB_RECIPE_DIR`, else `./recipes`."""
    return Path(directory or os.environ.get("ACRLAB_RECIPE_DIR") or "recipes").expanduser()


def _check_name(name: str) -> str:
    if not _NAME.match(name):
        raise ChainError(
            f"recipe name {name!r}: use lower-case letters, digits, '-' and '_', "
            "starting with a letter or digit"
        )
    return name


def save_recipe(
    recipe: Recipe, directory: str | Path | None = None, overwrite: bool = False
) -> Path:
    path = recipe_dir(directory) / f"{_check_name(recipe.name)}.json"
    if path.exists() and not overwrite:
        raise ChainError(f"recipe {recipe.name!r} already exists at {path}; pass overwrite to replace it")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "acrlab_recipe": RECIPE_FORMAT,
        "name": recipe.name,
        "chain": str(recipe.chain),
        "notes": recipe.notes,
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def load_recipe(name_or_path: str | Path, directory: str | Path | None = None) -> Recipe:
    """Load by name from the recipe directory, or from a path to a .json file."""
    candidate = Path(name_or_path)
    if candidate.suffix == ".json" or candidate.is_file():
        path = candidate
    else:
        path = recipe_dir(directory) / f"{_check_name(str(name_or_path))}.json"
    if not path.is_file():
        known = ", ".join(r.name for r in list_recipes(directory)) or "none saved yet"
        raise ChainError(f"no recipe at {path} (available: {known})")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return Recipe(
            _check_name(payload["name"]), parse_chain(payload["chain"]), str(payload.get("notes", ""))
        )
    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        raise ChainError(f"{path} is not a valid recipe file: {exc}") from exc


def list_recipes(directory: str | Path | None = None) -> list[Recipe]:
    """Every readable recipe in the directory, by name. Unreadable files
    are skipped: one bad file should not hide the rest."""
    folder = recipe_dir(directory)
    recipes = []
    for path in sorted(folder.glob("*.json")) if folder.is_dir() else []:
        try:
            recipes.append(load_recipe(path))
        except ChainError:
            continue
    return recipes
