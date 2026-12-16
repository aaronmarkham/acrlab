"""Synthetic 'music-like' audio so tests and the demo need no real catalog."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .types import Audio


def make_track(seed: int, duration_s: float = 30.0, sr: int = 8000) -> Audio:
    """Random note sequence with harmonics and decay. Deterministic per seed."""
    rng = np.random.default_rng(seed)
    n = int(duration_s * sr)
    out = np.zeros(n, dtype=np.float64)
    pos = 0
    while pos < n:
        length = int(rng.uniform(0.12, 0.5) * sr)
        t = np.arange(length) / sr
        envelope = np.exp(-t * rng.uniform(2, 8))
        for _ in range(rng.integers(1, 4)):  # a small chord
            f0 = 110 * 2 ** (rng.integers(0, 37) / 12)
            for k in range(1, 5):
                if f0 * k < sr / 2:
                    out[pos : pos + length] += (
                        (envelope * np.sin(2 * np.pi * f0 * k * t) / k)[: n - pos]
                    )
        pos += length
    out /= np.max(np.abs(out)) + 1e-12
    return Audio((0.8 * out).astype(np.float32), sr)


# --- compositions and performances -----------------------------------------
# A cover shares a composition with the original and little else: the key,
# tempo and instrument all change. `Song` holds the composition; `render`
# makes one performance of it.

_MAJOR = (0, 2, 4, 5, 7, 9, 11)
_RHYTHMS = ((1, 1, 1, 1), (2, 1, 1), (1, 1, 2), (0.5, 0.5, 1, 2), (1.5, 0.5, 2), (2, 2), (1, 0.5, 0.5, 2))


@dataclass(frozen=True)
class Song:
    """A composition: notes as (start beat, length in beats, MIDI pitch)."""

    notes: tuple[tuple[float, float, int], ...]
    beats: float


def _degree_to_midi(degree: int, key: int, octave_base: int) -> int:
    octave, step = divmod(degree, 7)
    return octave_base + key + 12 * octave + _MAJOR[step]


def make_song(seed: int, section_bars: int = 4) -> Song:
    """A small AABA tune: chords, a bass line and a melody in one major key."""
    rng = np.random.default_rng(seed)
    key = int(rng.integers(0, 12))
    sections = {}
    for name in "AB":
        bars = []
        for _ in range(section_bars):
            chord = int(rng.choice([0, 1, 2, 3, 4, 5]))        # scale degree of the root
            rhythm = _RHYTHMS[int(rng.integers(len(_RHYTHMS)))]
            degree = chord + int(rng.choice([0, 2, 4])) + 7    # start on a chord tone
            melody = []
            for length in rhythm:
                melody.append((length, degree))
                degree = int(np.clip(degree + rng.choice([-2, -1, -1, 1, 1, 2]), 4, 16))
            bars.append((chord, melody))
        sections[name] = bars
    notes: list[tuple[float, float, int]] = []
    beat = 0.0
    for name in "AABA":
        for chord, melody in sections[name]:
            for third in (0, 2, 4):                             # triad, held for the bar
                notes.append((beat, 4.0, _degree_to_midi(chord + third, key, 48)))
            for half in (0.0, 2.0):                             # bass on beats 1 and 3
                notes.append((beat + half, 2.0, _degree_to_midi(chord, key, 36)))
            at = beat
            for length, degree in melody:
                notes.append((at, float(length), _degree_to_midi(degree, key, 60)))
                at += length
            beat += 4.0
    return Song(tuple(notes), beat)


def render(
    song: Song,
    sr: int = 8000,
    bpm: float = 110.0,
    transpose: int = 0,
    timbre: int = 0,
) -> Audio:
    """One performance. `timbre` seeds the instrument: harmonic balance,
    decay and attack."""
    rng = np.random.default_rng(1_000_003 * (timbre + 1))
    harmonics = rng.uniform(0.2, 1.0, 6) / np.arange(1, 7) ** rng.uniform(0.5, 2.0)
    decay, attack = rng.uniform(1.0, 6.0), rng.uniform(0.005, 0.05)
    beat_s = 60.0 / bpm
    out = np.zeros(int(song.beats * beat_s * sr) + sr, dtype=np.float64)
    for start, length, midi in song.notes:
        f0 = 440.0 * 2 ** ((midi + transpose - 69) / 12)
        n = int(length * beat_s * sr)
        t = np.arange(n) / sr
        envelope = np.minimum(t / attack, 1.0) * np.exp(-decay * t)
        tone = sum(
            w * np.sin(2 * np.pi * f0 * (k + 1) * t)
            for k, w in enumerate(harmonics) if f0 * (k + 1) < 0.45 * sr
        )
        a = int(start * beat_s * sr)
        out[a : a + n] += envelope * tone
    out /= np.max(np.abs(out)) + 1e-12
    return Audio((0.8 * out).astype(np.float32), sr)


def make_cover(song: Song, seed: int, sr: int = 8000, bpm: float = 110.0) -> Audio:
    """A performance in another key, at another tempo, on another instrument."""
    rng = np.random.default_rng(7_919 * (seed + 1))
    transpose = int(rng.choice([-5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6]))
    return render(song, sr, bpm * rng.uniform(0.8, 1.25), transpose, timbre=seed + 1)
