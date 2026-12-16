"""Evasion-style transforms. Each takes Audio and returns Audio.

These mimic what uploaders do to dodge matching: add noise, band-limit,
clip, re-encode, speed up, or shift pitch and tempo independently.
"""
from __future__ import annotations

import functools
import shutil
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path
from typing import Callable

import numpy as np
import soundfile as sf
from scipy.signal import butter, istft, resample_poly, sosfilt, stft

from .types import Audio

Degradation = Callable[[Audio], Audio]

_N_FFT, _HOP = 1024, 256


def identity(audio: Audio) -> Audio:
    return audio


def noise(snr_db: float, seed: int = 0) -> Degradation:
    def apply(audio: Audio) -> Audio:
        rng = np.random.default_rng(seed)
        power = float(np.mean(audio.samples**2)) + 1e-12
        sigma = np.sqrt(power / 10 ** (snr_db / 10))
        noisy = audio.samples + rng.normal(0, sigma, len(audio.samples))
        return Audio(noisy.astype(np.float32), audio.sr)

    return apply


def lowpass(cutoff_hz: float) -> Degradation:
    def apply(audio: Audio) -> Audio:
        sos = butter(8, cutoff_hz, btype="low", fs=audio.sr, output="sos")
        return Audio(sosfilt(sos, audio.samples).astype(np.float32), audio.sr)

    return apply


def clip(level: float) -> Degradation:
    def apply(audio: Audio) -> Audio:
        peak = float(np.max(np.abs(audio.samples))) + 1e-12
        limit = level * peak
        return Audio(np.clip(audio.samples, -limit, limit).astype(np.float32), audio.sr)

    return apply


def _resample_by(samples: np.ndarray, factor: float) -> np.ndarray:
    """Return samples shortened by `factor` (factor > 1 means fewer samples)."""
    frac = Fraction(1 / factor).limit_denominator(200)
    return resample_poly(samples, frac.numerator, frac.denominator)


def speed(factor: float) -> Degradation:
    """Play back `factor` times faster. Shifts tempo and pitch together,
    like a sped-up or 'nightcore' re-upload."""

    def apply(audio: Audio) -> Audio:
        return Audio(_resample_by(audio.samples, factor).astype(np.float32), audio.sr)

    return apply


def _time_stretch(samples: np.ndarray, rate: float) -> np.ndarray:
    """Phase-vocoder time stretch. rate > 1 is faster (shorter), pitch kept."""
    if len(samples) < 2 * _N_FFT:
        return samples
    _, _, spec = stft(samples, nperseg=_N_FFT, noverlap=_N_FFT - _HOP)
    n_bins, n_frames = spec.shape
    steps = np.arange(0, n_frames - 1, rate)
    expected = np.linspace(0, np.pi * _HOP, n_bins)  # per-hop phase advance per bin
    padded = np.pad(spec, ((0, 0), (0, 2)))
    phase = np.angle(spec[:, 0])
    out = np.empty((n_bins, len(steps)), dtype=complex)
    for k, step in enumerate(steps):
        i = int(step)
        frac = step - i
        a, b = padded[:, i], padded[:, i + 1]
        out[:, k] = ((1 - frac) * np.abs(a) + frac * np.abs(b)) * np.exp(1j * phase)
        delta = np.angle(b) - np.angle(a) - expected
        delta -= 2 * np.pi * np.round(delta / (2 * np.pi))
        phase = phase + expected + delta
    _, stretched = istft(out, nperseg=_N_FFT, noverlap=_N_FFT - _HOP)
    return stretched


def tempo(factor: float) -> Degradation:
    """Change tempo by `factor` and leave pitch alone."""

    def apply(audio: Audio) -> Audio:
        return Audio(_time_stretch(audio.samples, factor).astype(np.float32), audio.sr)

    return apply


def pitch(semitones: float) -> Degradation:
    """Shift pitch by `semitones` and leave tempo alone."""

    def apply(audio: Audio) -> Audio:
        factor = 2 ** (semitones / 12)
        stretched = _time_stretch(audio.samples, 1 / factor)
        return Audio(_resample_by(stretched, factor).astype(np.float32), audio.sr)

    return apply


_ENCODERS = {"mp3": ("libmp3lame", "mp3"), "opus": ("libopus", "ogg")}


@functools.cache
def codec_available(name: str) -> bool:
    if name not in _ENCODERS or not shutil.which("ffmpeg"):
        return False
    listing = subprocess.run(
        ["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True
    ).stdout
    return _ENCODERS[name][0] in listing


def codec(name: str, bitrate: str) -> Degradation:
    """Lossy encode/decode round-trip through ffmpeg ('mp3' or 'opus')."""
    encoder, ext = _ENCODERS[name]

    def apply(audio: Audio) -> Audio:
        if not codec_available(name):
            raise RuntimeError(f"ffmpeg with {encoder} is required for the {name} round-trip")
        with tempfile.TemporaryDirectory() as tmp:
            src, enc, dst = (Path(tmp) / n for n in ("in.wav", f"enc.{ext}", "out.wav"))
            sf.write(src, audio.samples, audio.sr)
            quiet = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"]
            subprocess.run([*quiet, "-i", src, "-c:a", encoder, "-b:a", bitrate, enc], check=True)
            subprocess.run([*quiet, "-i", enc, "-ar", str(audio.sr), "-ac", "1", dst], check=True)
            samples, _ = sf.read(dst, dtype="float32")
        return Audio(samples, audio.sr)

    return apply


def spoof_suite() -> dict[str, Degradation]:
    """A short suite for model-backed detectors, where every row costs a
    full model pass per file: the edits that most often strip the cues a
    synthetic-audio detector relies on."""
    suite: dict[str, Degradation] = {"clean": identity}
    if codec_available("mp3"):
        suite["mp3 32k"] = codec("mp3", "32k")
    if codec_available("opus"):
        suite["opus 16k"] = codec("opus", "16k")
    suite.update({"noise 10 dB": noise(10), "lowpass 4 kHz": lowpass(4000)})
    return suite


def version_suite() -> dict[str, Degradation]:
    """A short suite for version identification. The pitch, tempo and speed
    rows are the ones that break recording-level matching; a version-ID
    system should barely notice them."""
    suite: dict[str, Degradation] = {"clean": identity}
    if codec_available("mp3"):
        suite["mp3 32k"] = codec("mp3", "32k")
    suite.update({
        "noise 10 dB": noise(10),
        "lowpass 2 kHz": lowpass(2000),
        "pitch +1 st": pitch(1.0),
        "tempo +10%": tempo(1.10),
        "speed +10%": speed(1.10),
    })
    return suite


def default_suite() -> dict[str, Degradation]:
    """The standard table. Codec rows appear only when ffmpeg supports them."""
    suite: dict[str, Degradation] = {
        "clean": identity,
        "noise 10 dB": noise(10),
        "noise 0 dB": noise(0),
        "lowpass 2 kHz": lowpass(2000),
        "hard clipping 30% peak": clip(0.3),
    }
    if codec_available("mp3"):
        suite["mp3 32k"] = codec("mp3", "32k")
    if codec_available("opus"):
        suite["opus 16k"] = codec("opus", "16k")
    suite.update(
        {
            "speed +2%": speed(1.02),
            "speed +5%": speed(1.05),
            "speed +10%": speed(1.10),
            "tempo +5%": tempo(1.05),
            "tempo +10%": tempo(1.10),
            "pitch +0.5 st": pitch(0.5),
            "pitch +1 st": pitch(1.0),
        }
    )
    return suite
