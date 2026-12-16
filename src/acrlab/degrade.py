"""Evasion-style transforms. Each takes Audio and returns Audio.

These mimic what uploaders do to dodge matching: add noise, band-limit,
speed up or slow down, clip. Add codec round-trips and stem separation
here as you extend the harness.
"""
from __future__ import annotations

from fractions import Fraction
from typing import Callable

import numpy as np
from scipy.signal import butter, resample_poly, sosfilt

from .types import Audio

Degradation = Callable[[Audio], Audio]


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


def speed(factor: float) -> Degradation:
    """Play back `factor` times faster. Shifts tempo and pitch together,
    like a sped-up or 'nightcore' re-upload."""

    def apply(audio: Audio) -> Audio:
        frac = Fraction(1 / factor).limit_denominator(200)
        out = resample_poly(audio.samples, frac.numerator, frac.denominator)
        return Audio(out.astype(np.float32), audio.sr)

    return apply


def clip(level: float) -> Degradation:
    def apply(audio: Audio) -> Audio:
        peak = float(np.max(np.abs(audio.samples))) + 1e-12
        limit = level * peak
        return Audio(np.clip(audio.samples, -limit, limit).astype(np.float32), audio.sr)

    return apply


DEFAULT_SUITE: dict[str, Degradation] = {
    "clean": identity,
    "noise 10 dB": noise(10),
    "noise 0 dB": noise(0),
    "lowpass 2 kHz": lowpass(2000),
    "clip 30%": clip(0.3),
    "speed +2%": speed(1.02),
    "speed +5%": speed(1.05),
    "speed +10%": speed(1.10),
}
