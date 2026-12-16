from __future__ import annotations

from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from .types import Audio


def load(path: str | Path, sr: int | None = None) -> Audio:
    """Read a file as mono float32, optionally resampling to `sr`."""
    samples, file_sr = sf.read(str(path), dtype="float32", always_2d=True)
    audio = Audio(samples.mean(axis=1), file_sr)
    return resample(audio, sr) if sr else audio


def resample(audio: Audio, sr: int) -> Audio:
    if audio.sr == sr:
        return audio
    g = gcd(sr, audio.sr)
    out = resample_poly(audio.samples, sr // g, audio.sr // g)
    return Audio(out.astype(np.float32), sr)


def crop(audio: Audio, start_s: float, duration_s: float) -> Audio:
    a = int(start_s * audio.sr)
    b = a + int(duration_s * audio.sr)
    return Audio(audio.samples[a:b], audio.sr)
