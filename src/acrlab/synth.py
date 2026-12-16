"""Synthetic 'music-like' audio so tests and the demo need no real catalog."""
from __future__ import annotations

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
