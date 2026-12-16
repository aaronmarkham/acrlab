"""Landmark (Wang-style) fingerprinting: spectral peaks, paired into hashes,
matched by voting on a consistent time offset.

This is the classical baseline. It is exact-match only: it survives noise,
band-limiting and cropping, and falls over under speed or pitch change,
which is what the eval harness is there to show.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from scipy.ndimage import maximum_filter
from scipy.signal import stft

from .audio import resample
from .types import Audio


@dataclass
class Match:
    track_id: str
    score: float        # matcher-specific; higher is a stronger match
    offset_s: float     # where the query starts inside the reference
    coverage: float     # share of the query that supports this match


class Matcher(Protocol):
    """Anything that indexes reference tracks and identifies queries."""

    def add(self, track_id: str, audio: Audio) -> int: ...

    def query(self, audio: Audio, top_k: int = 5) -> list[Match]: ...


class LandmarkFingerprinter:
    def __init__(
        self,
        sr: int = 8000,
        n_fft: int = 512,
        hop: int = 128,
        peak_neighborhood: tuple[int, int] = (15, 15),  # (freq bins, frames)
        fan_out: int = 5,
        dt_max: int = 63,
        df_max: int = 31,
        min_db: float = -60.0,
    ):
        self.sr, self.n_fft, self.hop = sr, n_fft, hop
        self.peak_neighborhood = peak_neighborhood
        self.fan_out, self.dt_max, self.df_max = fan_out, dt_max, df_max
        self.min_db = min_db

    @property
    def frame_s(self) -> float:
        return self.hop / self.sr

    def peaks(self, audio: Audio) -> tuple[np.ndarray, np.ndarray]:
        """Return (frame, bin) of local spectral maxima, ordered by frame."""
        x = resample(audio, self.sr).samples
        if len(x) < self.n_fft:
            return np.empty(0, int), np.empty(0, int)
        _, _, z = stft(x, nperseg=self.n_fft, noverlap=self.n_fft - self.hop)
        db = 20 * np.log10(np.abs(z) + 1e-10)
        db -= db.max()
        is_peak = (db == maximum_filter(db, size=self.peak_neighborhood)) & (db > self.min_db)
        f, t = np.nonzero(is_peak)
        order = np.lexsort((f, t))
        return t[order], f[order]

    def hashes(self, audio: Audio) -> tuple[np.ndarray, np.ndarray]:
        """Return (hash, anchor frame) for every anchor/target peak pair."""
        t, f = self.peaks(audio)
        out_h: list[int] = []
        out_t: list[int] = []
        n = len(t)
        for i in range(n):
            paired = 0
            for j in range(i + 1, n):
                dt = t[j] - t[i]
                if dt > self.dt_max:
                    break
                df = f[j] - f[i]
                if dt < 1 or abs(df) > self.df_max:
                    continue
                out_h.append((int(f[i]) << 12) | (int(df + self.df_max) << 6) | int(dt))
                out_t.append(int(t[i]))
                paired += 1
                if paired == self.fan_out:
                    break
        return np.asarray(out_h, dtype=np.int64), np.asarray(out_t, dtype=np.int64)


class FingerprintIndex:
    """In-memory inverted index: hash -> [(track, anchor frame)]."""

    def __init__(self, fingerprinter: LandmarkFingerprinter | None = None):
        self.fp = fingerprinter or LandmarkFingerprinter()
        self._postings: dict[int, list[tuple[int, int]]] = defaultdict(list)
        self._tracks: list[str] = []

    def __len__(self) -> int:
        return len(self._tracks)

    def add(self, track_id: str, audio: Audio) -> int:
        """Index a reference track. Returns the number of hashes stored."""
        tid = len(self._tracks)
        self._tracks.append(track_id)
        h, t = self.fp.hashes(audio)
        for hash_, frame in zip(h.tolist(), t.tolist()):
            self._postings[hash_].append((tid, frame))
        return len(h)

    def query(self, audio: Audio, top_k: int = 5) -> list[Match]:
        h, t = self.fp.hashes(audio)
        if len(h) == 0:
            return []
        votes: Counter[tuple[int, int]] = Counter()
        for hash_, frame in zip(h.tolist(), t.tolist()):
            for tid, ref_frame in self._postings.get(hash_, ()):
                votes[(tid, ref_frame - frame)] += 1
        best: dict[int, tuple[int, int]] = {}
        for (tid, offset), count in votes.items():
            if count > best.get(tid, (0, 0))[0]:
                best[tid] = (count, offset)
        ranked = sorted(best.items(), key=lambda kv: -kv[1][0])[:top_k]
        return [
            Match(self._tracks[tid], count, offset * self.fp.frame_s, count / len(h))
            for tid, (count, offset) in ranked
        ]
