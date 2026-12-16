"""Landmark (Wang-style) fingerprinting: spectral peaks, paired into hashes,
matched by voting on a consistent time offset.

This is the classical baseline. It is exact-match only: it survives noise,
band-limiting and cropping, and falls over under speed or pitch change,
which is what the eval harness is there to show.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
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
        if np.abs(z).max() < 1e-8:  # silence: every bin would tie as a peak
            return np.empty(0, int), np.empty(0, int)
        db = 20 * np.log10(np.abs(z) + 1e-10)
        db -= db.max()
        is_peak = (db == maximum_filter(db, size=self.peak_neighborhood)) & (db > self.min_db)
        f, t = np.nonzero(is_peak)
        order = np.lexsort((f, t))
        return t[order], f[order]

    def hashes(self, audio: Audio) -> tuple[np.ndarray, np.ndarray]:
        """Return (hash, anchor frame) for every anchor/target peak pair.

        Each anchor pairs with the first `fan_out` later peaks that fall in
        its target zone (1..dt_max frames ahead, within df_max bins). Peaks
        are sorted by frame, so the k-th peak after an anchor is checked for
        all anchors at once, and the loop stops when no pair is in range.
        """
        t, f = self.peaks(audio)
        t, f = t.astype(np.int64), f.astype(np.int64)
        n = len(t)
        taken = np.zeros(n, dtype=np.int64)
        anchors, steps, hashes = [], [], []
        for k in range(1, n):
            dt = t[k:] - t[:-k]
            in_range = dt <= self.dt_max
            if not in_range.any():
                break
            df = f[k:] - f[:-k]
            ok = in_range & (dt >= 1) & (np.abs(df) <= self.df_max) & (taken[:-k] < self.fan_out)
            idx = np.nonzero(ok)[0]
            if not len(idx):
                continue
            taken[idx] += 1
            anchors.append(idx)
            steps.append(np.full(len(idx), k))
            hashes.append((f[idx] << 12) | ((df[idx] + self.df_max) << 6) | dt[idx])
        if not anchors:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
        anchors, steps, hashes = map(np.concatenate, (anchors, steps, hashes))
        order = np.lexsort((steps, anchors))  # by anchor, then by target
        return hashes[order], t[anchors[order]]

    def params(self) -> dict:
        return {
            "sr": self.sr, "n_fft": self.n_fft, "hop": self.hop,
            "peak_neighborhood": list(self.peak_neighborhood),
            "fan_out": self.fan_out, "dt_max": self.dt_max,
            "df_max": self.df_max, "min_db": self.min_db,
        }


class FingerprintIndex:
    """Inverted index held as three parallel int32 arrays sorted by hash:
    12 bytes per stored hash. Tracks added after a query sit in a pending
    list and are merged in on the next query."""

    def __init__(self, fingerprinter: LandmarkFingerprinter | None = None):
        self.fp = fingerprinter or LandmarkFingerprinter()
        self._tracks: list[str] = []
        self._hash = np.empty(0, dtype=np.int32)
        self._tid = np.empty(0, dtype=np.int32)
        self._frame = np.empty(0, dtype=np.int32)
        self._pending: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    def __len__(self) -> int:
        return len(self._tracks)

    @property
    def n_hashes(self) -> int:
        return len(self._hash) + sum(len(h) for h, _, _ in self._pending)

    def add(self, track_id: str, audio: Audio) -> int:
        """Index a reference track. Returns the number of hashes stored."""
        tid = len(self._tracks)
        self._tracks.append(track_id)
        h, t = self.fp.hashes(audio)
        if len(h):
            self._pending.append(
                (h.astype(np.int32), np.full(len(h), tid, dtype=np.int32), t.astype(np.int32))
            )
        return len(h)

    def _finalise(self) -> None:
        if not self._pending:
            return
        parts = [(self._hash, self._tid, self._frame), *self._pending]
        self._pending = []
        hash_, tid, frame = (np.concatenate(col) for col in zip(*parts))
        order = np.argsort(hash_, kind="stable")
        self._hash, self._tid, self._frame = hash_[order], tid[order], frame[order]

    def query(self, audio: Audio, top_k: int = 5) -> list[Match]:
        h, t = self.fp.hashes(audio)
        self._finalise()
        if len(h) == 0 or len(self._hash) == 0:
            return []
        # Postings for each query hash are one contiguous run in the sorted array.
        lo = np.searchsorted(self._hash, h, side="left")
        hi = np.searchsorted(self._hash, h, side="right")
        counts = hi - lo
        total = int(counts.sum())
        if total == 0:
            return []
        run_start = np.cumsum(counts) - counts
        rows = np.repeat(lo - run_start, counts) + np.arange(total)
        tid = self._tid[rows].astype(np.int64)
        offset = self._frame[rows].astype(np.int64) - np.repeat(t, counts)
        # Vote on (track, offset) by packing the pair into one integer.
        low = int(offset.min())
        span = int(offset.max()) - low + 1
        keys, first_seen, votes = np.unique(
            tid * span + (offset - low), return_index=True, return_counts=True
        )
        key_tid, key_offset = keys // span, keys % span + low
        # Ties go to whichever candidate was hit first in query order, so
        # results are deterministic and independent of how the index is stored.
        order = np.lexsort((first_seen, -votes, key_tid))  # per track, best offset first
        starts = np.r_[True, key_tid[order][1:] != key_tid[order][:-1]]
        best = order[starts]
        track_first_seen = np.minimum.reduceat(first_seen[order], np.nonzero(starts)[0])
        best = best[np.lexsort((track_first_seen, -votes[best]))][:top_k]
        return [
            Match(self._tracks[key_tid[b]], float(votes[b]),
                  float(key_offset[b] * self.fp.frame_s), float(votes[b] / len(h)))
            for b in best
        ]

    def save(self, path: str | Path) -> None:
        """Write the index to one .npz file so a catalog is hashed once."""
        self._finalise()
        np.savez_compressed(
            path, hash=self._hash, tid=self._tid, frame=self._frame,
            tracks=np.array(self._tracks, dtype=str),
            params=json.dumps(self.fp.params()),
        )

    @classmethod
    def load(cls, path: str | Path) -> "FingerprintIndex":
        with np.load(path, allow_pickle=False) as data:
            params = json.loads(str(data["params"]))
            params["peak_neighborhood"] = tuple(params["peak_neighborhood"])
            index = cls(LandmarkFingerprinter(**params))
            index._hash, index._tid, index._frame = data["hash"], data["tid"], data["frame"]
            index._tracks = [str(x) for x in data["tracks"]]
        return index
