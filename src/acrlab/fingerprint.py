"""Landmark (Wang-style) fingerprinting: spectral peaks, paired into hashes,
matched by voting on a consistent time offset.

This is the classical baseline. It is exact-match only: it survives noise,
band-limiting and cropping, and falls over under speed or pitch change,
which is what the eval harness is there to show.
"""
from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
from scipy.ndimage import maximum_filter, uniform_filter
from scipy.signal import stft

from .audio import resample
from .types import Audio


@dataclass
class Match:
    track_id: str
    score: float        # matcher-specific; higher is a stronger match
    offset_s: float     # where the query starts inside the reference
    coverage: float     # share of the query that supports this match


@dataclass
class Alignment:
    """One way a stretch of the query lines up with a reference.

    `delta_s` is reference time minus query time along the alignment, so
    query second t corresponds to reference second t + delta_s. A query
    that uses the same reference material twice gives two alignments with
    different deltas."""

    track_id: str
    delta_s: float
    score: float
    start_s: float      # where the aligned material starts in the query
    end_s: float        # and where it ends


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
        # The hash packs dt and (df + df_max) into 6 bits each, below the
        # anchor bin. Larger zones would bleed into the neighbouring field.
        if not 1 <= dt_max <= 63:
            raise ValueError(f"dt_max must be in 1..63 to fit its 6-bit hash field, got {dt_max}")
        if not 0 <= df_max <= 31:
            raise ValueError(f"df_max must be in 0..31 to fit its 6-bit hash field, got {df_max}")
        if n_fft // 2 + 1 > 1 << 19:
            raise ValueError(f"n_fft={n_fft} has too many bins for a 32-bit hash")

    @property
    def frame_s(self) -> float:
        return self.hop / self.sr

    def peaks(self, audio: Audio) -> tuple[np.ndarray, np.ndarray]:
        """Return (frame, bin) of local spectral maxima, ordered by frame."""
        x = resample(audio, self.sr).samples
        if len(x) < self.n_fft:
            return np.empty(0, int), np.empty(0, int)
        _, _, z = stft(x, nperseg=self.n_fft, noverlap=self.n_fft - self.hop)
        if np.abs(z).max() < 1e-8:  # silence
            return np.empty(0, int), np.empty(0, int)
        db = 20 * np.log10(np.abs(z) + 1e-10)
        db -= db.max()
        is_peak = (db == maximum_filter(db, size=self.peak_neighborhood)) & (db > self.min_db)
        # Keep strict maxima only. Two flagged cells can share a neighbourhood
        # only if they tie, which is what a flat region (DC, a held tone)
        # produces; such plateaus carry no landmark and would flood the index.
        area = self.peak_neighborhood[0] * self.peak_neighborhood[1]
        flagged = uniform_filter(is_peak.astype(np.float32), size=self.peak_neighborhood,
                                 mode="constant") * area
        is_peak &= flagged < 1.5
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
    """Inverted index held as three parallel int32 arrays sorted by hash.

    Size: 12 bytes per stored hash at rest. Merging newly added tracks
    briefly holds the old and new arrays together, so budget roughly 2x
    that while a merge runs, and more when the pending batch is large.

    Adding: tracks added since the last query wait in a pending list and
    are merged on the next query. The merge sorts only the pending batch,
    but still copies the whole index, so alternating `add` and `query` on a
    large catalog costs one full copy per query. Add in batches where you can.

    Threads: `add` and the merge take a lock, and a query works on one
    consistent snapshot of the arrays, so queries may run concurrently
    with each other and with `add`.
    """

    def __init__(self, fingerprinter: LandmarkFingerprinter | None = None):
        self.fp = fingerprinter or LandmarkFingerprinter()
        self._tracks: list[str] = []
        empty = np.empty(0, dtype=np.int32)
        self._arrays: tuple[np.ndarray, np.ndarray, np.ndarray] = (empty, empty, empty)
        self._pending: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self._tracks)

    @property
    def n_hashes(self) -> int:
        with self._lock:
            return len(self._arrays[0]) + sum(len(h) for h, _, _ in self._pending)

    def add(self, track_id: str, audio: Audio) -> int:
        """Index a reference track. Returns the number of hashes stored."""
        h, t = self.fp.hashes(audio)
        with self._lock:
            tid = len(self._tracks)
            self._tracks.append(track_id)
            if len(h):
                self._pending.append(
                    (h.astype(np.int32), np.full(len(h), tid, dtype=np.int32), t.astype(np.int32))
                )
        return len(h)

    def _merge_pending(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Merge pending tracks into the sorted arrays. Caller holds the lock."""
        if self._pending:
            new_hash, new_tid, new_frame = (np.concatenate(c) for c in zip(*self._pending))
            order = np.argsort(new_hash, kind="stable")
            new_hash, new_tid, new_frame = new_hash[order], new_tid[order], new_frame[order]
            hash_, tid, frame = self._arrays
            # Insert after any equal hashes, so postings for one hash stay
            # in the order their tracks were added.
            at = np.searchsorted(hash_, new_hash, side="right")
            self._arrays = (
                np.insert(hash_, at, new_hash),
                np.insert(tid, at, new_tid),
                np.insert(frame, at, new_frame),
            )
            self._pending = []
        return self._arrays

    def _snapshot(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Merge any pending tracks and return the (hash, track, frame) arrays.

        Track names are not part of the snapshot. A query can read them
        afterwards because every track id in the arrays was already named
        when the snapshot was taken and names are only ever appended."""
        with self._lock:
            return self._merge_pending()

    def query(self, audio: Audio, top_k: int = 5) -> list[Match]:
        h, t = self.fp.hashes(audio)
        index_hash, index_tid, index_frame = self._snapshot()
        if len(h) == 0 or len(index_hash) == 0:
            return []
        # Postings for each query hash are one contiguous run in the sorted array.
        lo = np.searchsorted(index_hash, h, side="left")
        hi = np.searchsorted(index_hash, h, side="right")
        counts = hi - lo
        total = int(counts.sum())
        if total == 0:
            return []
        run_start = np.cumsum(counts) - counts
        rows = np.repeat(lo - run_start, counts) + np.arange(total)
        tid = index_tid[rows].astype(np.int64)
        offset = index_frame[rows].astype(np.int64) - np.repeat(t, counts)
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

    def alignments(
        self, audio: Audio, min_votes: int = 2, max_gap_s: float = 1.0
    ) -> list[Alignment]:
        """Every alignment of the query against the index, not only the
        best one per track.

        `query` keeps the strongest (track, offset) per track. This returns
        each run of matching hashes that agree on (track, offset), with the
        stretch of the query the run covers. That is what locates a sample
        inside a longer track and separates repeated uses of it.

        Hashes with the same track and offset are split into runs wherever
        consecutive ones are more than `max_gap_s` apart, and runs with
        fewer than `min_votes` hashes are dropped. Without the split, one
        stray coincidence seconds away would stretch a run's extent to
        reach it. Offsets are exact; a caller that expects timing drift
        should merge neighbouring offsets."""
        h, t = self.fp.hashes(audio)
        index_hash, index_tid, index_frame = self._snapshot()
        if len(h) == 0 or len(index_hash) == 0:
            return []
        lo = np.searchsorted(index_hash, h, side="left")
        counts = np.searchsorted(index_hash, h, side="right") - lo
        total = int(counts.sum())
        if total == 0:
            return []
        run_start = np.cumsum(counts) - counts
        rows = np.repeat(lo - run_start, counts) + np.arange(total)
        tid = index_tid[rows].astype(np.int64)
        anchor = np.repeat(t, counts)
        target = anchor + np.repeat(h & 63, counts)     # low 6 bits: frames from anchor to target peak
        offset = index_frame[rows].astype(np.int64) - anchor
        low = int(offset.min())
        span = int(offset.max()) - low + 1
        key = tid * span + (offset - low)

        order = np.lexsort((anchor, key))
        key, anchor, target = key[order], anchor[order], target[order]
        frame_s = self.fp.frame_s
        new_run = np.r_[True, (key[1:] != key[:-1])
                        | (anchor[1:] - anchor[:-1] > max_gap_s / frame_s)]
        starts = np.nonzero(new_run)[0]
        votes = np.diff(np.r_[starts, len(key)])
        last = np.maximum.reduceat(target, starts)
        keep = np.nonzero(votes >= min_votes)[0]
        return [
            Alignment(
                self._tracks[int(key[starts[k]] // span)],
                float((key[starts[k]] % span + low) * frame_s),
                float(votes[k]), float(anchor[starts[k]] * frame_s), float(last[k] * frame_s),
            )
            for k in keep
        ]

    @staticmethod
    def _npz_path(path: str | Path) -> Path:
        """numpy appends '.npz' on save when it is missing; do the same on
        load so both methods agree on the file name."""
        path = Path(path)
        return path if path.suffix == ".npz" else path.with_name(path.name + ".npz")

    def save(self, path: str | Path) -> Path:
        """Write the index to one .npz file so a catalog is hashed once.
        Returns the path written, which gains '.npz' if it lacked it."""
        path = self._npz_path(path)
        # Arrays and names are taken under one lock: a track added in between
        # would otherwise be saved by name with none of its hashes.
        with self._lock:
            hash_, tid, frame = self._merge_pending()
            tracks = list(self._tracks)
        np.savez_compressed(
            path, hash=hash_, tid=tid, frame=frame,
            tracks=np.array(tracks, dtype=str),
            params=json.dumps(self.fp.params()),
        )
        return path

    @classmethod
    def load(cls, path: str | Path) -> "FingerprintIndex":
        with np.load(cls._npz_path(path), allow_pickle=False) as data:
            params = json.loads(str(data["params"]))
            params["peak_neighborhood"] = tuple(params["peak_neighborhood"])
            index = cls(LandmarkFingerprinter(**params))
            index._arrays = (data["hash"], data["tid"], data["frame"])
            index._tracks = [str(x) for x in data["tracks"]]
        return index
