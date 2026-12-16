"""Embedding-based fingerprinting: the retrieval half of a neural fingerprinter.

Audio is cut into short overlapping segments, each segment becomes a unit
vector, and a query is matched by nearest-neighbour search followed by a
vote on a consistent segment offset. This is the structure used by neural
audio fingerprinting (Chang et al., 2021); the model only supplies `embed`.

`EmbeddingIndex` has the same `add` / `query` surface as `FingerprintIndex`,
so the eval harness and `FingerprintStage` take either.

Search here is exact (one matrix product). Swap `_search` for FAISS or
another ANN library once the catalog outgrows memory.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Callable

import numpy as np
from scipy.signal import stft

from .audio import resample
from .fingerprint import Match
from .types import Audio

# (segments [n, samples], sample rate) -> embeddings [n, dim]
Embedder = Callable[[np.ndarray, int], np.ndarray]


def spectral_embedder(n_bands: int = 32, n_frames: int = 8, n_fft: int = 512) -> Embedder:
    """Untrained baseline: pooled log band energies per segment.

    It stands in for a model so the index can be tested and benchmarked
    without weights. Its wide bands and time pooling make it tolerant of
    small pitch and tempo changes, and for the same reason it is coarse:
    it separates a few dozen tracks, and would not separate a real catalog.
    A trained model is what buys robustness and specificity together.
    """

    def embed(segments: np.ndarray, sr: int) -> np.ndarray:
        _, _, spec = stft(segments, nperseg=n_fft, noverlap=n_fft * 3 // 4, axis=-1)
        power = np.abs(spec) ** 2  # [n, bins, frames]
        edges = np.unique(np.geomspace(2, power.shape[1], n_bands + 1).astype(int))
        bands = np.add.reduceat(power, edges[:-1], axis=1)
        pooled = np.stack(
            [chunk.mean(axis=2) for chunk in np.array_split(bands, n_frames, axis=2)], axis=2
        )
        feat = np.log(pooled + 1e-8)
        feat -= feat.mean(axis=(1, 2), keepdims=True)
        return feat.reshape(len(segments), -1)

    return embed


class EmbeddingIndex:
    def __init__(
        self,
        embed: Embedder,
        sr: int = 8000,
        win_s: float = 1.0,
        hop_s: float = 0.5,
        query_stride: int = 1,
        neighbours: int = 10,
    ):
        """`hop_s` spaces the reference segments. Queries are cut every
        `query_stride` hops. A model trained for shift tolerance can use a
        stride of 1; an embedder without it needs a fine reference hop (so
        some reference segment lines up with each query segment) and a
        larger stride to keep queries cheap."""
        self.embed, self.sr = embed, sr
        self.win, self.hop = int(win_s * sr), int(hop_s * sr)
        self.hop_s, self.query_stride = hop_s, query_stride
        self.neighbours = neighbours
        self._tracks: list[str] = []
        self._chunks: list[np.ndarray] = []
        self._track_of: list[np.ndarray] = []
        self._pos: list[np.ndarray] = []
        self._cache: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None

    def __len__(self) -> int:
        return len(self._tracks)

    def _vectors(self, audio: Audio, stride: int = 1) -> np.ndarray:
        x = resample(audio, self.sr).samples
        if len(x) < self.win:
            return np.empty((0, 0), dtype=np.float32)
        starts = np.arange(0, len(x) - self.win + 1, self.hop * stride)
        segments = np.stack([x[s : s + self.win] for s in starts])
        vecs = np.asarray(self.embed(segments, self.sr), dtype=np.float32)
        return vecs / (np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12)

    def add(self, track_id: str, audio: Audio) -> int:
        """Index a reference track. Returns the number of segments stored."""
        vecs = self._vectors(audio)
        tid = len(self._tracks)
        self._tracks.append(track_id)
        if len(vecs):
            self._chunks.append(vecs)
            self._track_of.append(np.full(len(vecs), tid))
            self._pos.append(np.arange(len(vecs)))
            self._cache = None
        return len(vecs)

    def _matrix(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self._cache is None:
            self._cache = (
                np.concatenate(self._chunks),
                np.concatenate(self._track_of),
                np.concatenate(self._pos),
            )
        return self._cache

    def _search(self, queries: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (similarity, row index) of the nearest stored segments."""
        matrix = self._matrix()[0]
        sims = queries @ matrix.T
        k = min(self.neighbours, sims.shape[1])
        idx = np.argpartition(-sims, k - 1, axis=1)[:, :k]
        return np.take_along_axis(sims, idx, axis=1), idx

    def query(self, audio: Audio, top_k: int = 5) -> list[Match]:
        """Score is the mean cosine similarity of query segments that agree
        on one offset, so it sits in [0, 1] regardless of query length."""
        if not self._chunks:
            return []
        queries = self._vectors(audio, self.query_stride)
        if not len(queries):
            return []
        _, track_of, pos = self._matrix()
        sims, idx = self._search(queries)
        votes: dict[tuple[int, int], list[float]] = defaultdict(list)
        for qi in range(len(queries)):
            for sim, row in zip(sims[qi], idx[qi]):
                votes[(int(track_of[row]), int(pos[row]) - qi * self.query_stride)].append(float(sim))
        best: dict[int, tuple[float, int, int]] = {}
        for (tid, offset), aligned in votes.items():
            total = sum(aligned)
            if total > best.get(tid, (0.0, 0, 0))[0]:
                best[tid] = (total, offset, len(aligned))
        ranked = sorted(best.items(), key=lambda kv: -kv[1][0])[:top_k]
        n = len(queries)
        return [
            Match(self._tracks[tid], total / n, offset * self.hop_s, count / n)
            for tid, (total, offset, count) in ranked
        ]
