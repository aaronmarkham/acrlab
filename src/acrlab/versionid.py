"""Version identification: is this a performance of a known composition?

Fingerprinting matches a recording. A cover, a live take or a re-recording
shares none of the original's audio: the key, tempo, instruments and
singer can all differ, and only the composition is the same. Version ID
compares one embedding per track, built to survive those changes.

`VersionIndex` has the same `add` / `query` surface as the fingerprint
indexes. The embedding comes from a `TrackEmbedder`:

- `chroma_2dftm_embedder()` is a classical baseline that needs no weights.
- A trained model (Discogs-VINet, CoverHunter, ...) plugs in as any function
  `Audio -> [k, dim]`.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Hashable, Sequence

import numpy as np
from scipy.signal import stft

from .audio import load, resample
from .degrade import Degradation, version_suite
from .fingerprint import Match, Matcher
from .metrics import eer, mean_average_precision, mean_rank_of_first_match, recall_at_fpr
from .types import Audio, Finding

# One track -> k unit-length-able vectors [k, dim]. Two tracks are compared by
# their best-matching pair of vectors, so an embedder may return several
# views of a track (tempo variants, chunks of a long recording) or just one.
TrackEmbedder = Callable[[Audio], np.ndarray]

AUDIO_EXTS = {".wav", ".flac", ".ogg", ".mp3", ".opus", ".m4a", ".aac"}


def chroma(
    audio: Audio, sr: int = 8000, n_fft: int = 2048, hop: int = 512, pool: int = 4,
    fmin: float = 60.0, fmax: float = 3500.0,
) -> np.ndarray:
    """Pitch-class energy over time, [12, frames], about 4 frames a second.

    Folding every octave onto 12 pitch classes discards most of what
    distinguishes one instrument or voice from another and keeps the
    harmony and melody.

    Each pitch class is the mean power of its bins, not the sum, so
    broadband noise lands evenly on all twelve; subtracting the per-frame
    median then removes it. Without that step added noise at 10 dB SNR
    cuts retrieval accuracy by a third."""
    x = resample(audio, sr).samples
    if len(x) < n_fft:
        x = np.pad(x, (0, n_fft - len(x)))
    freqs, _, spec = stft(x, fs=sr, nperseg=n_fft, noverlap=n_fft - hop)
    power = np.abs(spec) ** 2
    keep = (freqs >= fmin) & (freqs <= fmax)
    pitch_class = np.round(69 + 12 * np.log2(freqs[keep] / 440.0)).astype(int) % 12
    out = np.zeros((12, power.shape[1]))
    np.add.at(out, pitch_class, power[keep])
    out /= np.maximum(np.bincount(pitch_class, minlength=12), 1)[:, None]
    frames = max(out.shape[1] // pool, 1)
    out = out[:, : frames * pool].reshape(12, frames, -1).mean(axis=2)
    out = np.sqrt(np.maximum(out - np.median(out, axis=0, keepdims=True), 0.0))
    return out / (np.linalg.norm(out, axis=0, keepdims=True) + 1e-9)


def chroma_2dftm_embedder(
    scales: Sequence[float] = (0.8, 0.9, 1.0, 1.11, 1.25), patch: int = 64, hop: int = 8,
) -> TrackEmbedder:
    """Classical baseline after Ellis and Bertin-Mahieux (2012): the
    magnitude of the 2-D Fourier transform of chroma patches.

    - Key: transposing rotates the chroma rows, and a rotation changes only
      the phase of the transform, so the magnitude ignores it.
    - Position: the same holds along time, so where a patch starts in the
      bar does not matter. The median over patches summarises the track.
    - Tempo: not handled by the transform. The original uses beat-aligned
      chroma; this version has no beat tracker, so it embeds the track at
      several time scales and lets the best pair of scales match.

    It has no learned notion of melody and no invariance to changes in
    structure or harmony, which is where trained models pull ahead.
    """

    def embed(audio: Audio) -> np.ndarray:
        base = chroma(audio)
        frames = np.arange(base.shape[1])
        views = []
        for scale in scales:
            length = max(int(round(base.shape[1] / scale)), 2)
            at = np.linspace(0, base.shape[1] - 1, length)
            scaled = np.stack([np.interp(at, frames, row) for row in base])
            if scaled.shape[1] < patch:
                scaled = np.tile(scaled, (1, int(np.ceil(patch / scaled.shape[1]))))
            starts = range(0, scaled.shape[1] - patch + 1, hop)
            magnitudes = np.stack([np.abs(np.fft.fft2(scaled[:, a : a + patch])) for a in starts])
            view = np.median(magnitudes, axis=0).ravel()
            views.append(view - view.mean())
        return np.stack(views)

    return embed


class VersionIndex:
    """Track-level embedding index. Exact search by one matrix product;
    swap in an ANN library once the catalog outgrows that."""

    def __init__(self, embed: TrackEmbedder | None = None):
        self.embed = embed or chroma_2dftm_embedder()
        self._tracks: list[str] = []
        self._vectors: list[np.ndarray] = []
        self._owner: list[np.ndarray] = []

    def __len__(self) -> int:
        return len(self._tracks)

    def _unit(self, audio: Audio) -> np.ndarray:
        vectors = np.atleast_2d(np.asarray(self.embed(audio), dtype=np.float32))
        return vectors / (np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-12)

    def add(self, track_id: str, audio: Audio) -> int:
        """Index a reference track. Returns the number of vectors stored."""
        vectors = self._unit(audio)
        self._owner.append(np.full(len(vectors), len(self._tracks)))
        self._vectors.append(vectors)
        self._tracks.append(track_id)
        return len(vectors)

    def query(self, audio: Audio, top_k: int = 5) -> list[Match]:
        """Best cosine similarity to each reference track, highest first.
        `offset_s` and `coverage` do not apply to whole-track matching and
        are reported as 0.0 and 1.0."""
        if not self._tracks:
            return []
        sims = (self._unit(audio) @ np.concatenate(self._vectors).T).max(axis=0)
        best = np.full(len(self._tracks), -np.inf)
        np.maximum.at(best, np.concatenate(self._owner), sims)
        order = np.argsort(-best, kind="stable")[:top_k]
        return [Match(self._tracks[i], float(best[i]), 0.0, 1.0) for i in order]


class VersionStage:
    """Flags audio that looks like a version of an indexed work.

    Similarities are on the embedder's own scale, so nothing is flagged
    until a threshold is given. Take it from `evaluate_versions`: the
    score at an acceptable false-positive rate on different-work pairs.
    """

    name = "version"

    def __init__(self, index: Matcher, threshold: float | None = None, top_k: int = 3):
        self.index, self.threshold, self.top_k = index, threshold, top_k

    def run(self, audio: Audio) -> list[Finding]:
        return [
            Finding(self.name, m.track_id, m.score,
                    self.threshold is not None and m.score > self.threshold,
                    {"calibrated": self.threshold is not None, "threshold": self.threshold})
            for m in self.index.query(audio, top_k=self.top_k)
        ]


# --- evaluation ------------------------------------------------------------

@dataclass
class VersionRow:
    degradation: str
    map: float               # mean average precision over queries
    mr1: float               # mean rank of the first correct version (1 is best)
    eer: float               # same-work vs different-work pairs
    recall_at_fpr: float
    n_queries: int
    n_tracks: int


def similarity_matrix(index: Matcher, queries: Sequence[Audio], track_ids: Sequence[str]) -> np.ndarray:
    """[query, reference] scores. A reference the matcher did not return
    scores 0, which is what 'no evidence' means for every matcher here."""
    column = {track_id: j for j, track_id in enumerate(track_ids)}
    sims = np.zeros((len(queries), len(track_ids)))
    for i, audio in enumerate(queries):
        for match in index.query(audio, top_k=len(track_ids)):
            sims[i, column[match.track_id]] = match.score
    return sims


def evaluate_versions(
    index: Matcher,
    tracks: Sequence[Audio],
    works: Sequence[Hashable],
    suite: dict[str, Degradation] | None = None,
    fpr: float = 0.01,
) -> list[VersionRow]:
    """Standard version-ID protocol, once per degradation: every track is a
    query against all the others, and the versions of its own work are the
    right answers. References stay clean; only the queries are degraded.

    `index` must be empty: it is filled here. Any `Matcher` works, so the
    fingerprint indexes can be put through the same test.
    """
    if len(index) != 0:
        raise ValueError("pass an empty index; evaluate_versions adds the tracks itself")
    if len(tracks) != len(works):
        raise ValueError("tracks and works differ in length")
    work_ids = np.unique(np.asarray([str(w) for w in works]), return_inverse=True)[1]
    if np.bincount(work_ids).max() < 2:
        raise ValueError("no work has two versions, so there is nothing to retrieve")
    track_ids = [str(i) for i in range(len(tracks))]
    for track_id, audio in zip(track_ids, tracks):
        index.add(track_id, audio)

    off_diagonal = ~np.eye(len(tracks), dtype=bool)
    same_work = (work_ids[:, None] == work_ids[None, :]) & off_diagonal
    different_work = ~same_work & off_diagonal
    n_queries = int(same_work.any(axis=1).sum())
    rows = []
    for name, degrade in (suite or version_suite()).items():
        sims = similarity_matrix(index, [degrade(a) for a in tracks], track_ids)
        rows.append(VersionRow(
            name,
            mean_average_precision(sims, work_ids),
            mean_rank_of_first_match(sims, work_ids),
            eer(sims[same_work], sims[different_work]),
            recall_at_fpr(sims[same_work], sims[different_work], fpr),
            n_queries, len(tracks),
        ))
    return rows


def format_version_table(rows: Sequence[VersionRow], fpr: float = 0.01) -> str:
    lines = [f"| degradation | MAP | MR1 | EER | recall @ {fpr:.0%} FPR |", "|---|---|---|---|---|"]
    lines += [
        f"| {r.degradation} | {r.map:.2f} | {r.mr1:.1f} | {r.eer:.2f} | {r.recall_at_fpr:.2f} |"
        for r in rows
    ]
    return "\n".join(lines)


def load_work_folders(
    root: str | Path, limit_works: int | None = None,
) -> tuple[list[Audio], list[str], list[tuple[Path, str]]]:
    """Load a dataset laid out as one folder per work, each holding its
    versions (the layout of Covers80's `covers32k`).

    Returns (tracks, works, unreadable). Works left with a single readable
    version are kept: they act as distractors, as in the usual protocol.
    """
    root = Path(root).expanduser()
    if not root.is_dir():
        raise ValueError(f"not a directory: {root}")
    folders = sorted(p for p in root.iterdir() if p.is_dir())[:limit_works]
    tracks, works, unreadable = [], [], []
    for folder in folders:
        for path in sorted(p for p in folder.rglob("*") if p.suffix.lower() in AUDIO_EXTS):
            try:
                tracks.append(load(path))
                works.append(folder.name)
            except (OSError, RuntimeError, ValueError) as exc:
                unreadable.append((path, f"{type(exc).__name__}: {exc}"))
    return tracks, works, unreadable
