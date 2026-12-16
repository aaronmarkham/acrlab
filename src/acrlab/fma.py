"""FMA-small metadata, official splits, and decoded-audio caching."""
from __future__ import annotations

import csv
from collections import Counter
import os
import random
import sys
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, TextIO

import numpy as np
import soundfile as sf

from .audio import load
from .types import Audio


@dataclass(frozen=True)
class FmaTrack:
    track_id: int
    split: str
    path: Path
    license: str = ""

    @property
    def permissive(self) -> bool:
        """True when the track's licence string is on `PERMISSIVE_LICENSES`."""
        return is_permissive(self.license)


# Every licence string in FMA-small (63 distinct) that allows commercial use
# and derivatives: CC BY, CC BY-SA (copyleft, but no NC/ND), CC0 and public
# domain. This is an allow-list: a string not listed here, including a new
# spelling of a listed licence, is treated as not permissive. Deliberately
# left out: "Art Libre", "Sampling Plus" and blank licences. 1,374 tracks.
PERMISSIVE_LICENSES = frozenset({
    "Attribution",
    "Attribution 2.0 France",
    "Attribution 2.0 UK: England",
    "Attribution 2.5 Canada",
    "Attribution 2.5 Italy",
    "Attribution 3.0 International",
    "Attribution 3.0 United States",
    "Attribution-Share Alike 3.0 Germany",
    "Attribution-Share Alike 3.0 United States",
    "Attribution-ShareAlike",
    "Attribution-ShareAlike 3.0 International",
    "CC0 1.0 Universal",
    "Creative Commons Attribution",
    "Public Domain",
    "Public Domain Mark 1.0",
})


def is_permissive(license_text: str) -> bool:
    return license_text.strip() in PERMISSIVE_LICENSES


class FmaDataset:
    """Read FMA-small using the official artist-separated dataset splits."""

    def __init__(
        self,
        root: str | Path,
        *,
        sample_rate: int = 8000,
        min_duration_s: float = 5.0,
        cache_dir: str | Path | None = None,
        error_stream: TextIO | None = None,
        permissive_only: bool = False,
    ):
        """`permissive_only` keeps only tracks whose FMA licence is on
        `PERMISSIVE_LICENSES` (CC BY, CC BY-SA, CC0, public domain).
        `license_counts` records every licence seen in the subset, and whether
        it was kept, so the filter can be audited."""
        self.root = Path(root).expanduser()
        self.permissive_only = permissive_only
        self.license_counts: Counter[tuple[str, bool]] = Counter()
        self.metadata_path = self.root / "fma_metadata" / "tracks.csv"
        self.audio_dir = self.root / "fma_small"
        self.sample_rate = sample_rate
        self.min_duration_s = min_duration_s
        self.cache_dir = (
            Path(cache_dir).expanduser()
            if cache_dir is not None
            else self.root / "cache" / f"decoded-{sample_rate}hz"
        )
        self.error_stream = error_stream or sys.stderr
        self._records: dict[str, list[FmaTrack]] | None = None

    def validate(self) -> None:
        if not self.metadata_path.is_file():
            raise ValueError(f"FMA metadata not found: {self.metadata_path}")
        if not self.audio_dir.is_dir():
            raise ValueError(f"FMA-small audio not found: {self.audio_dir}")
        if "MP3" not in sf.available_formats():
            raise RuntimeError(
                "MP3 decoding is unavailable. Install libsndfile 1.1 or newer, "
                "then reinstall soundfile."
            )

    def _read_records(self) -> dict[str, list[FmaTrack]]:
        if not self.metadata_path.is_file():
            raise ValueError(f"FMA metadata not found: {self.metadata_path}")

        records: dict[str, list[FmaTrack]] = {"training": [], "validation": [], "test": []}
        with self.metadata_path.open(newline="", encoding="utf-8") as metadata:
            reader = csv.reader(metadata)
            try:
                groups = next(reader)
                fields = next(reader)
                next(reader)  # index-name row: track_id,,,,
            except StopIteration as exc:
                raise ValueError(
                    f"FMA metadata has an incomplete header: {self.metadata_path}"
                ) from exc

            columns = list(zip(groups, fields))
            try:
                split_column = columns.index(("set", "split"))
                subset_column = columns.index(("set", "subset"))
            except ValueError as exc:
                raise ValueError(
                    "FMA tracks.csv must have the original two-row header with "
                    "('set', 'split') and ('set', 'subset') columns"
                ) from exc
            license_column = (
                columns.index(("track", "license")) if ("track", "license") in columns else None
            )
            if self.permissive_only and license_column is None:
                raise ValueError(
                    "permissive_only needs the ('track', 'license') column of the original tracks.csv"
                )

            for row in reader:
                if not row or len(row) <= max(split_column, subset_column, license_column or 0):
                    continue
                split = row[split_column]
                if row[subset_column] != "small" or split not in records:
                    continue
                try:
                    track_id = int(row[0])
                except ValueError:
                    continue
                padded = f"{track_id:06d}"
                track = FmaTrack(
                    track_id, split, self.audio_dir / padded[:3] / f"{padded}.mp3",
                    row[license_column] if license_column is not None else "",
                )
                self.license_counts[(track.license.strip(), track.permissive)] += 1
                if self.permissive_only and not track.permissive:
                    continue
                records[split].append(track)
        return records

    def records(self, split: str) -> list[FmaTrack]:
        if split not in {"training", "validation", "test"}:
            raise ValueError(f"unknown FMA split: {split}")
        if self._records is None:
            self._records = self._read_records()
        return self._records[split]

    def _cache_path(self, track: FmaTrack) -> Path:
        return self.cache_dir / f"{track.track_id:06d}.npz"

    def _validate_duration(self, track: FmaTrack, audio: Audio) -> Audio:
        if audio.duration < self.min_duration_s:
            raise ValueError(
                f"track {track.track_id} duration {audio.duration:.3f}s is shorter than the "
                f"{self.min_duration_s:g}s minimum"
            )
        return audio

    def _load_cached(self, track: FmaTrack) -> Audio:
        cache_path = self._cache_path(track)
        if cache_path.is_file():
            try:
                with np.load(cache_path, allow_pickle=False) as cached:
                    samples = cached["samples"].astype(np.float32, copy=False)
                    sample_rate = int(cached["sample_rate"])
                if sample_rate == self.sample_rate:
                    return self._validate_duration(track, Audio(samples, sample_rate))
            except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile) as exc:
                print(f"Ignoring unreadable cache {cache_path}: {exc}", file=self.error_stream)

        audio = self._validate_duration(track, load(track.path, sr=self.sample_rate))
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        temporary: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb", prefix=f".{track.track_id:06d}-", suffix=".npz",
                dir=self.cache_dir, delete=False
            ) as output:
                temporary = Path(output.name)
                np.savez_compressed(
                    output,
                    samples=audio.samples.astype(np.float32, copy=False),
                    sample_rate=np.int64(audio.sr),
                )
            os.replace(temporary, cache_path)
        finally:
            if temporary is not None and temporary.exists():
                temporary.unlink()
        return audio

    def iter_audio(
        self, split: str | tuple[str, ...], limit: int | None = None, *, seed: int | None = None
    ) -> Iterator[tuple[str, Audio]]:
        """Yield usable tracks, continuing past corrupt, missing, or short files.
        `split` may name several splits, which are pooled before shuffling."""
        self.validate()
        if limit is not None and limit < 1:
            raise ValueError("limit must be greater than zero")

        splits = (split,) if isinstance(split, str) else tuple(split)
        tracks = [track for name in splits for track in self.records(name)]
        if seed is not None:
            random.Random(seed).shuffle(tracks)
        yielded = 0
        for track in tracks:
            if limit is not None and yielded >= limit:
                break
            try:
                audio = self._load_cached(track)
            except (OSError, RuntimeError, ValueError) as exc:
                print(f"Skipping FMA track {track.track_id}: {exc}", file=self.error_stream)
                continue
            yield f"{track.track_id:06d}", audio
            yielded += 1
