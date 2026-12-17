"""Planted-sample benchmark for sample detection and attribution.

Ground truth for "where is the sample and how much of the track is it"
does not exist for real music at any useful scale, so it is made: clips
of catalog recordings are mixed into a host recording at known times and
levels, optionally edited first, and the finder is scored on what it
reports. The host is never in the catalog.

A planted sample is easier than a real one. It is a clean excerpt added
on top of unrelated audio, not a chopped and processed element inside a
produced mix. Treat these numbers as an upper bound.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from .attribute import SampleFinder, Segment
from .audio import crop
from .chain import parse_chain
from .types import Audio


@dataclass(frozen=True)
class Plant:
    reference: str
    ref_start: float
    length_s: float            # length taken from the reference, before any edit
    at_s: float                # where it goes in the host
    level_db: float = 0.0      # sample RMS relative to the host's overall RMS
    chain: str | None = None   # edit applied to the sample before mixing


@dataclass(frozen=True)
class Truth:
    reference: str
    track_start: float
    track_end: float
    ref_start: float
    ref_end: float


def plant(host: Audio, catalog: dict[str, Audio], plants: Sequence[Plant]) -> tuple[Audio, list[Truth]]:
    """Mix each plant into the host. Returns the track and what is in it."""
    out = host.samples.astype(np.float64).copy()
    host_rms = float(np.sqrt(np.mean(host.samples**2))) + 1e-12
    truth = []
    for p in plants:
        source = catalog[p.reference]
        if source.sr != host.sr:
            raise ValueError("host and catalog must share a sample rate")
        clip = crop(source, p.ref_start, p.length_s)
        if p.chain:
            clip = parse_chain(p.chain)(clip)
        gain = host_rms / (float(np.sqrt(np.mean(clip.samples**2))) + 1e-12) * 10 ** (p.level_db / 20)
        a = int(round(p.at_s * host.sr))
        piece = (clip.samples * gain)[: max(len(out) - a, 0)]
        out[a : a + len(piece)] += piece
        truth.append(Truth(p.reference, p.at_s, p.at_s + len(piece) / host.sr,
                           p.ref_start, p.ref_start + p.length_s))
    return Audio(np.clip(out, -1.0, 1.0).astype(np.float32), host.sr), truth


def random_plants(
    catalog: dict[str, Audio], host_duration: float, rng: np.random.Generator, *,
    count: int, length_s: float, level_db: float = 0.0, chain: str | None = None,
    loop: bool = False,
) -> list[Plant]:
    """`count` plants at random, non-overlapping positions. With `loop`,
    every plant is the same excerpt of the same recording."""
    names = sorted(catalog)
    slot = host_duration / count
    if slot < length_s * 1.25:
        raise ValueError("the host is too short for that many samples of that length")
    fixed = None
    plants = []
    for k in range(count):
        if fixed is None or not loop:
            reference = names[int(rng.integers(len(names)))]
            ref_start = float(rng.uniform(0, max(catalog[reference].duration - length_s, 0)))
            fixed = (reference, ref_start)
        at = k * slot + float(rng.uniform(0, slot - length_s * 1.2))
        plants.append(Plant(fixed[0], fixed[1], length_s, at, level_db, chain))
    return plants


@dataclass
class CaseScore:
    n_truth: int
    found: int                    # planted samples located
    onset_errors: list[float]     # |reported start - true start|, for located samples
    ious: list[float]
    false_segments: int           # reported segments matching no planted sample
    true_share: float
    reported_share: float
    minutes: float


def score_case(segments: Sequence[Segment], truth: Sequence[Truth], duration: float,
               min_overlap: float = 0.5) -> CaseScore:
    """A planted sample counts as located when a reported segment for the
    same reference covers at least `min_overlap` of it."""
    used: set[int] = set()
    onset, ious, found = [], [], 0
    for t in truth:
        best, best_overlap = None, 0.0
        for k, s in enumerate(segments):
            if s.reference != t.reference:
                continue
            overlap = min(s.track_end, t.track_end) - max(s.track_start, t.track_start)
            if overlap > best_overlap:
                best, best_overlap = k, overlap
        true_len = t.track_end - t.track_start
        if best is not None and best_overlap >= min_overlap * true_len:
            s = segments[best]
            used.add(best)
            found += 1
            onset.append(abs(s.track_start - t.track_start))
            union = max(s.track_end, t.track_end) - min(s.track_start, t.track_start)
            ious.append(best_overlap / union)
    def covered(spans):
        total, end = 0.0, -np.inf
        for a, b in sorted(spans):
            if b > end:
                total += b - max(a, end)
                end = b
        return total
    # A segment that touches any planted sample of its reference is partial
    # credit, not a false report; one that touches none is.
    false = sum(
        1 for k, s in enumerate(segments)
        if k not in used and not any(
            t.reference == s.reference and min(s.track_end, t.track_end) > max(s.track_start, t.track_start)
            for t in truth)
    )
    return CaseScore(
        len(truth), found, onset, ious, false,
        covered([(t.track_start, t.track_end) for t in truth]) / duration,
        covered([(s.track_start, s.track_end) for s in segments]) / duration,
        duration / 60.0,
    )


@dataclass
class BenchmarkRow:
    condition: str
    n: int                       # planted samples
    recall: float
    onset_error_s: float | None  # median, located samples
    iou: float | None            # mean, located samples
    false_per_minute: float
    share_error: float           # mean |reported share - true share| per track, in share points


def _summarise(condition: str, scores: Sequence[CaseScore]) -> BenchmarkRow:
    n = sum(s.n_truth for s in scores)
    onsets = [e for s in scores for e in s.onset_errors]
    ious = [v for s in scores for v in s.ious]
    return BenchmarkRow(
        condition, n, sum(s.found for s in scores) / n if n else 0.0,
        float(np.median(onsets)) if onsets else None,
        float(np.mean(ious)) if ious else None,
        sum(s.false_segments for s in scores) / max(sum(s.minutes for s in scores), 1e-9),
        float(np.mean([abs(s.reported_share - s.true_share) for s in scores])),
    )


BASELINE = {"length_s": 2.0, "level_db": -6.0, "chain": None}
CONDITIONS: list[tuple[str, dict]] = [
    ("baseline: 2 s, -6 dB, unedited", {}),
    ("length 1 s", {"length_s": 1.0}),
    ("length 4 s", {"length_s": 4.0}),
    ("length 8 s", {"length_s": 8.0}),
    ("level 0 dB", {"level_db": 0.0}),
    ("level -12 dB", {"level_db": -12.0}),
    ("edit: low-pass 3 kHz + reverb", {"chain": "lowpass=3000,reverb=0.3"}),
    ("edit: mp3 64k", {"chain": "mp3=64k"}),
    ("edit: pitch +1 semitone", {"chain": "pitch=1"}),
    ("edit: speed +5%", {"chain": "speed=1.05"}),
    ("looped: same 2 s excerpt", {"loop": True}),
    ("nothing planted", {"count": 0}),
]


def run_benchmark(
    recordings: dict[str, Audio],
    make_finder: Callable[[dict[str, Audio]], SampleFinder],
    *,
    conditions: Sequence[tuple[str, dict]] | None = None,
    plants_per_track: int = 3,
    seed: int = 0,
    repeats: int = 1,
) -> list[BenchmarkRow]:
    """Each recording takes a turn as the host, with the rest as the catalog.
    One factor changes per condition; everything else stays at `BASELINE`.
    `repeats` reruns every case with fresh random placements and pools them."""
    recordings = dict(recordings)
    for name in related_recordings(recordings, make_finder):
        del recordings[name]
    if len(recordings) < 3:
        raise ValueError("the benchmark needs at least three unrelated recordings")
    conditions = CONDITIONS if conditions is None else conditions
    scores: dict[str, list[CaseScore]] = {name: [] for name, _ in conditions}
    for h, host_name in enumerate(sorted(recordings)):
        host = recordings[host_name]
        catalog = {n: a for n, a in recordings.items() if n != host_name}
        finder = make_finder(catalog)
        for c, (name, change) in enumerate(conditions):
            for repeat in range(repeats):
                settings = {**BASELINE, "count": plants_per_track, **change}
                rng = np.random.default_rng([seed, h, c, repeat])
                count = settings.pop("count")
                try:
                    plants = (random_plants(catalog, host.duration, rng, count=count, **settings)
                              if count else [])
                except ValueError:
                    break   # this host is too short for this condition; the row's count shows it
                track, truth = plant(host, catalog, plants)
                scores[name].append(score_case(finder.find(track), truth, track.duration))
                if not count:
                    break   # nothing random about an unmodified host
    return [_summarise(name, scores[name]) for name, _ in conditions]


def related_recordings(
    recordings: dict[str, Audio], make_finder: Callable[[dict[str, Audio]], SampleFinder]
) -> list[str]:
    """Recordings to leave out so that no two left in share audio. A host
    that really contains part of a catalog recording would be scored as a
    false report, and would mislead about the finder. Of each related
    pair, the one later in name order is dropped. 'Related' is the
    finder's strict sense: a match far outside the stray level."""
    if len(recordings) < 2:
        return []
    dropped: set[str] = set()
    for name, other, _ in make_finder(dict(recordings)).related:
        if name not in dropped and other not in dropped:
            dropped.add(max(name, other))
    return sorted(dropped)


def format_benchmark(rows: Sequence[BenchmarkRow]) -> str:
    lines = ["| condition | planted | found | onset error | IoU | false / min | share error |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        onset = "-" if r.onset_error_s is None else f"{r.onset_error_s:.2f} s"
        iou = "-" if r.iou is None else f"{r.iou:.2f}"
        # Never show "0%" next to an onset error: one sample found in three
        # hundred rounds to zero, and the row then looks self-contradictory.
        if r.n == 0:
            recall = "-"
        elif 0 < r.recall < 0.005:
            recall = "<1%"
        else:
            recall = f"{r.recall:.0%}"
        lines.append(f"| {r.condition} | {r.n} | {recall} | {onset} | {iou} | "
                     f"{r.false_per_minute:.2f} | {r.share_error * 100:.1f} pts |")
    return "\n".join(lines)
