"""Sample detection and attribution: where does catalog audio appear
inside a track, how often, and what share of the track is it?

Identification asks whether a track is a known recording. This asks which
stretches of a track come from which recordings: a two-second vocal hit
dropped into a new song, a four-bar loop repeated thirty times.

    finder = SampleFinder(FingerprintIndex(), catalog)
    report = finder.report(track)
    report.segments        # each use, with timecodes in the track and in the source
    report.references      # per source: seconds, share of the track, uses
    allocate(report, "time")

What it produces is evidence. Turning evidence into money is a separate,
replaceable rule (`ALLOCATION_RULES`), because time and number of uses
give different answers and choosing between them is a licensing decision.
There is deliberately no prominence-weighted rule: `Segment.strength`
tracks how much of a source's evidence survives in the mix, but it is not
a loudness measurement and should not be priced as one.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Callable, Sequence

import numpy as np

from .audio import crop
from .fingerprint import Alignment, Matcher
from .types import Audio

UNATTRIBUTED = "unattributed"


@dataclass
class Segment:
    """One use of a reference inside the track."""

    reference: str
    track_start: float
    track_end: float
    ref_start: float
    ref_end: float
    score: float              # strongest single-window evidence, on the matcher's scale
    strength: float | None = None   # 0..1: share of the source's own evidence that survives in the mix

    @property
    def duration(self) -> float:
        return self.track_end - self.track_start


@dataclass
class Loop:
    """The same stretch of a reference used more than once."""

    reference: str
    ref_start: float
    ref_end: float
    uses: int
    track_starts: list[float]


@dataclass
class ReferenceUse:
    reference: str
    seconds: float            # track time covered by this reference
    share: float              # seconds / track duration
    uses: int
    mean_strength: float | None


@dataclass
class AttributionReport:
    duration: float
    segments: list[Segment] = field(default_factory=list)
    references: list[ReferenceUse] = field(default_factory=list)
    loops: list[Loop] = field(default_factory=list)
    attributed_seconds: float = 0.0   # union over all references
    floor: float = 0.0
    window_s: float = 0.0

    @property
    def attributed_share(self) -> float:
        return self.attributed_seconds / self.duration if self.duration else 0.0

    def to_dict(self) -> dict:
        out = asdict(self)
        out["attributed_share"] = self.attributed_share
        return out


# --- finding ------------------------------------------------------------------

def _pool(alignments: Sequence[Alignment], delta_tol_s: float, gap_s: float) -> list[Alignment]:
    """Pool alignments of one track that agree on the offset and touch in
    time: timing drift and frame rounding spread one true alignment over
    neighbouring offsets. Their evidence adds."""
    pooled: list[Alignment] = []
    for a in sorted(alignments, key=lambda a: (a.track_id, a.start_s)):
        match = next(
            (m for m in reversed(pooled)
             if m.track_id == a.track_id and abs(m.delta_s - a.delta_s) <= delta_tol_s
             and a.start_s <= m.end_s + gap_s),
            None,
        )
        if match is None:
            pooled.append(Alignment(a.track_id, a.delta_s, a.score, a.start_s, a.end_s))
        else:
            total = match.score + a.score
            match.delta_s = (match.delta_s * match.score + a.delta_s * a.score) / total
            match.score = total
            match.end_s = max(match.end_s, a.end_s)
    return pooled


class SampleFinder:
    def __init__(
        self,
        index: Matcher,
        catalog: dict[str, Audio],
        *,
        window_s: float = 30.0,
        hop_s: float = 25.0,
        delta_tol_s: float = 0.05,
        merge_gap_s: float = 2.0,
        min_duration_s: float = 0.25,
        floor: float | None = None,
        margin: float = 1.0,
        null_seconds: float = 600.0,
        seed: int = 0,
    ):
        """`index` must be empty; the catalog is added here and kept, since
        calibrating the floor and measuring strength both need its audio.

        The index must report every alignment and its extent (an
        `alignments` method, as `FingerprintIndex` has). A matcher that
        returns only its best match per reference cannot separate repeated
        uses or place a sample's edges, and is refused. The track is read
        in long overlapping chunks, and each run of agreeing hashes is a
        candidate.

        The floor is the evidence a candidate must beat to start a segment.
        It is measured, not assumed: catalog recordings are run through the
        same procedure against every reference except themselves, which is
        what unrelated audio looks like to this matcher. Each recording's
        strongest such candidate is noted, and the floor is the median of
        those plus `margin`. Up to `null_seconds` of catalog audio is used.
        This is a loose bound on false segments, not a calibrated rate.

        The median, not the maximum, because catalogs contain recordings
        that really do share audio: alternate versions, a shared intro, two
        cuts from one session. One such pair would otherwise set the floor
        for everything. Pairs that beat the floor are listed in `related`,
        and are worth looking at before trusting a report."""
        if not hasattr(index, "alignments"):
            raise TypeError(
                f"{type(index).__name__} has no alignments() method. Sample finding needs every "
                "alignment with its extent, which FingerprintIndex provides."
            )
        if len(index) != 0:
            raise ValueError("pass an empty index; SampleFinder adds the catalog itself")
        if not catalog:
            raise ValueError("the catalog is empty")
        self.index, self.catalog = index, dict(catalog)
        for name, audio in self.catalog.items():
            index.add(name, audio)
        self._align = index.alignments
        self.window_s, self.hop_s = window_s, hop_s
        if self.hop_s <= 0 or self.window_s < self.hop_s:
            raise ValueError("need 0 < hop_s <= window_s")
        self.delta_tol_s, self.merge_gap_s, self.min_duration_s = delta_tol_s, merge_gap_s, min_duration_s
        self.related: list[tuple[str, str, float]] = []   # (recording, matches, evidence)
        self.floor = self._calibrate(margin, null_seconds, seed) if floor is None else float(floor)

    def _candidates(self, track: Audio) -> list[Alignment]:
        """Pooled alignments over the whole track, in track time, with
        `delta_s` as reference time minus track time."""
        out: list[Alignment] = []
        starts = np.arange(0.0, max(track.duration - self.window_s, 0.0) + 1e-9, self.hop_s)
        for w0 in starts:
            window = crop(track, float(w0), self.window_s)
            for a in _pool(self._align(window), self.delta_tol_s, self.merge_gap_s):
                out.append(Alignment(a.track_id, a.delta_s - w0, a.score, a.start_s + w0, a.end_s + w0))
        return out

    def _calibrate(self, margin: float, null_seconds: float, seed: int) -> float:
        if len(self.catalog) < 2:
            raise ValueError(
                "calibrating the floor needs at least two catalog recordings; "
                "pass floor=... for a single-recording catalog"
            )
        rng = np.random.default_rng(seed)
        names = list(self.catalog)
        rng.shuffle(names)
        best: list[tuple[str, str, float]] = []
        used = 0.0
        for name in names:
            if used >= null_seconds:
                break
            audio = self.catalog[name]
            if audio.duration > null_seconds - used:
                audio = crop(audio, 0.0, null_seconds - used)
            used += audio.duration
            others = [a for a in self._candidates(audio) if a.track_id != name]
            top = max(others, key=lambda a: a.score, default=None)
            best.append((name, top.track_id if top else "", top.score if top else 0.0))
        floor = float(np.median([score for _, _, score in best])) + margin
        self.related = sorted((b for b in best if b[2] > floor), key=lambda b: -b[2])
        return floor

    def find(self, track: Audio) -> list[Segment]:
        """Every stretch of the track that lines up with a catalog recording.

        Two thresholds, as in edge detection. A candidate must beat the
        floor to start a segment. Once a segment exists, weaker
        alignments that continue it (same reference, same offset, touching
        it in time) extend it. A sample's edges and the stretches where
        other material covers it give little evidence on their own, and
        would otherwise be cut off."""
        strong: list[Alignment] = []
        weak: list[Alignment] = []
        for hit in self._candidates(track):
            (strong if hit.score > self.floor else weak).append(hit)

        def continues(segment: Segment, hit: Alignment) -> bool:
            return (
                segment.reference == hit.track_id
                and abs((segment.ref_start - segment.track_start) - hit.delta_s) <= self.delta_tol_s
                and hit.start_s <= segment.track_end + self.merge_gap_s
                and hit.end_s >= segment.track_start - self.merge_gap_s
            )

        def absorb(segment: Segment, hit: Alignment) -> None:
            delta = segment.ref_start - segment.track_start
            segment.track_start = min(segment.track_start, hit.start_s)
            segment.track_end = max(segment.track_end, hit.end_s)
            segment.ref_start = segment.track_start + delta
            segment.ref_end = segment.track_end + delta
            segment.score = max(segment.score, hit.score)

        segments: list[Segment] = []
        for hit in sorted(strong, key=lambda a: (a.track_id, a.start_s)):
            match = next((s for s in reversed(segments) if continues(s, hit)), None)
            if match is None:
                segments.append(Segment(hit.track_id, hit.start_s, hit.end_s,
                                        hit.start_s + hit.delta_s, hit.end_s + hit.delta_s,
                                        hit.score))
            else:
                absorb(match, hit)
        pending = sorted(weak, key=lambda a: a.start_s)
        grew = True
        while grew and pending:
            grew, rest = False, []
            for hit in pending:
                match = next((s for s in segments if continues(s, hit)), None)
                if match is None:
                    rest.append(hit)
                else:
                    absorb(match, hit)
                    grew = True
            pending = rest
        segments = [s for s in segments if s.duration >= self.min_duration_s]
        segments = _drop_shadowed(segments)
        verified = []
        for segment in segments:
            segment.strength = self._strength(track, segment)
            # Second look: the segment's own stretch of audio, queried alone,
            # must still line up with the reference at this offset. A segment
            # assembled from scraps that do not hold together fails it.
            if segment.strength is None or segment.strength > 0:
                verified.append(segment)
        return sorted(verified, key=lambda s: (s.track_start, s.reference))

    def _strength(self, track: Audio, segment: Segment) -> float | None:
        """Evidence in the mix as a share of the evidence the same stretch
        of the reference gives on its own. 1.0 is the source playing alone;
        it falls as the source gets quieter under other material or is
        edited. A proxy for prominence, not a loudness measurement."""
        def evidence(audio: Audio, offset: float) -> float:
            return sum(a.score for a in self._align(audio)
                       if a.track_id == segment.reference
                       and abs(a.delta_s - offset) <= self.delta_tol_s)

        in_mix = evidence(crop(track, segment.track_start, segment.duration), segment.ref_start)
        if in_mix < 2:
            return 0.0
        source = self.catalog[segment.reference]
        alone = evidence(crop(source, max(segment.ref_start, 0.0), segment.duration),
                         max(segment.ref_start, 0.0))
        return float(min(in_mix / alone, 1.0)) if alone > 0 else None

    def report(self, track: Audio) -> AttributionReport:
        segments = self.find(track)
        report = AttributionReport(track.duration, segments, floor=self.floor, window_s=self.window_s)
        for reference in sorted({s.reference for s in segments}):
            own = [s for s in segments if s.reference == reference]
            seconds = _union_seconds([(s.track_start, s.track_end) for s in own])
            strengths = [s.strength for s in own if s.strength is not None]
            report.references.append(ReferenceUse(
                reference, seconds, seconds / track.duration if track.duration else 0.0, len(own),
                float(np.mean(strengths)) if strengths else None,
            ))
        report.references.sort(key=lambda r: -r.seconds)
        report.attributed_seconds = _union_seconds([(s.track_start, s.track_end) for s in segments])
        report.loops = find_loops(segments)
        return report


def _drop_shadowed(segments: Sequence[Segment], cover: float = 0.8, ratio: float = 5.0) -> list[Segment]:
    """Drop a segment that lies inside a far stronger segment of the same
    reference. Music repeats itself, so a stretch that truly comes from a
    recording also lines up, weakly, with that recording's other verses.
    Those echoes are not further uses. Repeated uses of a sample sit at
    different times in the track and are untouched."""
    kept = []
    for s in segments:
        shadowed = any(
            o is not s and o.reference == s.reference and o.score >= ratio * s.score
            and min(o.track_end, s.track_end) - max(o.track_start, s.track_start) >= cover * s.duration
            for o in segments
        )
        if not shadowed:
            kept.append(s)
    return kept


def _union_seconds(spans: Sequence[tuple[float, float]]) -> float:
    total, end = 0.0, -np.inf
    for start, stop in sorted(spans):
        if stop > end:
            total += stop - max(start, end)
            end = stop
    return float(total)


def find_loops(segments: Sequence[Segment], min_overlap: float = 0.5) -> list[Loop]:
    """Group segments that use the same stretch of the same reference."""
    loops: list[tuple[Loop, list[Segment]]] = []
    for segment in sorted(segments, key=lambda s: (s.reference, s.ref_start)):
        for loop, members in loops:
            if loop.reference != segment.reference:
                continue
            overlap = min(loop.ref_end, segment.ref_end) - max(loop.ref_start, segment.ref_start)
            shorter = min(loop.ref_end - loop.ref_start, segment.ref_end - segment.ref_start)
            if shorter > 0 and overlap / shorter >= min_overlap:
                members.append(segment)
                loop.ref_start = min(loop.ref_start, segment.ref_start)
                loop.ref_end = max(loop.ref_end, segment.ref_end)
                break
        else:
            loops.append((Loop(segment.reference, segment.ref_start, segment.ref_end, 0, []), [segment]))
    out = []
    for loop, members in loops:
        if len(members) > 1:
            loop.uses = len(members)
            loop.track_starts = sorted(m.track_start for m in members)
            out.append(loop)
    return out


# --- allocation --------------------------------------------------------------

def _shared_seconds(report: AttributionReport, weight: Callable[[Segment], float]) -> dict[str, float]:
    """Track seconds per reference, with any moment covered by several
    segments split between them in proportion to `weight`."""
    edges = sorted({t for s in report.segments for t in (s.track_start, s.track_end)})
    totals: dict[str, float] = {}
    for a, b in zip(edges, edges[1:]):
        active = [s for s in report.segments if s.track_start <= a and s.track_end >= b]
        weights = np.array([max(weight(s), 0.0) for s in active])
        if not len(active) or weights.sum() <= 0:
            continue
        for segment, w in zip(active, weights / weights.sum()):
            totals[segment.reference] = totals.get(segment.reference, 0.0) + (b - a) * w
    return totals


def _by_time(report: AttributionReport) -> dict[str, float]:
    """Share of the track's duration. Overlaps are split evenly, and the
    time no reference covers is `unattributed`."""
    shares = {k: float(v / report.duration)
              for k, v in _shared_seconds(report, lambda s: 1.0).items()}
    shares[UNATTRIBUTED] = float(max(1.0 - sum(shares.values()), 0.0))
    return shares


def _by_uses(report: AttributionReport) -> dict[str, float]:
    """Each use counts once, however long. Shares are of the uses found,
    so there is no unattributed part."""
    total = len(report.segments)
    return {r.reference: r.uses / total for r in report.references} if total else {}


ALLOCATION_RULES: dict[str, Callable[[AttributionReport], dict[str, float]]] = {
    "time": _by_time,
    "uses": _by_uses,
}


def allocate(report: AttributionReport, rule: str = "time") -> dict[str, float]:
    """Shares under one rule. The rules disagree by design; see each one."""
    if rule not in ALLOCATION_RULES:
        raise ValueError(f"unknown rule {rule!r}; choose from {', '.join(ALLOCATION_RULES)}")
    return ALLOCATION_RULES[rule](report)


def format_report(report: AttributionReport, name: str = "track") -> str:
    def clock(seconds: float) -> str:
        return f"{int(seconds // 60)}:{seconds % 60:05.2f}"

    lines = [f"{name}: {clock(report.duration)} long, "
             f"{report.attributed_share:.1%} attributed to {len(report.references)} recording(s)\n"]
    if not report.segments:
        lines.append("No catalog audio found above the floor.")
        return "\n".join(lines)
    lines.append(f"{'in track':<21}{'source':<26}{'in source':<21}{'strength':>9}")
    for s in report.segments:
        strength = "-" if s.strength is None else f"{s.strength:.0%}"
        lines.append(f"{clock(s.track_start)} - {clock(s.track_end):<11}{s.reference[:24]:<26}"
                     f"{clock(max(s.ref_start, 0))} - {clock(max(s.ref_end, 0)):<11}{strength:>9}")
    lines.append(f"\n{'source':<26}{'seconds':>9}{'share':>8}{'uses':>6}{'strength':>10}")
    for r in report.references:
        strength = "-" if r.mean_strength is None else f"{r.mean_strength:.0%}"
        lines.append(f"{r.reference[:24]:<26}{r.seconds:>9.1f}{r.share:>8.1%}{r.uses:>6}{strength:>10}")
    for loop in report.loops:
        starts = ", ".join(clock(t) for t in loop.track_starts)
        lines.append(f"\nloop: {loop.reference} {clock(max(loop.ref_start, 0))} - "
                     f"{clock(max(loop.ref_end, 0))} used {loop.uses} times, at {starts}")
    return "\n".join(lines)
