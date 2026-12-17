"""One scoreboard: a candidate transformation against every detector.

`bench_track` answers "which detectors still catch this track after the
transformation?" for one recording. `bench_set` asks the same of a folder
and reports rates. Both return plain dataclasses, so the command line and
any other front end print the same result.

Two kinds of detector:

- **identify**: a matcher. The original goes into an index with other
  recordings; the transformed clip is the query. It counts as detected
  when the original is the top match *and* scores above the floor: the
  highest score the original gets from unrelated audio put through the
  same transformation. Rank alone is not enough. A matcher whose scores
  have collapsed still ranks something first, and with a handful of
  candidates that is the right track by luck fairly often.
- **score**: a stage that scores audio on its own (synthetic voice,
  synthetic song, watermark). Scores are compared before and after. These
  only say something when the original is flagged to begin with.

All audio is decoded at one rate (16 kHz) and each detector resamples as it
needs, so a row is the same signal for every detector.
"""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from .audio import crop, load
from .degrade import Degradation
from .embedding import EmbeddingIndex, spectral_embedder
from .fingerprint import FingerprintIndex
from .metrics import threshold_at_fpr
from .synth import make_track
from .types import Audio
from .versionid import VersionIndex

BENCH_SR = 16000
TARGET = "__target__"
NULL_QUERIES = 32   # unrelated clips used to set the floor in the single-track view
AUDIO_EXTS = {".wav", ".flac", ".ogg", ".mp3", ".opus", ".m4a", ".aac"}


@dataclass(frozen=True)
class Detector:
    name: str
    kind: str                       # "identify" | "score"
    build: Callable[[], object]     # an empty Matcher, or a Stage
    summary: str
    default: bool = True            # False: needs weights or extras, so opt-in
    scope: str = "clip"             # "clip" | "track": what an identify detector is queried with


def _neural():
    from .neural import laion_index   # added by the neural fingerprint work

    return laion_index()


def _spoof():
    from .spoof import SpoofStage

    path = os.environ.get("ACRLAB_W2V2_AASIST_ONNX")
    if not path:
        raise FileNotFoundError("set ACRLAB_W2V2_AASIST_ONNX to the w2v2-aasist.onnx file")
    return SpoofStage.from_w2v2_aasist_onnx(path)


def _synthetic_song():
    from .stages import SyntheticSongStage

    return SyntheticSongStage()


def _watermark():
    from .stages import WatermarkStage

    return WatermarkStage()


DETECTORS: dict[str, Detector] = {
    d.name: d
    for d in (
        Detector("landmark", "identify", FingerprintIndex, "landmark fingerprint (exact recording)"),
        Detector(
            "spectral", "identify",
            lambda: EmbeddingIndex(spectral_embedder(), hop_s=0.125, query_stride=4),
            "untrained spectral embedding (exact recording)",
        ),
        Detector("chroma", "identify", VersionIndex,
                 "chroma 2DFTM version ID (same composition)", scope="track"),
        Detector("neural", "identify", _neural, "trained neural fingerprint", default=False),
        Detector("spoof", "score", _spoof, "W2V2-AASIST synthetic voice", default=False),
        Detector("synthetic_song", "score", _synthetic_song, "SONICS synthetic song", default=False),
        Detector("watermark", "score", _watermark, "AudioSeal watermark", default=False),
    )
}


def select_detectors(spec: str | Sequence[str] | None = None) -> list[Detector]:
    """`None` or "default": the detectors that need no weights. "all":
    every registered detector. Otherwise a comma-separated list of names."""
    if spec is None or spec == "default":
        return [d for d in DETECTORS.values() if d.default]
    if spec == "all":
        return list(DETECTORS.values())
    names = [n.strip() for n in (spec.split(",") if isinstance(spec, str) else spec) if n.strip()]
    unknown = [n for n in names if n not in DETECTORS]
    if unknown or not names:
        raise ValueError(
            f"unknown detector(s) {', '.join(unknown) or '(none given)'}; "
            f"choose from {', '.join(DETECTORS)}, 'default' or 'all'"
        )
    return [DETECTORS[n] for n in names]


def _build(detectors: Sequence[Detector]) -> tuple[list[tuple[Detector, object]], list[tuple[str, str]]]:
    """Instantiate each detector; one that cannot load is skipped with the reason."""
    built, skipped = [], []
    for detector in detectors:
        try:
            built.append((detector, detector.build()))
        except Exception as exc:  # noqa: BLE001 - missing extras, weights or files
            reason = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
            skipped.append((detector.name, f"{type(exc).__name__}: {reason}"))
    return built, skipped


# --- backgrounds -------------------------------------------------------------

def default_background(exclude: Path | None = None) -> dict[str, Audio]:
    """Recordings to rank the target against: the bundled public-domain
    clips when the repository is present, synthetic tracks otherwise."""
    folder = Path(__file__).resolve().parents[2] / "data" / "quick_samples"
    files = sorted(folder.glob("*.flac")) if folder.is_dir() else []
    if exclude is not None:
        files = [p for p in files if p.resolve() != Path(exclude).resolve()]
    if files:
        return {p.stem: load(p, sr=BENCH_SR) for p in files}
    return {f"synthetic-{i}": make_track(9000 + i, duration_s=30.0) for i in range(8)}


def load_folder(
    folder: str | Path, limit: int | None = None, exclude: str | Path | None = None,
) -> tuple[dict[str, Audio], list[tuple[Path, str]]]:
    """Every readable audio file under `folder`, decoded at the bench rate.
    `exclude` leaves one file out: a background must not contain the target,
    or the floor becomes the target's own score."""
    root = Path(folder).expanduser()
    if not root.is_dir():
        raise ValueError(f"not a directory: {root}")
    skip = Path(exclude).resolve() if exclude is not None else None
    tracks: dict[str, Audio] = {}
    unreadable = []
    for path in sorted(p for p in root.rglob("*") if p.suffix.lower() in AUDIO_EXTS):
        if skip is not None and path.resolve() == skip:
            continue
        if limit is not None and len(tracks) >= limit:
            break
        try:
            tracks[str(path.relative_to(root))] = load(path, sr=BENCH_SR)
        except (OSError, RuntimeError, ValueError) as exc:
            unreadable.append((path, f"{type(exc).__name__}: {exc}"))
    return tracks, unreadable


# --- one track ---------------------------------------------------------------

@dataclass
class BenchRow:
    detector: str
    kind: str
    clean: float | None             # score on the original
    transformed: float | None       # score after the transformation
    retained: float | None          # transformed / clean
    detected_clean: bool | None     # None: this detector has no verdict (no threshold)
    detected: bool | None
    note: str = ""
    floor: float | None = None      # identify: best score unrelated audio gets against the original

    @property
    def evaded(self) -> bool:
        """Caught before the transformation and not after."""
        return self.detected_clean is True and self.detected is False


@dataclass
class BenchResult:
    track: str
    transformation: str
    start_s: float
    duration_s: float
    n_background: int
    rows: list[BenchRow] = field(default_factory=list)
    skipped: list[tuple[str, str]] = field(default_factory=list)
    # Background recordings left out as copies of the track: (name, its score, the track's own score)
    dropped_background: list[tuple[str, float, float]] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def near_duplicates(
    track: Audio, clip: Audio, background: dict[str, Audio], ratio: float = 0.5,
) -> list[tuple[str, float, float]]:
    """Background recordings that are the track itself under another name:
    a copy, a re-encode, a watermarked or remastered variant.

    The clean clip is matched against the track and the background with the
    landmark fingerprint. Unrelated audio scores a handful of hashes
    against hundreds or thousands for the track, so anything reaching
    `ratio` of the track's own score shares its audio. Left in, such a
    recording becomes the runner-up and sets the floor, and every row then
    measures the transformation against the duplicate."""
    if not background:
        return []
    index = FingerprintIndex()
    index.add(TARGET, track)
    for name, audio in background.items():
        index.add(name, audio)
    scores = {m.track_id: float(m.score) for m in index.query(clip, top_k=len(background) + 1)}
    own = scores.get(TARGET, 0.0)
    if own <= 0:
        return []
    return [(name, score, own) for name, score in scores.items()
            if name != TARGET and score >= ratio * own]


def _ratio(after: float | None, before: float | None) -> float | None:
    if after is None or before is None or not np.isfinite(after) or not np.isfinite(before):
        return None
    return float(after / before) if before > 0 else None


def _identify(index, query: Audio, n: int) -> tuple[float, int | None, float]:
    """(target score, target rank or None, best other score)."""
    matches = index.query(query, top_k=n)
    target_rank, target_score, best_other = None, 0.0, 0.0
    for rank, match in enumerate(matches, start=1):
        if match.track_id == TARGET:
            target_rank, target_score = rank, float(match.score)
        elif best_other == 0.0:
            best_other = float(match.score)
    return target_score, target_rank, best_other


def _identify_note(rank: int | None, score: float, best_other: float, n: int, floor: float) -> str:
    if rank is None:
        return "original not among the matches"
    if rank > 1:
        return f"original ranked {rank} of {n}"
    if score <= floor:
        return f"top match, but no stronger than unrelated audio ({score:.3g} vs floor {floor:.3g})"
    if best_other > 0:
        return f"top match, {score / best_other:.1f}x the runner-up"
    return "top match, nothing else scored"


def _null_windows(background: dict[str, Audio], duration_s: float) -> list[Audio]:
    """About NULL_QUERIES clips spread evenly over the background recordings.
    A floor taken from a handful of clips is easy to clear by chance."""
    if not background:
        return []
    per_track = max(1, int(np.ceil(NULL_QUERIES / len(background))))
    clips = []
    for audio in background.values():
        last = max(audio.duration - duration_s, 0.0)
        count = per_track if last > 0 else 1
        clips += [crop(audio, start, duration_s) for start in np.linspace(0.0, last, count)]
    return clips


def _floor(null_scores: Sequence[float], fpr: float = 0.01) -> float:
    """Score an unrelated query must not exceed more than `fpr` of the time.
    With fewer than 1 / fpr null queries this is simply the highest one."""
    return threshold_at_fpr(np.asarray(null_scores, dtype=float), fpr) if len(null_scores) else 0.0


def _stage_verdict(stage, audio: Audio) -> tuple[float, bool | None]:
    findings = stage.run(audio)
    if not findings:
        return float("nan"), None
    top = max(findings, key=lambda f: -np.inf if np.isnan(f.score) else f.score)
    calibrated = top.detail.get("calibrated", True) if isinstance(top.detail, dict) else True
    return float(top.score), (any(f.flagged for f in findings) if calibrated else None)


def bench_track(
    track: Audio,
    transform: Degradation,
    *,
    detectors: Sequence[Detector] | None = None,
    background: dict[str, Audio] | None = None,
    start_s: float = 0.0,
    duration_s: float = 10.0,
    track_name: str = "track",
    transformation: str | None = None,
    drop_duplicates: bool = True,
) -> BenchResult:
    """Score one transformation of one track against each detector.

    The clip `[start_s, start_s + duration_s)` is what gets transformed and
    queried. Detectors with `scope="track"` (version ID) are queried with
    the whole track, transformed, since a cover is a whole performance.

    Background recordings that are copies of the track are left out and
    listed in the result (`near_duplicates`); pass `drop_duplicates=False`
    to keep them.
    """
    if duration_s <= 0 or start_s < 0 or start_s >= track.duration:
        raise ValueError(f"clip {start_s:g}s + {duration_s:g}s is outside the {track.duration:.1f}s track")
    background = dict(default_background() if background is None else background)
    clip = crop(track, start_s, duration_s)
    dropped = near_duplicates(track, clip, background) if drop_duplicates else []
    for name, _, _ in dropped:
        del background[name]
    clip_transformed = transform(clip)
    track_transformed: Audio | None = None
    # Unrelated queries for the floor: clips of the background recordings
    # (whole recordings for track-scope detectors), put through the same
    # transformation as the candidate.
    null_clips: list[Audio] | None = None
    null_tracks: list[Audio] | None = None
    built, skipped = _build(select_detectors() if detectors is None else detectors)
    result = BenchResult(track_name, transformation or str(transform), start_s,
                         clip.duration, len(background), skipped=skipped,
                         dropped_background=dropped)

    for detector, instance in built:
        if detector.kind == "identify":
            instance.add(TARGET, track)
            for name, audio in background.items():
                instance.add(f"bg:{name}", audio)
            n = len(background) + 1
            if detector.scope == "track":
                if track_transformed is None:
                    track_transformed = transform(track)
                    null_tracks = [transform(audio) for audio in background.values()]
                before, after, nulls = track, track_transformed, null_tracks
            else:
                if null_clips is None:
                    null_clips = [transform(c) for c in _null_windows(background, duration_s)]
                before, after, nulls = clip, clip_transformed, null_clips
            floor = _floor([_identify(instance, query, n)[0] for query in nulls])
            clean, clean_rank, _ = _identify(instance, before, n)
            score, rank, best_other = _identify(instance, after, n)
            result.rows.append(BenchRow(
                detector.name, "identify", clean, score, _ratio(score, clean),
                clean_rank == 1 and clean > floor, rank == 1 and score > floor,
                _identify_note(rank, score, best_other, n, floor), floor,
            ))
        else:
            clean, flagged_clean = _stage_verdict(instance, clip)
            score, flagged = _stage_verdict(instance, clip_transformed)
            if flagged_clean is None:
                note = "no threshold set: scores only"
            elif not flagged_clean:
                note = "original is not flagged, so there is nothing to evade"
            else:
                note = "still flagged" if flagged else "no longer flagged"
            result.rows.append(BenchRow(
                detector.name, "score", clean, score, _ratio(score, clean),
                flagged_clean, flagged, note,
            ))
    return result


def format_bench(result: BenchResult) -> str:
    def number(value: float | None) -> str:
        return "-" if value is None or not np.isfinite(value) else f"{value:.3g}"

    def verdict(row: BenchRow) -> str:
        if row.detected is None:
            return "-"
        if row.evaded:
            return "EVADED"
        if row.detected:
            return "detected"
        return "missed" if row.detected_clean is False else "-"

    lines = [
        f"{result.track}: {result.transformation}",
        f"clip {result.start_s:g}s to {result.start_s + result.duration_s:g}s, "
        f"ranked against {result.n_background} other recordings\n",
        f"{'detector':<16}{'clean':>9}{'after':>9}{'floor':>9}{'kept':>7}  {'verdict':<9} note",
    ]
    for row in result.rows:
        kept = "-" if row.retained is None else f"{row.retained:.0%}"
        lines.append(
            f"{row.detector:<16}{number(row.clean):>9}{number(row.transformed):>9}"
            f"{number(row.floor):>9}{kept:>7}  {verdict(row):<9} {row.note}"
        )
    evaded = [r.detector for r in result.rows if r.evaded]
    judged = [r for r in result.rows if r.detected_clean]
    lines.append(f"\nEvades {len(evaded)} of {len(judged)} detectors that caught the original"
                 + (f": {', '.join(evaded)}" if evaded else "") + ".")
    for name, reason in result.skipped:
        lines.append(f"skipped {name}: {reason}")
    for name, score, own in result.dropped_background:
        lines.append(f"left out of the background: {name} matches the clean track "
                     f"({score:.3g} against the track's own {own:.3g}), so it is a copy or variant of it")
    if result.dropped_background and result.n_background == 0:
        lines.append("nothing is left to rank against; pass --background with unrelated recordings")
    return "\n".join(lines)


# --- a set of tracks ---------------------------------------------------------

@dataclass
class SetRow:
    detector: str
    kind: str
    n: int                          # tracks scored
    detected_clean: float | None    # share caught before the transformation
    detected: float | None          # share caught after
    evaded: float | None            # of those caught before, the share lost
    mean_retained: float | None


@dataclass
class SetResult:
    transformation: str
    n_tracks: int
    duration_s: float
    rows: list[SetRow] = field(default_factory=list)
    skipped: list[tuple[str, str]] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def bench_set(
    tracks: dict[str, Audio],
    transform: Degradation,
    *,
    detectors: Sequence[Detector] | None = None,
    duration_s: float = 10.0,
    seed: int = 0,
    transformation: str | None = None,
) -> SetResult:
    """The scoreboard over many tracks.

    Identify detectors index the whole set, and each track queries it with
    one clip, before and after the transformation. A hit is the track
    ranking first with a score above the floor, where the floor is set by
    the best wrong-track score across the set's queries (1% false-positive
    rate, or the highest one for sets under 100). Score detectors score
    each clip before and after. Clip positions are random but fixed by `seed`.

    This measures identification within the set. For recall at a fixed
    false-positive rate against held-out distractors, use the `eval-*`
    commands with `--recipe`.
    """
    if len(tracks) < 2:
        raise ValueError("a set needs at least two tracks")
    rng = np.random.default_rng(seed)
    clips = {}
    for name, audio in tracks.items():
        start = float(rng.uniform(0, max(audio.duration - duration_s, 0)))
        clips[name] = crop(audio, start, duration_s)
    transformed_clips = {name: transform(clip) for name, clip in clips.items()}
    transformed_tracks: dict[str, Audio] = {}
    built, skipped = _build(select_detectors() if detectors is None else detectors)
    result = SetResult(transformation or str(transform), len(tracks), duration_s, skipped=skipped)

    for detector, instance in built:
        before_hits, after_hits, retained = [], [], []
        if detector.kind == "identify":
            for name, audio in tracks.items():
                instance.add(name, audio)
            observed = []   # per track: (top-1 is self, own score, best wrong-track score), clean and after
            for name, audio in tracks.items():
                if detector.scope == "track":
                    if name not in transformed_tracks:
                        transformed_tracks[name] = transform(audio)
                    before, after = audio, transformed_tracks[name]
                else:
                    before, after = clips[name], transformed_clips[name]
                pair = []
                for query in (before, after):
                    matches = instance.query(query, top_k=len(tracks))
                    own = next((float(m.score) for m in matches if m.track_id == name), 0.0)
                    other = max((float(m.score) for m in matches if m.track_id != name), default=0.0)
                    pair.append((bool(matches) and matches[0].track_id == name, own, other))
                observed.append(pair)
            for which, hits in ((0, before_hits), (1, after_hits)):
                floor = _floor([pair[which][2] for pair in observed])
                hits.extend(pair[which][0] and pair[which][1] > floor for pair in observed)
            retained = [_ratio(pair[1][1], pair[0][1]) for pair in observed]
        else:
            for name in tracks:
                clean, flagged_clean = _stage_verdict(instance, clips[name])
                score, flagged = _stage_verdict(instance, transformed_clips[name])
                before_hits.append(flagged_clean)
                after_hits.append(flagged)
                retained.append(_ratio(score, clean))
        judged = [(b, a) for b, a in zip(before_hits, after_hits) if b is not None and a is not None]
        caught = [(b, a) for b, a in judged if b]
        kept = [r for r in retained if r is not None]
        result.rows.append(SetRow(
            detector.name, detector.kind, len(tracks),
            float(np.mean([b for b, _ in judged])) if judged else None,
            float(np.mean([a for _, a in judged])) if judged else None,
            float(np.mean([not a for _, a in caught])) if caught else None,
            float(np.mean(kept)) if kept else None,
        ))
    return result


def format_set(result: SetResult) -> str:
    def share(value: float | None) -> str:
        return "-" if value is None else f"{value:.0%}"

    lines = [
        f"{result.transformation}",
        f"{result.n_tracks} tracks, one {result.duration_s:g}s clip each\n",
        f"{'detector':<16}{'clean':>8}{'after':>8}{'evaded':>8}{'score kept':>12}",
    ]
    for row in result.rows:
        lines.append(
            f"{row.detector:<16}{share(row.detected_clean):>8}{share(row.detected):>8}"
            f"{share(row.evaded):>8}{share(row.mean_retained):>12}"
        )
    lines.append("\nclean / after: share of tracks detected. evaded: of those detected clean, the share lost.")
    for name, reason in result.skipped:
        lines.append(f"skipped {name}: {reason}")
    return "\n".join(lines)
