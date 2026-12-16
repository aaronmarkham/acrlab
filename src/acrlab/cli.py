from __future__ import annotations

import argparse
import os
import random
import re
import shutil
import sys
import tempfile
from pathlib import Path

from .audio import crop, load
from .degrade import default_suite
from .evaluate import evaluate_fingerprinter, format_table, format_terminal_table
from .fma import FmaDataset
from .embedding import EmbeddingIndex, spectral_embedder
from .fingerprint import FingerprintIndex
from .playback import PlaybackUnavailable, play, write_wav
from .synth import make_cover, make_song, make_track, render
from .types import Audio
from .versionid import (
    VersionIndex,
    evaluate_versions,
    format_version_table,
    load_work_folders,
)

AUDIO_EXTS = {".wav", ".flac", ".ogg", ".mp3", ".opus", ".m4a", ".aac"}


def _load_dir(path: str) -> dict[str, object]:
    files = sorted(p for p in Path(path).rglob("*") if p.suffix.lower() in AUDIO_EXTS)
    return {p.stem: load(p) for p in files}


def _load_dataset(path: str | Path, tracks: int, seed: int) -> tuple[dict[str, Audio], list[Audio]]:
    root = Path(path).expanduser()
    if not root.is_dir():
        raise ValueError(f"dataset directory does not exist: {root}")
    files = sorted(p for p in root.rglob("*") if p.suffix.lower() in AUDIO_EXTS)
    random.Random(seed).shuffle(files)

    references = {}
    distractors = []
    for audio_path in files:
        try:
            audio = load(audio_path)
        except (OSError, RuntimeError) as exc:
            print(f"Skipping unreadable audio {audio_path}: {exc}", file=sys.stderr)
            continue
        if len(references) < tracks:
            track_id = audio_path.stem
            if track_id in references:
                continue
            references[track_id] = audio
        elif len(distractors) < tracks:
            distractors.append(audio)
        if len(references) == tracks and len(distractors) == tracks:
            return references, distractors

    raise ValueError(
        f"dataset contains only {len(references)} usable references and "
        f"{len(distractors)} usable distractors; requested {tracks} of each"
    )


MATCHERS = {
    "landmark": FingerprintIndex,
    "spectral": lambda: EmbeddingIndex(spectral_embedder(), hop_s=0.125, query_stride=4),
    "neural": lambda: _neural_index(),
}


class MissingExtra(RuntimeError):
    """An optional dependency the chosen command needs is not installed."""


def _neural_index():
    try:
        import torch  # noqa: F401
        import torchaudio  # noqa: F401
    except ImportError as exc:
        raise MissingExtra(
            f"the neural matcher needs torch and torchaudio ({exc.name} is missing); "
            'install them with: pip install "acrlab[neural]"'
        ) from exc
    from .neural import laion_index

    return laion_index()


def _report(
    references,
    distractors,
    fpr: float,
    matcher: str = "landmark",
    output_format: str = "terminal",
) -> None:
    index = MATCHERS[matcher]()
    for track_id, audio in references.items():
        index.add(track_id, audio)
    rows = evaluate_fingerprinter(index, references, distractors, fpr=fpr)
    if output_format == "markdown":
        print(f"{matcher}: {len(references)} reference tracks, {len(distractors)} distractors\n")
        print(format_table(rows, fpr))
        return

    reference_label = "reference" if len(references) == 1 else "references"
    distractor_label = "distractor" if len(distractors) == 1 else "distractors"
    print("AUDIO FINGERPRINT ROBUSTNESS")
    print(
        f"Matcher: {matcher} · {len(references)} {reference_label} · "
        f"{len(distractors)} {distractor_label} · 5s queries\n"
    )
    use_color = sys.stdout.isatty() and "NO_COLOR" not in os.environ
    print(format_terminal_table(rows, fpr, color=use_color))


def _choose_effect(names: list[str]) -> str:
    print("Choose a degradation:")
    for number, name in enumerate(names, start=1):
        print(f"  {number:2}. {name}")
    while True:
        try:
            choice = int(input("> "))
            return names[choice - 1]
        except (ValueError, IndexError):
            print(f"Enter a number from 1 to {len(names)}.")


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")


def _save_pair(
    directory: str | Path,
    source_name: str,
    effect_name: str,
    original_path: Path,
    degraded_path: Path,
) -> tuple[Path, Path]:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    stem = _slug(source_name) or "audio"
    original_out = directory / f"{stem}-original.wav"
    degraded_out = directory / f"{stem}-{_slug(effect_name)}.wav"
    shutil.copy2(original_path, original_out)
    shutil.copy2(degraded_path, degraded_out)
    print(f"Saved {original_out}")
    print(f"Saved {degraded_out}")
    return original_out, degraded_out


def _audition(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    suite = default_suite()
    if args.list_effects:
        print("\n".join(suite))
        return

    effect_name = args.effect
    if effect_name is None:
        if sys.stdin.isatty() and not args.no_interactive:
            effect_name = _choose_effect(list(suite))
        else:
            effect_name = "speed +5%"

    if args.start < 0:
        parser.error("--start must be zero or greater")
    if args.duration <= 0:
        parser.error("--duration must be greater than zero")

    if args.audio:
        source_path = Path(args.audio)
        audio = load(source_path)
        source_name = source_path.stem
        if args.start >= audio.duration:
            parser.error(
                f"--start ({args.start:g}s) is outside the {audio.duration:.2f}s audio file"
            )
    else:
        audio = make_track(args.seed, duration_s=args.start + args.duration)
        source_name = f"synthetic-{args.seed}"

    original = crop(audio, args.start, args.duration)
    degraded = suite[effect_name](original)

    with tempfile.TemporaryDirectory(prefix="acrlab-audition-") as tmp:
        original_path = write_wav(Path(tmp) / "original.wav", original)
        degraded_path = write_wav(Path(tmp) / "degraded.wav", degraded)

        if args.save_dir:
            _save_pair(args.save_dir, source_name, effect_name, original_path, degraded_path)

        print(f"Playing original ({original.duration:.2f}s)...")
        play(original_path)
        print(f"Playing {effect_name} ({degraded.duration:.2f}s)...")
        play(degraded_path)

        if args.no_interactive or not sys.stdin.isatty():
            return
        while True:
            choice = input("[o] original  [d] degraded  [s] save  [q] quit\n> ").strip().lower()
            if choice in {"", "q"}:
                return
            if choice == "o":
                play(original_path)
            elif choice == "d":
                play(degraded_path)
            elif choice == "s":
                destination = args.save_dir or Path.cwd() / "acrlab-audition"
                _save_pair(destination, source_name, effect_name, original_path, degraded_path)
            else:
                print("Choose o, d, s, or q.")


VERSION_MATCHERS = {
    "chroma": VersionIndex,
    "landmark": FingerprintIndex,
    "spectral": lambda: EmbeddingIndex(spectral_embedder(), hop_s=0.125, query_stride=4),
}


def _versions(args) -> None:
    """Version-ID report: synthetic covers, or a folder with one sub-folder per work."""
    if args.folder:
        tracks, works, unreadable = load_work_folders(args.folder, args.works)
        for path, error in unreadable:
            print(f"Skipping unreadable audio {path}: {error}", file=sys.stderr)
        source = f"{args.folder}: {len(tracks)} tracks, {len(set(works))} works"
    else:
        tracks, works = [], []
        for work in range(args.works or 20):
            song = make_song(work)
            tracks.append(render(song))
            tracks.extend(make_cover(song, 100 * work + k) for k in range(args.versions - 1))
            works.extend([work] * args.versions)
        source = (f"synthetic: {len(tracks)} tracks, {len(set(works))} works "
                  "(covers change key, tempo and instrument)")
    names = sorted(VERSION_MATCHERS) if args.matcher == "all" else [args.matcher]
    print(source)
    for name in names:
        rows = evaluate_versions(VERSION_MATCHERS[name](), tracks, works, fpr=args.fpr)
        print(f"\n{name}\n{format_version_table(rows, args.fpr)}")


def _print_license_summary(dataset) -> None:
    """Every licence in the subset, kept or dropped, with track counts."""
    counts = dataset.license_counts
    kept = sum(n for (_, ok), n in counts.items() if ok)
    print(f"--permissive-only: kept {kept} of {sum(counts.values())} FMA-small tracks", file=sys.stderr)
    for (name, ok), n in sorted(counts.items(), key=lambda kv: (not kv[0][1], -kv[1])):
        print(f"  {'kept   ' if ok else 'dropped'} {n:5d}  {name or '(blank)'}", file=sys.stderr)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="acrlab")
    sub = parser.add_subparsers(dest="command", required=True)

    demo = sub.add_parser("demo", help="robustness report on synthetic audio")
    demo.add_argument("--tracks", type=int, default=20)
    demo.add_argument("--fpr", type=float, default=0.01)

    ev = sub.add_parser("eval-fp", help="robustness report on your own audio")
    ev.add_argument("references", help="directory of tracks to index")
    ev.add_argument("distractors", help="directory of tracks NOT in the index")
    ev.add_argument("--fpr", type=float, default=0.01)

    dataset = sub.add_parser(
        "eval-dataset", help="evaluate a deterministic split of an audio dataset"
    )
    dataset.add_argument(
        "--data-dir",
        default=os.environ.get("ACRLAB_DATA_DIR"),
        help="dataset root (default: ACRLAB_DATA_DIR)",
    )
    dataset.add_argument(
        "--tracks", type=int, default=20, help="references and distractors to load"
    )
    dataset.add_argument("--seed", type=int, default=0, help="deterministic split seed")
    dataset.add_argument("--fpr", type=float, default=0.01)

    fma = sub.add_parser("eval-fma", help="evaluate official FMA-small train/test splits")
    fma.add_argument(
        "--data-dir",
        default=os.environ.get("ACRLAB_FMA_DIR", "data/fma"),
        help="FMA root (default: ACRLAB_FMA_DIR or data/fma)",
    )
    fma.add_argument("--limit", type=int, default=20, help="indexed training tracks")
    fma.add_argument(
        "--distractors", type=int, help="unindexed distractor tracks (default: --limit)"
    )
    fma.add_argument(
        "--distractor-split", choices=("test", "heldout"), default="test",
        help="test split only, or test plus validation (both artist-disjoint from training)",
    )
    fma.add_argument(
        "--permissive-only", action="store_true",
        help="only tracks licensed CC BY, CC BY-SA, CC0 or public domain (no NC/ND)",
    )
    fma.add_argument(
        "--sample-rate", type=int, default=16000,
        help="decode rate for every matcher (default: 16000), so each degradation row is "
             "the same signal in every column",
    )
    fma.add_argument("--seed", type=int, default=0, help="deterministic split shuffle")
    fma.add_argument("--cache-dir", help="decoded-audio cache override")
    fma.add_argument("--fpr", type=float, default=0.01)

    for command in (demo, ev, dataset, fma):
        command.add_argument("--matcher", choices=sorted(MATCHERS), default="landmark")
        command.add_argument(
            "--format",
            dest="output_format",
            choices=("terminal", "markdown"),
            default="terminal",
            help="output style (default: terminal)",
        )

    versions = sub.add_parser(
        "eval-versions", help="cover / version identification report"
    )
    versions.add_argument(
        "folder", nargs="?",
        help="dataset with one sub-folder per work (e.g. Covers80 covers32k); "
             "omit for synthetic covers",
    )
    versions.add_argument("--works", type=int, help="limit the number of works (synthetic default: 20)")
    versions.add_argument("--versions", type=int, default=3, help="versions per synthetic work")
    versions.add_argument(
        "--matcher", choices=[*sorted(VERSION_MATCHERS), "all"], default="chroma",
        help="'all' runs the fingerprint matchers through the same test",
    )
    versions.add_argument("--fpr", type=float, default=0.01)

    effects = list(default_suite())
    audition = sub.add_parser("audition", help="listen to audio before and after a degradation")
    audition.add_argument("audio", nargs="?", help="audio file; omit for a synthetic track")
    audition.add_argument("--effect", choices=effects, help="degradation preset to audition")
    audition.add_argument("--start", type=float, default=0.0, help="clip start in seconds")
    audition.add_argument("--duration", type=float, default=8.0, help="clip length in seconds")
    audition.add_argument("--seed", type=int, default=0, help="synthetic track seed")
    audition.add_argument("--save-dir", help="also save the original and degraded WAV files")
    audition.add_argument("--list-effects", action="store_true", help="list available presets")
    audition.add_argument(
        "--no-interactive", action="store_true", help="play each clip once without replay prompts"
    )

    args = parser.parse_args(argv)
    try:
        if args.command == "eval-versions":
            if args.versions < 2:
                parser.error("--versions must be at least 2")
            try:
                _versions(args)
            except ValueError as exc:
                parser.error(str(exc))
        elif args.command == "demo":
            refs = {f"track{i:03d}": make_track(i) for i in range(args.tracks)}
            distractors = [make_track(10_000 + i) for i in range(args.tracks)]
            _report(refs, distractors, args.fpr, args.matcher, args.output_format)
        elif args.command == "eval-fp":
            _report(
                _load_dir(args.references),
                list(_load_dir(args.distractors).values()),
                args.fpr,
                args.matcher,
                args.output_format,
            )
        elif args.command == "eval-dataset":
            if not args.data_dir:
                parser.error("set ACRLAB_DATA_DIR or pass --data-dir")
            if args.tracks < 1:
                parser.error("--tracks must be greater than zero")
            try:
                references, distractors = _load_dataset(args.data_dir, args.tracks, args.seed)
            except ValueError as exc:
                parser.error(str(exc))
            _report(
                references,
                distractors,
                args.fpr,
                args.matcher,
                args.output_format,
            )
        elif args.command == "eval-fma":
            try:
                if args.limit < 1:
                    parser.error("--limit must be greater than zero")
                if args.distractors is not None and args.distractors < 1:
                    parser.error("--distractors must be greater than zero")
                sample_rate = args.sample_rate
                n_distractors = args.distractors if args.distractors is not None else args.limit
                options = {"sample_rate": sample_rate}
                if args.permissive_only:
                    options["permissive_only"] = True
                fma_dataset = FmaDataset(args.data_dir, cache_dir=args.cache_dir, **options)
                references = dict(
                    fma_dataset.iter_audio("training", args.limit, seed=args.seed)
                )
                distractor_splits = "test" if args.distractor_split == "test" else ("test", "validation")
                test_tracks = list(
                    fma_dataset.iter_audio(distractor_splits, n_distractors, seed=args.seed)
                )
                if args.permissive_only:
                    _print_license_summary(fma_dataset)
                if len(references) < args.limit or len(test_tracks) < n_distractors:
                    raise ValueError(
                        f"only loaded {len(references)} training and {len(test_tracks)} "
                        f"distractor tracks; requested {args.limit} and {n_distractors}"
                    )
            except (RuntimeError, ValueError) as exc:
                parser.error(str(exc))
            _report(
                references,
                [audio for _track_id, audio in test_tracks],
                args.fpr,
                args.matcher,
                args.output_format,
            )
        else:
            _audition(args, parser)
    except PlaybackUnavailable as exc:
        parser.exit(1, f"acrlab: error: {exc}\n")
    except MissingExtra as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
