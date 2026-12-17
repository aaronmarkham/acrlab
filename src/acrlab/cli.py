from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
import sys
import tempfile
import warnings
from pathlib import Path

from .attribute import ALLOCATION_RULES, SampleFinder, allocate, format_report
from .audio import crop, load
from .bench import (
    BENCH_SR,
    DETECTORS,
    bench_set,
    bench_track,
    default_background,
    format_bench,
    format_set,
    load_folder,
    select_detectors,
)
from .chain import (
    Chain,
    ChainError,
    ChainWarning,
    Recipe,
    describe_steps,
    list_recipes,
    load_recipe,
    parse_chain,
    recipe_dir,
    save_recipe,
)
from .degrade import default_suite, identity
from .demosite import build_site, make_server
from .evaluate import evaluate_fingerprinter, format_table, format_terminal_table
from .fma import FmaDataset
from .embedding import EmbeddingIndex, spectral_embedder
from .fingerprint import FingerprintIndex
from .planted import format_benchmark, related_recordings, run_benchmark
from .playback import PlaybackUnavailable, play, write_wav
from .synth import make_cover, make_song, make_track, render
from .types import Audio
from .workspace import Workspace, make_workspace_server
from .versionid import (
    VersionIndex,
    evaluate_versions,
    format_version_table,
    load_work_folders,
)

AUDIO_EXTS = {".wav", ".flac", ".ogg", ".mp3", ".opus", ".m4a", ".aac"}


def _load_dir(path: str) -> dict[str, Audio]:
    root = Path(path).expanduser()
    if not root.is_dir():
        raise ValueError(f"audio directory does not exist: {root}")
    files = sorted(
        item for item in root.rglob("*")
        if item.is_file() and item.suffix.lower() in AUDIO_EXTS
    )
    if not files:
        supported = ", ".join(sorted(AUDIO_EXTS))
        raise ValueError(f"no supported audio files in {root} ({supported})")
    return {audio_path.stem: load(audio_path) for audio_path in files}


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
    candidate: tuple[str, Chain] | None = None,
) -> None:
    index = MATCHERS[matcher]()
    for track_id, audio in references.items():
        index.add(track_id, audio)
    suite = None
    if candidate is not None:
        name, chain = candidate
        sample_rate = next(iter(references.values())).sr
        suite = {"clean": identity, _candidate_label(name, chain, sample_rate): chain}
    rows = evaluate_fingerprinter(index, references, distractors, suite=suite, fpr=fpr)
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


def _candidate(args: argparse.Namespace) -> tuple[str, Chain] | None:
    """The transformation named by --chain or --recipe, as (row name, chain)."""
    if getattr(args, "chain", None) and getattr(args, "recipe", None):
        raise ChainError("use --chain or --recipe, not both")
    if getattr(args, "recipe", None):
        recipe = load_recipe(args.recipe, getattr(args, "recipe_dir", None))
        return recipe.name, recipe.chain
    if getattr(args, "chain", None):
        chain = parse_chain(args.chain)
        return str(chain), chain
    return None


def _warn_limits(chain: Chain, sample_rate: int) -> list[str]:
    """Say on stderr which steps do less than they claim at this rate."""
    messages = chain.limits(sample_rate)
    for message in messages:
        print(f"acrlab: warning: {message}", file=sys.stderr)
    return messages


def _candidate_label(name: str, chain: Chain, sample_rate: int) -> str:
    """Row label for a candidate. A step that does nothing at this rate is
    named in the label, so a row equal to `clean` cannot pass for a result."""
    messages = _warn_limits(chain, sample_rate)
    if not messages:
        return name
    rate = f"{sample_rate / 1000:g} kHz"
    if chain.is_noop(sample_rate):
        return f"{name} (no-op at {rate})"
    affected = ", ".join(message.split(" ")[0] for message in messages)
    return f"{name} ({affected} limited at {rate})"


def _save_recipe_interactive(chain: Chain, directory, name: str | None = None) -> None:
    name = name or input("recipe name> ").strip()
    if not name:
        return
    try:
        path = save_recipe(Recipe(name, chain), directory)
    except ChainError as exc:
        if "already exists" not in str(exc) or input("overwrite? [y/N] ").strip().lower() != "y":
            print(exc)
            return
        path = save_recipe(Recipe(name, chain), directory, overwrite=True)
    print(f"Saved recipe {name}: {chain}  ({path})")


def _audition(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    suite = default_suite()
    if args.list_effects:
        print("\n".join(suite))
        print("\nChain steps (--chain name=value,name=value):\n" + describe_steps())
        return

    candidate = _candidate(args)
    if candidate is not None and args.effect:
        parser.error("use --effect or a chain/recipe, not both")
    chain: Chain | None = None
    if candidate is not None:
        effect_name, chain = candidate
        effect = chain
    else:
        effect_name = args.effect
        if effect_name is None:
            if sys.stdin.isatty() and not args.no_interactive:
                effect_name = _choose_effect(list(suite))
            else:
                effect_name = "speed +5%"
        effect = suite[effect_name]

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
    if chain is not None:
        _warn_limits(chain, original.sr)
    degraded = effect(original)
    if args.save_recipe:
        if chain is None:
            parser.error("--save-recipe needs --chain or --recipe")
        save_recipe(Recipe(args.save_recipe, chain), args.recipe_dir, overwrite=args.force)
        print(f"Saved recipe {args.save_recipe}: {chain}")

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
        menu = (
            "[o] original  [d] degraded  [s] save audio  "
            "[c] set chain  [+] add steps  [-] drop last step  [w] save recipe  [q] quit"
        )
        while True:
            if chain is not None:
                print(f"chain: {chain}")
            choice = input(f"{menu}\n> ").strip()
            key = choice[:1].lower()
            if key in {"", "q"}:
                return
            if key == "o":
                play(original_path)
            elif key == "d":
                play(degraded_path)
            elif key == "s":
                destination = args.save_dir or Path.cwd() / "acrlab-audition"
                _save_pair(destination, source_name, effect_name, original_path, degraded_path)
            elif key in {"c", "+", "-"}:
                # The text may follow the key ("c pitch=1,tempo=1.05") or be prompted for.
                try:
                    if key == "-":
                        if chain is None or len(chain) < 2:
                            print("Nothing to drop: the chain needs at least one step.")
                            continue
                        new_chain = chain.without_last()
                    else:
                        text = choice[1:].strip() or input("steps> ").strip()
                        if not text:
                            continue
                        new_chain = (
                            chain.then(text) if key == "+" and chain is not None
                            else parse_chain(text)
                        )
                    new_audio = new_chain(original)
                except (ChainError, RuntimeError) as exc:
                    print(exc)
                    continue
                _warn_limits(new_chain, original.sr)
                chain, degraded, effect_name = new_chain, new_audio, str(new_chain)
                write_wav(degraded_path, degraded)
                print(f"Playing {effect_name} ({degraded.duration:.2f}s)...")
                play(degraded_path)
            elif key == "w":
                if chain is None:
                    print("Presets are not chains; press [c] to build one first.")
                else:
                    _save_recipe_interactive(chain, args.recipe_dir, choice[1:].strip() or None)
            else:
                print("Choose o, d, s, c, +, -, w, or q.")


def _bench(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    """Scoreboard for one candidate transformation, on a track or on a set."""
    if args.list_detectors:
        for detector in DETECTORS.values():
            extra = "" if detector.default else "   (opt-in: needs weights or extras)"
            print(f"{detector.name:<16}{detector.kind:<10}{detector.summary}{extra}")
        return
    candidate = _candidate(args)
    if candidate is None:
        parser.error("bench needs --chain or --recipe")
    name, chain = candidate
    _warn_limits(chain, BENCH_SR)
    detectors = select_detectors(args.detectors)

    if args.set:
        if args.audio:
            parser.error("give a track or --set, not both")
        tracks, unreadable = load_folder(args.set, args.limit)
        for path, error in unreadable:
            print(f"Skipping unreadable audio {path}: {error}", file=sys.stderr)
        result = bench_set(tracks, chain, detectors=detectors, duration_s=args.duration,
                           seed=args.seed, transformation=name)
        print(json.dumps(result.to_dict(), indent=2) if args.json else format_set(result))
        return

    if args.audio:
        source = Path(args.audio)
        track, track_name = load(source, sr=BENCH_SR), source.name
    else:
        source = None
        track, track_name = make_track(args.seed, duration_s=30.0), f"synthetic-{args.seed}"
    if args.background:
        background, unreadable = load_folder(args.background, args.limit, exclude=source)
        for path, error in unreadable:
            print(f"Skipping unreadable audio {path}: {error}", file=sys.stderr)
        if not background:
            parser.error(f"no readable audio in {args.background}")
    else:
        background = default_background(exclude=source)
    result = bench_track(track, chain, detectors=detectors, background=background,
                         start_s=args.start, duration_s=args.duration,
                         track_name=track_name, transformation=name)
    print(json.dumps(result.to_dict(), indent=2) if args.json else format_bench(result))


def _attribute(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    """Where catalog audio appears inside a track, or the planted-sample benchmark."""
    def make_finder(catalog):
        return SampleFinder(FingerprintIndex(), catalog, quantile=args.floor_quantile)

    if args.catalog:
        catalog, unreadable = load_folder(args.catalog, args.limit,
                                          exclude=args.audio if args.audio else None)
        for path, error in unreadable:
            print(f"Skipping unreadable audio {path}: {error}", file=sys.stderr)
    else:
        catalog = default_background(exclude=Path(args.audio) if args.audio else None)

    if args.benchmark:
        if args.audio:
            parser.error("--benchmark takes no track; it plants samples in the catalog's own recordings")
        dropped = related_recordings(catalog, make_finder)
        rows = run_benchmark(catalog, make_finder, seed=args.seed, repeats=args.repeats)
        print(f"{len(catalog) - len(dropped)} recordings, each in turn the host with the rest as catalog; "
              f"3 samples planted per case, {args.repeats} placement(s)")
        if dropped:
            pairs = "; ".join(f"{a} and {b} ({score:g} hashes)"
                              for a, b, score in make_finder(catalog).related if a < b)
            print(f"left out as sharing audio with another recording: {', '.join(dropped)} [{pairs}]")
        print("\n" + format_benchmark(rows))
        return

    if not args.audio:
        parser.error("give a track, or --benchmark")
    track = load(Path(args.audio), sr=BENCH_SR)
    finder = make_finder(catalog)
    report = finder.report(track)
    if args.json:
        payload = report.to_dict()
        payload["allocation"] = {rule: allocate(report, rule) for rule in ALLOCATION_RULES}
        payload["related_catalog_recordings"] = finder.related
        print(json.dumps(payload, indent=2))
        return
    print(format_report(report, Path(args.audio).name))
    if report.segments:
        shares = allocate(report, args.rule)
        print(f"\nallocation by {args.rule}: "
              + ", ".join(f"{name} {share:.1%}" for name, share in shares.items()))
    for name, other, score in finder.related:
        if name < other:
            print(f"note: catalog recordings {name} and {other} match each other "
                  f"({score:g} hashes; unrelated recordings stay under {finder.related_bar:g}); "
                  "they probably share audio", file=sys.stderr)


def _bundled_info() -> dict[str, dict]:
    """Titles, licences and source pages of the bundled clips, for the credits."""
    path = Path(__file__).resolve().parents[2] / "data" / "quick_samples" / "SOURCES.json"
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {Path(row["file"]).stem: {
        "title": str(row.get("title", "")).rsplit(".", 1)[0],
        "license": row.get("license"), "page": row.get("source_page"),
    } for row in rows if isinstance(row, dict) and row.get("file")}


def _demo_site(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    """Build the one-screen attribution page, and serve it on request."""
    out = Path(args.out)
    if args.catalog:
        recordings, unreadable = load_folder(args.catalog, args.limit)
        for path, error in unreadable:
            print(f"Skipping unreadable audio {path}: {error}", file=sys.stderr)
        info = {}
    else:
        recordings, info = default_background(), _bundled_info()
    bundled = ("02-blow-the-man-down", "01-anchors-aweigh", "05-drunken-sailor")
    picks = dict(zip(("host", "hook", "passage"), bundled)) if all(n in recordings for n in bundled) else {}
    picks.update({k: v for k in ("host", "hook", "passage") if (v := getattr(args, k))})
    if not args.no_build:
        try:
            index = build_site(out, recordings, info=info, progress=print,
                               levels=(-6, 0) if args.quick else (-12, -9, -6, -3, 0), **picks)
        except ValueError as exc:
            parser.error(str(exc))
        print(f"\nwrote {index}")
    elif not (out / "index.html").is_file():
        parser.error(f"nothing built in {out}; run without --no-build first")
    if not args.serve:
        print(f"open it with: acrlab demo-site --out {out} --no-build --serve")
        return
    try:
        server = make_server(out, args.port)
    except OSError as exc:
        parser.error(f"cannot listen on port {args.port}: {exc}")
    print(f"serving http://127.0.0.1:{server.server_address[1]}/  (Ctrl-C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def _workspace(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    """Serve the browse-and-analyze page for a folder of audio."""
    data = Path(args.data) if args.data else Path(__file__).resolve().parents[2] / "data" / "quick_samples"
    if not data.is_dir():
        parser.error("give --data DIR, a folder of audio (the bundled clips are only in a repository checkout)")
    try:
        workspace = Workspace(data, limit=args.limit, opened=args.audio, layouts=args.layouts)
        server = make_workspace_server(workspace, args.port)
    except ValueError as exc:
        parser.error(str(exc))
    except OSError as exc:
        parser.error(f"cannot listen on port {args.port}: {exc}")
    state = workspace.status()
    print(f"{state['files'] - len(args.audio)} audio files under {workspace.root}; "
          f"the first {state['total']} form the catalog")
    print(f"serving http://127.0.0.1:{server.server_address[1]}/  (Ctrl-C to stop)")
    workspace.start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        workspace.close()


def _recipe(args: argparse.Namespace) -> None:
    if args.action == "steps":
        print(describe_steps())
    elif args.action == "list":
        recipes = list_recipes(args.recipe_dir)
        if not recipes:
            print(f"No recipes in {recipe_dir(args.recipe_dir)}.")
        for recipe in recipes:
            note = f"   # {recipe.notes}" if recipe.notes else ""
            print(f"{recipe.name:<20}{recipe.chain}{note}")
    elif args.action == "show":
        recipe = load_recipe(args.name, args.recipe_dir)
        print(f"name:  {recipe.name}\nchain: {recipe.chain}\nnotes: {recipe.notes}")
    elif args.action == "save":
        recipe = Recipe(args.name, parse_chain(args.steps), args.notes or "")
        path = save_recipe(recipe, args.recipe_dir, overwrite=args.force)
        print(f"Saved recipe {recipe.name}: {recipe.chain}  ({path})")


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
            "--chain", help="evaluate one stacked transformation, e.g. pitch=0.7,tempo=1.04"
        )
        command.add_argument("--recipe", help="evaluate a saved recipe (name or .json path)")
        command.add_argument("--recipe-dir", help="recipe folder (default: ACRLAB_RECIPE_DIR or ./recipes)")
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
    audition.add_argument(
        "--list-effects", action="store_true", help="list presets and chain steps"
    )
    audition.add_argument(
        "--chain", help="stacked transformation, e.g. pitch=0.7,tempo=1.04,mp3=64k"
    )
    audition.add_argument("--recipe", help="saved recipe to audition (name or .json path)")
    audition.add_argument("--save-recipe", metavar="NAME", help="save the chain under this name")
    audition.add_argument("--force", action="store_true", help="overwrite an existing recipe")
    audition.add_argument("--recipe-dir", help="recipe folder (default: ACRLAB_RECIPE_DIR or ./recipes)")
    audition.add_argument(
        "--no-interactive", action="store_true", help="play each clip once without replay prompts"
    )

    bench = sub.add_parser(
        "bench", help="score one transformation against every detector"
    )
    bench.add_argument("audio", nargs="?", help="track to transform; omit for a synthetic one")
    bench.add_argument("--chain", help="stacked transformation, e.g. pitch=0.5,tempo=1.03")
    bench.add_argument("--recipe", help="saved recipe (name or .json path)")
    bench.add_argument("--recipe-dir", help="recipe folder (default: ACRLAB_RECIPE_DIR or ./recipes)")
    bench.add_argument("--set", help="folder of tracks: report detection rates instead of one track")
    bench.add_argument("--limit", type=int, help="most tracks to load from --set or --background")
    bench.add_argument(
        "--detectors", default="default",
        help="comma-separated names, 'default' (no weights needed) or 'all'",
    )
    bench.add_argument("--list-detectors", action="store_true", help="list detectors and exit")
    bench.add_argument("--background", help="folder of other recordings to rank the track against")
    bench.add_argument("--start", type=float, default=0.0, help="clip start in seconds")
    bench.add_argument("--duration", type=float, default=10.0, help="clip length in seconds")
    bench.add_argument("--seed", type=int, default=0, help="clip positions for --set; synthetic track")
    bench.add_argument("--json", action="store_true", help="machine-readable output")

    attribute = sub.add_parser(
        "attribute", help="find where catalog audio appears inside a track, and what share"
    )
    attribute.add_argument("audio", nargs="?", help="track to examine")
    attribute.add_argument("--catalog", help="folder of recordings to look for (default: bundled clips)")
    attribute.add_argument("--limit", type=int, help="most recordings to load from --catalog")
    attribute.add_argument("--rule", choices=sorted(ALLOCATION_RULES), default="time",
                           help="allocation rule to print (default: time)")
    attribute.add_argument("--json", action="store_true", help="machine-readable output, every rule")
    attribute.add_argument("--benchmark", action="store_true",
                           help="plant samples at known places and score what is found")
    attribute.add_argument(
        "--floor-quantile", type=float, default=0.95,
        help="how strict the floor is: quantile of stray matches between catalog recordings "
             "(default 0.95; lower finds more and reports more that is false)",
    )
    attribute.add_argument("--repeats", type=int, default=3, help="placements per benchmark case")
    attribute.add_argument("--seed", type=int, default=1, help="benchmark placements")

    site = sub.add_parser(
        "demo-site", help="build a local web page that demos sample attribution"
    )
    site.add_argument("--out", default="acrlab-demo-site", help="folder to write (default: acrlab-demo-site)")
    site.add_argument("--catalog", help="folder of recordings to use (default: bundled clips)")
    site.add_argument("--limit", type=int, help="most recordings to load from --catalog")
    site.add_argument("--song", dest="host", help="recording the samples go into (default: first by name)")
    site.add_argument("--hook", help="recording the short repeated sample comes from")
    site.add_argument("--passage", help="recording the long sample comes from")
    site.add_argument("--quick", action="store_true", help="two levels only; a faster build")
    site.add_argument("--serve", action="store_true", help="serve the page on this machine after building")
    site.add_argument("--no-build", action="store_true", help="with --serve: reuse what is already in --out")
    site.add_argument("--port", type=int, default=8000, help="port for --serve (default: 8000)")

    work = sub.add_parser(
        "workspace", help="browse a folder of audio in a local web page and run attribution on any file"
    )
    work.add_argument("audio", nargs="*", help="files to open as well, from anywhere")
    work.add_argument("--data", help="folder of audio to browse (default: bundled clips)")
    work.add_argument("--limit", type=int, default=200,
                      help="most recordings to load as the catalog (default 200; 0 for all)")
    work.add_argument("--port", type=int, default=8000, help="port to listen on (default: 8000)")
    work.add_argument("--layouts", help="folder for saved test layouts (default: ACRLAB_LAYOUT_DIR, else ./layouts)")

    recipe = sub.add_parser("recipe", help="list, show and save transformation recipes")
    recipe.add_argument("action", choices=("list", "show", "save", "steps"))
    recipe.add_argument("name", nargs="?", help="recipe name (show, save)")
    recipe.add_argument("steps", nargs="?", help="chain to save, e.g. pitch=0.7,tempo=1.04")
    recipe.add_argument("--notes", help="what this recipe is for")
    recipe.add_argument("--force", action="store_true", help="overwrite an existing recipe")
    recipe.add_argument("--recipe-dir", help="recipe folder (default: ACRLAB_RECIPE_DIR or ./recipes)")

    args = parser.parse_args(argv)
    # The CLI reports limited steps itself, in its own format.
    warnings.simplefilter("ignore", ChainWarning)
    try:
        chosen = _candidate(args) if args.command in {
            "demo", "eval-fp", "eval-dataset", "eval-fma"
        } else None
    except ChainError as exc:
        parser.error(str(exc))
    # Passed only when a chain or recipe was asked for, so a run without one
    # calls _report exactly as before. With one, the report evaluates two
    # rows, clean and the candidate, which keeps a catalog-scale run short
    # enough to repeat while tinkering.
    candidate = {"candidate": chosen} if chosen is not None else {}
    try:
        if args.command == "attribute":
            try:
                _attribute(args, parser)
            except (ValueError, OSError, RuntimeError) as exc:
                parser.error(str(exc))
        elif args.command == "workspace":
            try:
                _workspace(args, parser)
            except (OSError, RuntimeError) as exc:
                parser.error(str(exc))
        elif args.command == "demo-site":
            try:
                _demo_site(args, parser)
            except (OSError, RuntimeError) as exc:
                parser.error(str(exc))
        elif args.command == "bench":
            try:
                _bench(args, parser)
            except (ChainError, ValueError, OSError, RuntimeError) as exc:
                parser.error(str(exc))
        elif args.command == "recipe":
            if args.action in {"show", "save"} and not args.name:
                parser.error(f"recipe {args.action} needs a name")
            if args.action == "save" and not args.steps:
                parser.error("recipe save needs a chain, e.g. pitch=0.7,tempo=1.04")
            try:
                _recipe(args)
            except ChainError as exc:
                parser.error(str(exc))
        elif args.command == "eval-versions":
            if args.versions < 2:
                parser.error("--versions must be at least 2")
            try:
                _versions(args)
            except ValueError as exc:
                parser.error(str(exc))
        elif args.command == "demo":
            refs = {f"track{i:03d}": make_track(i) for i in range(args.tracks)}
            distractors = [make_track(10_000 + i) for i in range(args.tracks)]
            _report(refs, distractors, args.fpr, args.matcher, args.output_format, **candidate)
        elif args.command == "eval-fp":
            try:
                references = _load_dir(args.references)
                distractors = list(_load_dir(args.distractors).values())
            except (ValueError, OSError, RuntimeError) as exc:
                parser.error(str(exc))
            _report(
                references,
                distractors,
                args.fpr,
                args.matcher,
                args.output_format,
                **candidate,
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
                **candidate,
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
                **candidate,
            )
        else:
            try:
                _audition(args, parser)
            except ChainError as exc:
                parser.error(str(exc))
    except PlaybackUnavailable as exc:
        parser.exit(1, f"acrlab: error: {exc}\n")
    except MissingExtra as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
