from __future__ import annotations

import argparse
from pathlib import Path

from .audio import load
from .evaluate import evaluate_fingerprinter, format_table
from .embedding import EmbeddingIndex, spectral_embedder
from .fingerprint import FingerprintIndex
from .synth import make_track

AUDIO_EXTS = {".wav", ".flac", ".ogg", ".mp3"}


def _load_dir(path: str) -> dict[str, object]:
    files = sorted(p for p in Path(path).rglob("*") if p.suffix.lower() in AUDIO_EXTS)
    return {p.stem: load(p) for p in files}


MATCHERS = {
    "landmark": FingerprintIndex,
    "spectral": lambda: EmbeddingIndex(spectral_embedder(), hop_s=0.125, query_stride=4),
}


def _report(references, distractors, fpr: float, matcher: str = "landmark") -> None:
    index = MATCHERS[matcher]()
    for track_id, audio in references.items():
        index.add(track_id, audio)
    rows = evaluate_fingerprinter(index, references, distractors, fpr=fpr)
    print(f"{matcher}: {len(references)} reference tracks, {len(distractors)} distractors\n")
    print(format_table(rows, fpr))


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

    for p in (demo, ev):
        p.add_argument("--matcher", choices=sorted(MATCHERS), default="landmark")

    args = parser.parse_args(argv)
    if args.command == "demo":
        refs = {f"track{i:03d}": make_track(i) for i in range(args.tracks)}
        distractors = [make_track(10_000 + i) for i in range(args.tracks)]
        _report(refs, distractors, args.fpr, args.matcher)
    else:
        _report(_load_dir(args.references), list(_load_dir(args.distractors).values()),
                args.fpr, args.matcher)


if __name__ == "__main__":
    main()
