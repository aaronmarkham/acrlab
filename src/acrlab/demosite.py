"""A local web page for sample attribution: one screen with a timeline,
audio, and controls for how loud the added samples are and how they were
edited.

Every setting is a finished run. `build_site` plants the same samples in
one recording at each level and edit, runs `SampleFinder` on each result,
and writes a static page with the audio and the reports. The page only
picks among them; it computes nothing.
"""
from __future__ import annotations

import json
import re
from importlib import metadata
import shutil
import subprocess
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable

import numpy as np
import soundfile as sf

from .audio import crop
from .attribute import ALLOCATION_RULES, SampleFinder, allocate
from .chain import parse_chain
from .fingerprint import FingerprintIndex
from .planted import Plant, plant, score_case
from .types import Audio

TEMPLATE = Path(__file__).parent / "web" / "attribution.html"

LEVELS: tuple[int, ...] = (-12, -9, -6, -3, 0)
EDITS: tuple[tuple[str, str, str | None], ...] = (
    ("clean", "Unedited", None),
    ("pitch", "Pitch +1 st", "pitch=1"),
    ("speed", "Speed +5%", "speed=1.05"),
    ("muffled", "Muffled", "lowpass=3000,reverb=0.3"),
    ("mp3", "MP3 64k", "mp3=64k"),
)

# The layout every case shares: a short hook used three times, then one
# longer passage. (source second, length, seconds into the host).
HOOK_USES = ((10.0, 2.0, 4.0), (10.0, 2.0, 11.0), (10.0, 2.0, 18.0))
PASSAGE_USES = ((3.0, 6.0, 23.0),)
MIN_HOST_S = 30.0


def _version() -> str:
    try:
        return metadata.version("acrlab")
    except metadata.PackageNotFoundError:
        return "dev"


def display_name(stem: str) -> str:
    """'01-anchors-aweigh' -> 'Anchors Aweigh'."""
    words = re.sub(r"^[\d\W_]+", "", Path(stem).stem).replace("_", "-").split("-")
    return " ".join(w.capitalize() for w in words if w) or stem


def usable_edits(edits=EDITS, sr: int = 16_000) -> list[tuple[str, str, str | None]]:
    """The edits this machine can apply. Codec edits need ffmpeg."""
    probe = Audio(np.zeros(sr, dtype=np.float32), sr)
    kept = []
    for edit in edits:
        if edit[2] is not None:
            try:
                parse_chain(edit[2])(probe)
            except Exception:  # noqa: BLE001 - a missing encoder is the expected case
                continue
        kept.append(edit)
    return kept


def _peaks(audio: Audio, n: int = 240) -> list[float]:
    x = np.abs(audio.samples)
    step = max(1, len(x) // n)
    p = x[: step * n].reshape(-1, step).max(axis=1)
    return [round(float(v), 2) for v in p / (p.max() + 1e-9)]


def _write_audio(audio: Audio, path: Path, mp3: bool) -> str:
    """Write `path` as MP3 when ffmpeg can, WAV otherwise. Returns the file name."""
    wav = path.with_suffix(".wav")
    sf.write(wav, audio.samples, audio.sr, subtype="PCM_16")
    if not mp3:
        return wav.name
    out = path.with_suffix(".mp3")
    done = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(wav),
         "-ac", "1", "-b:a", "40k", str(out)], capture_output=True)
    if done.returncode != 0 or not out.exists():
        return wav.name
    wav.unlink()
    return out.name


def _case(track: Audio, truth, report) -> dict:
    score = score_case(report.segments, truth, track.duration)

    def overlap(s, t):
        return min(s.track_end, t.track_end) - max(s.track_start, t.track_start)

    true_time: dict[str, float] = {}
    for t in truth:
        true_time[t.reference] = true_time.get(t.reference, 0.0) + (t.track_end - t.track_start) / track.duration
    return {
        "duration": round(track.duration, 3),
        "peaks": _peaks(track),
        "planted": [{
            "ref": t.reference, "start": round(t.track_start, 2), "end": round(t.track_end, 2),
            "refStart": round(t.ref_start, 2), "refEnd": round(t.ref_end, 2),
            # Same test as the benchmark: a segment of the right source covering half the sample.
            "found": any(s.reference == t.reference and overlap(s, t) >= 0.5 * (t.track_end - t.track_start)
                         for s in report.segments),
        } for t in truth],
        "found": [{
            "ref": s.reference, "start": round(s.track_start, 2), "end": round(s.track_end, 2),
            "refStart": round(max(s.ref_start, 0.0), 2), "refEnd": round(max(s.ref_end, 0.0), 2),
            "hashes": int(s.score),
            "correct": any(t.reference == s.reference and overlap(s, t) > 0 for t in truth),
        } for s in report.segments],
        "loops": [{"ref": loop.reference, "uses": loop.uses} for loop in report.loops],
        "allocation": {rule: {k: round(float(v), 4) for k, v in allocate(report, rule).items()}
                       for rule in ALLOCATION_RULES},
        "trueTime": {k: round(v, 4) for k, v in true_time.items()},
        "attributed": round(float(report.attributed_share), 4),
        "trueAttributed": round(float(score.true_share), 4),
        "nPlanted": score.n_truth, "nLocated": score.found, "nFalse": score.false_segments,
    }


def build_site(
    out: str | Path,
    recordings: dict[str, Audio],
    *,
    host: str | None = None,
    hook: str | None = None,
    passage: str | None = None,
    levels=LEVELS,
    edits=None,
    info: dict[str, dict] | None = None,
    make_finder: Callable[[dict[str, Audio]], SampleFinder] | None = None,
    progress: Callable[[str], None] | None = None,
) -> Path:
    """Build the page in `out` and return the path of its index.html.

    `host` is the song the samples go into; `hook` and `passage` are the two
    recordings sampled. They default to the first three names in order. Every
    recording except the host is the catalog. `info` may give a `title`,
    `license` and `page` per recording for the credits.
    """
    names = sorted(recordings)
    if len(names) < 3:
        raise ValueError("need at least three recordings: a song and two to sample from")
    host = host or names[0]
    rest = [n for n in names if n != host]
    hook = hook or next(n for n in rest if n != passage)
    passage = passage or next(n for n in rest if n != hook)
    for role, name in (("host", host), ("hook", hook), ("passage", passage)):
        if name not in recordings:
            raise ValueError(f"{role} {name!r} is not one of the recordings")
    if len({host, hook, passage}) < 3:
        raise ValueError("host, hook and passage must be three different recordings")
    need = {host: MIN_HOST_S,
            hook: max(a + n for a, n, _ in HOOK_USES),
            passage: max(a + n for a, n, _ in PASSAGE_USES)}
    for name, seconds in need.items():
        if recordings[name].duration < seconds - 1e-6:
            raise ValueError(f"{name} is {recordings[name].duration:.1f} s; this layout needs {seconds:g} s")

    edits = usable_edits(EDITS, recordings[host].sr) if edits is None else list(edits)
    levels = sorted(int(v) for v in levels)
    if not levels or not edits:
        raise ValueError("need at least one level and one edit")
    say = progress or (lambda _line: None)

    out = Path(out)
    audio_dir = out / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    mp3 = shutil.which("ffmpeg") is not None

    song = crop(recordings[host], 0.0, MIN_HOST_S)   # the layout is drawn for this length
    catalog = {n: a for n, a in recordings.items() if n != host}
    finder = (make_finder or (lambda c: SampleFinder(FingerprintIndex(), c)))(catalog)

    def plants(level: int, chain: str | None) -> list[Plant]:
        return ([Plant(hook, a, n, at, float(level), chain) for a, n, at in HOOK_USES]
                + [Plant(passage, a, n, at, float(level), chain) for a, n, at in PASSAGE_USES])

    todo = [("off", [])] + [(f"{eid}_{abs(level)}", plants(level, chain))
                             for eid, _label, chain in edits for level in levels]
    cases = {}
    for i, (cid, placed) in enumerate(todo, 1):
        track, truth = plant(song, catalog, placed)
        case = _case(track, truth, finder.report(track))
        case["audio"] = "audio/" + _write_audio(track, audio_dir / cid, mp3)
        cases[cid] = case
        say(f"[{i}/{len(todo)}] {cid}: located {case['nLocated']} of {case['nPlanted']}, "
            f"{case['nFalse']} false")

    info = info or {}
    sources = {}
    for name in (host, hook, passage):
        entry = {"name": display_name(name), **{k: v for k, v in info.get(name, {}).items() if v}}
        entry["audio"] = None if name == host else "audio/" + _write_audio(
            recordings[name], audio_dir / ("src-" + re.sub(r"[^\w.-]+", "_", name)), mp3)
        sources[name] = entry

    data = {
        "version": _version(), "host": host, "hook": hook, "passage": passage,
        "floor": float(finder.floor), "catalogSize": len(catalog), "levels": levels,
        "edits": [{"id": eid, "label": label, "chain": chain} for eid, label, chain in edits],
        "cases": cases, "sources": sources,
    }
    payload = json.dumps(data, separators=(",", ":"))
    (out / "data.json").write_text(payload)
    html = TEMPLATE.read_text(encoding="utf-8")
    index = out / "index.html"
    # "</" inside a script block would end it early.
    index.write_text(html.replace("/*DATA*/", payload.replace("</", "<\\/")), encoding="utf-8")
    return index


# --- serving -----------------------------------------------------------------

class RangeHandler(SimpleHTTPRequestHandler):
    """Static files with single byte-range support. Browsers need ranges to
    seek in audio, and the standard handler does not answer them."""

    def log_message(self, *args) -> None:  # quiet by default
        pass

    def send_head(self):
        header = self.headers.get("Range")
        path = Path(self.translate_path(self.path))
        match = re.fullmatch(r"bytes=(\d*)-(\d*)", header.strip()) if header else None
        if not match or not path.is_file() or not (match.group(1) or match.group(2)):
            return super().send_head()
        size = path.stat().st_size
        if match.group(1):
            start = int(match.group(1))
            end = min(int(match.group(2)), size - 1) if match.group(2) else size - 1
        else:  # "bytes=-N": the last N bytes
            start, end = max(0, size - int(match.group(2))), size - 1
        if start >= size or start > end:
            self.send_response(416)
            self.send_header("Content-Range", f"bytes */{size}")
            self.end_headers()
            return None
        handle = path.open("rb")
        handle.seek(start)
        self.send_response(206)
        self.send_header("Content-Type", self.guess_type(str(path)))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Content-Length", str(end - start + 1))
        self.end_headers()
        self._remaining = end - start + 1
        return handle

    def copyfile(self, source, outputfile) -> None:
        remaining = getattr(self, "_remaining", None)
        if remaining is None:
            return super().copyfile(source, outputfile)
        self._remaining = None
        while remaining > 0:
            chunk = source.read(min(65536, remaining))
            if not chunk:
                break
            outputfile.write(chunk)
            remaining -= len(chunk)

    def end_headers(self) -> None:
        if not any(b"Accept-Ranges" in line for line in getattr(self, "_headers_buffer", [])):
            self.send_header("Accept-Ranges", "bytes")
        super().end_headers()


def make_server(directory: str | Path, port: int = 8000) -> ThreadingHTTPServer:
    """A server for a built site, bound to this machine only."""
    return ThreadingHTTPServer(("127.0.0.1", port), partial(RangeHandler, directory=str(directory)))
