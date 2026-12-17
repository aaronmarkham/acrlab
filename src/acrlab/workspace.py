"""A local web workspace: browse a folder of audio, and run sample
attribution on any file in it or any file you open.

`Workspace` holds the state: the list of files, the catalog loaded into a
`SampleFinder`, and finished analyses. `make_workspace_server` puts a small
HTTP API and one page in front of it, on this machine only.

Everything the page shows comes from `SampleFinder.report` at the moment
it is asked for; nothing is precomputed.
"""
from __future__ import annotations

import csv
import json
import re
import tempfile
import threading
from collections import OrderedDict
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import soundfile as sf

from .attribute import ALLOCATION_RULES, SampleFinder, allocate
from .audio import load
from .demosite import RangeHandler, display_name
from .fingerprint import FingerprintIndex
from .types import Audio

PAGE = Path(__file__).parent / "web" / "workspace.html"
AUDIO_EXTS = {".wav", ".flac", ".ogg", ".mp3", ".opus", ".m4a", ".aac"}
ANALYSIS_SR = 16_000
MAX_UPLOAD_BYTES = 200 * 1024 * 1024
OPENED = "opened/"          # id prefix of files given on the command line or uploaded


def fma_labels(root: Path) -> dict[str, dict[str, str]]:
    """Artist, title and genre by file stem, from an FMA `tracks.csv` in
    `root`, beside it, or in a sibling `fma_metadata` folder. Empty when
    there is none or it is not in the original two-row-header layout."""
    for path in (root / "tracks.csv", root.parent / "tracks.csv",
                 root / "fma_metadata" / "tracks.csv", root.parent / "fma_metadata" / "tracks.csv"):
        if path.is_file():
            break
    else:
        return {}
    labels: dict[str, dict[str, str]] = {}
    try:
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.reader(handle)
            columns = list(zip(next(reader), next(reader)))
            next(reader)
            want = {"artist": ("artist", "name"), "title": ("track", "title"), "genre": ("track", "genre_top")}
            where = {key: columns.index(col) for key, col in want.items() if col in columns}
            if not where:
                return {}
            for row in reader:
                try:
                    stem = f"{int(row[0]):06d}"
                except (ValueError, IndexError):
                    continue
                labels[stem] = {key: row[i].strip() for key, i in where.items() if i < len(row) and row[i].strip()}
    except (OSError, StopIteration, csv.Error, UnicodeDecodeError):
        return {}
    return labels


def peaks(audio: Audio, n: int = 600) -> list[float]:
    x = np.abs(audio.samples)
    if not len(x):
        return []
    n = min(n, len(x))
    step = len(x) // n
    p = x[: step * n].reshape(n, step).max(axis=1)
    return [round(float(v), 2) for v in p / (p.max() + 1e-9)]


class Workspace:
    """Files under one folder, a catalog built from the first `limit` of
    them, and attribution on request.

    Loading the catalog takes a while, so `start()` does it on a thread and
    `status()` reports progress. Files past the limit can still be browsed,
    played and analyzed; they are just not something a track can be
    attributed to.
    """

    def __init__(self, data: str | Path, *, limit: int | None = 200,
                 opened: list[str | Path] = (), make_finder=None):
        self.root = Path(data).expanduser().resolve()
        if not self.root.is_dir():
            raise ValueError(f"not a directory: {self.root}")
        files = sorted(p for p in self.root.rglob("*") if p.suffix.lower() in AUDIO_EXTS and p.is_file())
        if not files:
            raise ValueError(f"no audio files under {self.root}")
        self._paths: dict[str, Path] = {p.relative_to(self.root).as_posix(): p for p in files}
        self._catalog_ids = list(self._paths)[: limit if limit else None]
        if len(self._catalog_ids) < 2:
            raise ValueError("the catalog needs at least two recordings")
        self._labels = fma_labels(self.root)
        self._make_finder = make_finder or (lambda catalog: SampleFinder(FingerprintIndex(), catalog))
        self._tmp = tempfile.TemporaryDirectory(prefix="acrlab-workspace-")
        self._lock = threading.Lock()              # the finder and the caches
        self._audio: OrderedDict[str, Audio] = OrderedDict()   # decoded files not in the catalog
        self._results: dict[str, dict] = {}
        self._info: dict[str, dict] = {}
        self.finder: SampleFinder | None = None
        self.skipped: list[tuple[str, str]] = []
        self._state = {"phase": "waiting", "loaded": 0, "error": None}
        self._thread: threading.Thread | None = None
        for path in opened:
            self.open_file(path)

    # --- files -----------------------------------------------------------

    def open_file(self, path: str | Path, name: str | None = None) -> str:
        """Add a file from outside the folder. Returns its id."""
        path = Path(path).expanduser().resolve()
        if not path.is_file():
            raise ValueError(f"no such file: {path}")
        base = re.sub(r"[^\w.\- ]+", "_", name or path.name) or "audio"
        file_id, n = OPENED + base, 1
        while file_id in self._paths:
            n += 1
            file_id = f"{OPENED}{n}-{base}"
        self._paths[file_id] = path
        return file_id

    def save_upload(self, name: str, body: bytes) -> str:
        """Keep uploaded bytes in a temporary folder and open them. The file
        must decode, or it is refused."""
        suffix = Path(name).suffix.lower()
        if suffix not in AUDIO_EXTS:
            raise ValueError(f"not an audio type this reads: {suffix or 'no extension'}")
        handle = tempfile.NamedTemporaryFile(dir=self._tmp.name, suffix=suffix, delete=False)
        with handle:
            handle.write(body)
        try:
            sf.info(handle.name)
        except Exception as exc:  # noqa: BLE001 - libsndfile raises several types
            Path(handle.name).unlink(missing_ok=True)
            raise ValueError(f"could not read {name} as audio") from exc
        return self.open_file(handle.name, Path(name).name)

    def path(self, file_id: str) -> Path:
        """The file behind an id. Ids are looked up, never joined to a path,
        so nothing outside the listed files can be reached."""
        try:
            return self._paths[file_id]
        except KeyError:
            raise KeyError(f"unknown file: {file_id}") from None

    def info(self, file_id: str) -> dict:
        if file_id not in self._info:
            path = self.path(file_id)
            stem = Path(file_id).stem
            label = self._labels.get(stem, {})
            try:
                duration = round(float(sf.info(str(path)).duration), 2)
            except Exception:  # noqa: BLE001
                duration = None
            self._info[file_id] = {
                "id": file_id,
                "name": label.get("title") or display_name(stem) or stem,
                "artist": label.get("artist"), "genre": label.get("genre"),
                "folder": Path(file_id).parent.as_posix() if "/" in file_id else "",
                "duration": duration,
                "inCatalog": file_id in self._catalog_ids,
            }
        return self._info[file_id]

    def library(self, query: str = "", offset: int = 0, limit: int = 100) -> dict:
        words = query.lower().split()
        ids = [i for i in self._paths if i.startswith(OPENED)] + [i for i in self._paths if not i.startswith(OPENED)]
        if words:
            def hit(file_id: str) -> bool:
                label = self._labels.get(Path(file_id).stem, {})
                text = " ".join([file_id, *label.values()]).lower()
                return all(w in text for w in words)
            ids = [i for i in ids if hit(i)]
        page = ids[offset: offset + limit]
        return {"total": len(ids), "offset": offset, "items": [self.info(i) for i in page]}

    def audio(self, file_id: str) -> Audio:
        if self.finder is not None and file_id in self.finder.catalog:
            return self.finder.catalog[file_id]
        with self._lock:
            if file_id in self._audio:
                self._audio.move_to_end(file_id)
                return self._audio[file_id]
        audio = load(self.path(file_id), sr=ANALYSIS_SR)
        with self._lock:
            self._audio[file_id] = audio
            while len(self._audio) > 8:
                self._audio.popitem(last=False)
        return audio

    # --- catalog ---------------------------------------------------------

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self.build, daemon=True)
            self._thread.start()

    def build(self) -> None:
        """Decode the catalog and calibrate the finder. Unreadable files are
        skipped and listed."""
        try:
            self._state["phase"] = "loading"
            catalog: dict[str, Audio] = {}
            for file_id in self._catalog_ids:
                try:
                    audio = load(self._paths[file_id], sr=ANALYSIS_SR)
                    if audio.duration < 1.0:
                        raise ValueError("shorter than one second")
                    catalog[file_id] = audio
                except (OSError, RuntimeError, ValueError) as exc:
                    self.skipped.append((file_id, f"{type(exc).__name__}: {exc}"))
                self._state["loaded"] = len(catalog) + len(self.skipped)
            if len(catalog) < 2:
                raise ValueError("fewer than two catalog recordings could be read")
            self._state["phase"] = "calibrating"
            finder = self._make_finder(catalog)
            with self._lock:
                self.finder = finder
                self._catalog_ids = list(catalog)
                self._info.clear()
            self._state["phase"] = "ready"
        except Exception as exc:  # noqa: BLE001 - reported to the page, not raised on a thread
            self._state.update(phase="failed", error=f"{type(exc).__name__}: {exc}")

    def status(self) -> dict:
        finder = self.finder
        return {
            **self._state,
            "ready": finder is not None,
            "total": len(self._catalog_ids) if finder is None else len(finder.catalog) + len(self.skipped),
            "files": len(self._paths),
            "catalogSize": len(finder.catalog) if finder else 0,
            "floor": finder.floor if finder else None,
            "related": [list(r) for r in finder.related] if finder else [],
            "skipped": [list(s) for s in self.skipped[:20]],
            "folder": str(self.root),
        }

    # --- analysis --------------------------------------------------------

    def analyze(self, file_id: str) -> dict:
        """Where catalog audio appears in this file. A file that is in the
        catalog is not matched against itself."""
        if file_id in self._results:
            return self._results[file_id]
        finder = self.finder
        if finder is None:
            raise RuntimeError("the catalog is still loading")
        track = self.audio(file_id)
        if track.duration < 1.0:
            raise ValueError("the file is shorter than one second")
        exclude = [file_id] if file_id in finder.catalog else []
        with self._lock:
            report = finder.report(track, exclude=exclude)
        result = {
            **self.info(file_id),
            "duration": round(track.duration, 3),
            "peaks": peaks(track),
            "segments": [{
                "ref": s.reference, "start": round(s.track_start, 2), "end": round(s.track_end, 2),
                "refStart": round(max(s.ref_start, 0.0), 2), "refEnd": round(max(s.ref_end, 0.0), 2),
                "hashes": int(s.score),
                "strength": None if s.strength is None else round(float(s.strength), 3),
            } for s in report.segments],
            "loops": [{"ref": loop.reference, "uses": loop.uses,
                       "seconds": round(loop.ref_end - loop.ref_start, 2)} for loop in report.loops],
            "allocation": {rule: {k: round(float(v), 4) for k, v in allocate(report, rule).items()}
                           for rule in ALLOCATION_RULES},
            "attributed": round(float(report.attributed_share), 4),
            "floor": float(report.floor),
            "raisedFloors": {k: float(v) for k, v in report.raised_floors.items()},
            "excludedSelf": bool(exclude),
            "refs": {s.reference: self.info(s.reference) for s in report.segments},
        }
        self._results[file_id] = result
        return result

    def close(self) -> None:
        self._tmp.cleanup()


# --- HTTP ----------------------------------------------------------------

class WorkspaceHandler(RangeHandler):
    """The page, a JSON API under /api/, and the audio files under /audio.

    Requests are answered only when their Host header names this machine,
    which stops another site from reaching the server through a DNS name it
    controls. POST requests must also carry an X-Acrlab header, which a
    page on another origin cannot send without permission this server
    never gives. The API and the audio are refused to requests a browser
    marks as coming from another site, so a page elsewhere cannot start an
    analysis or play a file by guessing its id. The page itself may still
    be reached by a link from anywhere."""

    workspace: Workspace

    def _json(self, payload, status: int = 200) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _local(self) -> bool:
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0].strip("[]").lower()
        if host in {"127.0.0.1", "localhost", "::1"}:
            return True
        self._json({"error": "this server answers only on localhost"}, 403)
        return False

    def _same_site(self) -> bool:
        """False, with a 403 sent, for a request a browser says another site
        made. Browsers that do not send Sec-Fetch-Site, and tools like curl,
        pass; the Host and X-Acrlab checks still apply to them."""
        if self.headers.get("Sec-Fetch-Site", "same-origin").lower() in {"same-origin", "none"}:
            return True
        self._json({"error": "cross-site requests are refused"}, 403)
        return False

    def translate_path(self, path: str) -> str:
        url = urlparse(path)
        if url.path == "/audio":
            try:
                return str(self.workspace.path(parse_qs(url.query).get("id", [""])[0]))
            except KeyError:
                return str(PAGE.parent / "no-such-file")
        return str(PAGE) if url.path in {"/", "/index.html"} else str(PAGE.parent / "no-such-file")

    def do_GET(self) -> None:  # noqa: N802
        if not self._local():
            return
        url = urlparse(self.path)
        query = parse_qs(url.query)
        first = lambda key, default="": query.get(key, [default])[0]   # noqa: E731
        if (url.path.startswith("/api/") or url.path == "/audio") and not self._same_site():
            return
        try:
            if url.path == "/api/status":
                self._json(self.workspace.status())
            elif url.path == "/api/library":
                self._json(self.workspace.library(first("q"), max(0, int(first("offset", "0"))),
                                                  min(500, max(1, int(first("limit", "100"))))))
            elif url.path == "/api/analyze":
                self._json(self.workspace.analyze(first("id")))
            elif url.path == "/api/peaks":
                audio = self.workspace.audio(first("id"))
                self._json({**self.workspace.info(first("id")), "duration": round(audio.duration, 3),
                            "peaks": peaks(audio)})
            elif url.path.startswith("/api/"):
                self._json({"error": "no such endpoint"}, 404)
            else:
                super().do_GET()
        except KeyError as exc:
            self._json({"error": str(exc.args[0])}, 404)
        except RuntimeError as exc:
            self._json({"error": str(exc)}, 503)
        except (ValueError, OSError) as exc:
            self._json({"error": str(exc)}, 400)

    do_HEAD = do_GET  # noqa: N815

    def do_POST(self) -> None:  # noqa: N802
        if not self._local():
            return
        if not self._same_site():
            return
        if self.headers.get("X-Acrlab") != "1":
            self._json({"error": "missing X-Acrlab header"}, 403)
            return
        url = urlparse(self.path)
        if url.path != "/api/open":
            self._json({"error": "no such endpoint"}, 404)
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = 0
        if not 0 < length <= MAX_UPLOAD_BYTES:
            self._json({"error": f"send between 1 byte and {MAX_UPLOAD_BYTES // 2**20} MB"}, 413)
            return
        name = parse_qs(url.query).get("name", ["audio.wav"])[0]
        try:
            file_id = self.workspace.save_upload(name, self.rfile.read(length))
        except ValueError as exc:
            self._json({"error": str(exc)}, 400)
            return
        self._json(self.workspace.info(file_id))


def make_workspace_server(workspace: Workspace, port: int = 8000) -> ThreadingHTTPServer:
    """A server for one workspace, bound to this machine only."""
    handler = type("Handler", (WorkspaceHandler,), {"workspace": workspace})
    return ThreadingHTTPServer(("127.0.0.1", port), handler)
