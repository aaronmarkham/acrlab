#!/usr/bin/env python3
"""Download, verify, and extract FMA-small plus its metadata."""
from __future__ import annotations

import argparse
import hashlib
import http.client
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Archive:
    name: str
    url: str
    sha1: str
    extracted_marker: str


ARCHIVES = (
    Archive(
        "fma_metadata.zip",
        "https://os.unil.cloud.switch.ch/fma/fma_metadata.zip",
        "f0df49ffe5f2a6008d7dc83c6915b31835dfe733",
        "fma_metadata/tracks.csv",
    ),
    Archive(
        "fma_small.zip",
        "https://os.unil.cloud.switch.ch/fma/fma_small.zip",
        "ade154f733639d52e35e32f5593efe5be76c6d70",
        "fma_small/155/155066.mp3",
    ),
)


def sha1(path: Path) -> str:
    digest = hashlib.sha1()
    with path.open("rb") as source:
        while chunk := source.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def download(archive: Archive, destination: Path, retries: int = 10) -> None:
    if destination.is_file() and sha1(destination) == archive.sha1:
        print(f"Verified existing {destination}")
        return

    retryable = (TimeoutError, ConnectionError, urllib.error.URLError, http.client.IncompleteRead)
    for attempt in range(1, retries + 1):
        existing = destination.stat().st_size if destination.exists() else 0
        headers = {"User-Agent": "acrlab/0.1 FMA dataset downloader"}
        if existing:
            headers["Range"] = f"bytes={existing}-"
            print(f"Resuming {archive.name} at {existing / 1024**3:.2f} GiB")
        else:
            print(f"Downloading {archive.name}")

        request = urllib.request.Request(archive.url, headers=headers)
        try:
            response = urllib.request.urlopen(request, timeout=120)
            content_range = response.headers.get("Content-Range", "")
            append = (
                existing > 0
                and response.status == 206
                and content_range.startswith(f"bytes {existing}-")
            )
            if existing and not append:
                print("Server did not honor the range request; restarting the archive")
            mode = "ab" if append else "wb"
            downloaded = existing if append else 0
            next_report = downloaded + 256 * 1024 * 1024
            with response, destination.open(mode) as output:
                while chunk := response.read(1024 * 1024):
                    output.write(chunk)
                    downloaded += len(chunk)
                    if downloaded >= next_report:
                        print(f"  {downloaded / 1024**3:.2f} GiB", flush=True)
                        next_report += 256 * 1024 * 1024
        except urllib.error.HTTPError as exc:
            if exc.code == 416 and destination.is_file():
                if sha1(destination) == archive.sha1:
                    print(f"Verified existing {destination}")
                    return
                raise RuntimeError(
                    f"server rejected resume for complete but corrupt {destination}; "
                    "remove the file to restart from zero"
                ) from exc
            error: Exception = exc
        except retryable as exc:
            error = exc
        else:
            actual = sha1(destination)
            if actual == archive.sha1:
                print(f"Verified {destination}")
                return
            raise RuntimeError(
                f"checksum failed for {destination}: expected {archive.sha1}, got {actual}. "
                "Keep the file to inspect; remove it to restart from zero."
            )

        if attempt == retries:
            raise RuntimeError(f"download failed after {retries} attempts: {error}") from error
        delay = min(5 * attempt, 60)
        print(f"Download interrupted ({error}); retrying in {delay}s", file=sys.stderr)
        time.sleep(delay)


def extract(archive: Path, root: Path) -> None:
    if extractor := shutil.which("bsdtar"):
        command = [extractor, "-xf", str(archive), "-C", str(root)]
    elif extractor := shutil.which("7z") or shutil.which("7zz"):
        command = [extractor, "x", "-y", f"-o{root}", str(archive)]
    else:
        raise RuntimeError(
            "FMA archives use ZIP compression unsupported by some unzip versions. "
            "Install bsdtar or 7-Zip."
        )
    print(f"Extracting {archive}")
    subprocess.run(command, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        default=os.environ.get("ACRLAB_FMA_DIR", "data/fma"),
        help="FMA root (default: ACRLAB_FMA_DIR or data/fma)",
    )
    parser.add_argument("--no-extract", action="store_true", help="download and verify only")
    args = parser.parse_args()

    root = Path(args.data_dir).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    for archive in ARCHIVES:
        destination = root / archive.name
        download(archive, destination)
        marker = root / archive.extracted_marker
        if not args.no_extract and not marker.exists():
            extract(destination, root)
    print(f"FMA-small is ready under {root}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1)
