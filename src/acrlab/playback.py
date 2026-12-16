"""Local WAV export and playback helpers for the audition CLI."""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path
from typing import Callable

import soundfile as sf

from .types import Audio


class PlaybackUnavailable(RuntimeError):
    """Raised when no supported command-line audio player is installed."""


def player_command(
    path: str | Path,
    *,
    platform: str | None = None,
    finder: Callable[[str], str | None] = shutil.which,
) -> list[str]:
    """Return the safest available command for playing a WAV file."""
    path = str(path)
    platform = platform or sys.platform
    if platform == "darwin" and finder("afplay"):
        return ["afplay", path]
    if finder("ffplay"):
        return ["ffplay", "-nodisp", "-autoexit", "-loglevel", "error", path]
    if platform.startswith("linux") and finder("aplay"):
        return ["aplay", "-q", path]
    raise PlaybackUnavailable(
        "no supported audio player found; install ffplay, or use --save-dir to export WAV files"
    )


def play(path: str | Path) -> None:
    """Play a WAV file synchronously."""
    subprocess.run(player_command(path), check=True)


def write_wav(path: str | Path, audio: Audio) -> Path:
    """Write audio as a widely supported 16-bit WAV file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, audio.samples, audio.sr, subtype="PCM_16")
    return path
