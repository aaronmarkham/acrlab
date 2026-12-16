from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np


@dataclass
class Audio:
    """Mono float32 samples in [-1, 1] plus a sample rate."""

    samples: np.ndarray
    sr: int

    @property
    def duration(self) -> float:
        return len(self.samples) / self.sr


@dataclass
class Finding:
    """One stage's verdict on one piece of audio."""

    stage: str
    label: str
    score: float
    flagged: bool
    detail: dict = field(default_factory=dict)


class Stage(Protocol):
    """A detector. Stages are independent so each can be evaluated alone."""

    name: str

    def run(self, audio: Audio) -> list[Finding]: ...
