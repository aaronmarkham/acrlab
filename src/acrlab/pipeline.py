from __future__ import annotations

from .types import Audio, Finding, Stage


class Pipeline:
    """Run independent stages over one piece of audio and collect findings.

    A stage that raises is reported as an errored finding rather than
    sinking the run, so one missing model does not hide the other verdicts.
    """

    def __init__(self, stages: list[Stage]):
        self.stages = stages

    def run(self, audio: Audio) -> list[Finding]:
        findings: list[Finding] = []
        for stage in self.stages:
            try:
                findings.extend(stage.run(audio))
            except Exception as exc:  # noqa: BLE001 - surfaced in the finding
                findings.append(
                    Finding(stage.name, "error", 0.0, False, {"error": repr(exc)})
                )
        return findings
