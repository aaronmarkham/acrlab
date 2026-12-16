#!/usr/bin/env python3
"""Run opt-in live checks for AudioSeal, SONICS, and SpeechBrain ECAPA.

Install the four extras first:
    pip install -e ".[watermark,synthetic,voice,adapter-verify]"

The script downloads one SONICS fake song by HTTP range plus two public
SpeechBrain model-card clips. Model weights download through their libraries.
No downloaded sample or weight is added to Git.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import sys
import urllib.request
from pathlib import Path

import numpy as np

SONICS_ARCHIVE = (
    "https://huggingface.co/datasets/awsaf49/sonics/resolve/main/"
    "fake_songs/part_01.zip"
)
SONICS_MEMBER = "fake_songs/fake_00001_suno_0.mp3"
SPEECH_SAMPLES = {
    "voxceleb-00003.wav": "https://cdn-media.huggingface.co/speech_samples/VoxCeleb1_00003.wav",
    "voxceleb-00004.wav": "https://cdn-media.huggingface.co/speech_samples/VoxCeleb_00004.wav",
}


def _download(url: str, destination: Path) -> Path:
    if not destination.exists():
        request = urllib.request.Request(url, headers={"User-Agent": "acrlab adapter verifier"})
        with urllib.request.urlopen(request, timeout=180) as response:
            destination.write_bytes(response.read())
    return destination


def _samples(cache: Path) -> tuple[Path, Path, Path]:
    from remotezip import RemoteZip

    cache.mkdir(parents=True, exist_ok=True)
    fake = cache / Path(SONICS_MEMBER).name
    if not fake.exists():
        with RemoteZip(SONICS_ARCHIVE) as archive:
            fake.write_bytes(archive.read(SONICS_MEMBER))
    speech = [_download(url, cache / name) for name, url in SPEECH_SAMPLES.items()]
    return fake, speech[0], speech[1]


def verify(cache: Path, real_path: Path) -> dict:
    if platform.machine().lower() in {"arm64", "aarch64"}:
        os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

    import torch
    from audioseal import AudioSeal

    from acrlab.audio import load, resample
    from acrlab.stages import SyntheticSongStage, VoiceMatchStage, WatermarkStage
    from acrlab.types import Audio

    fake_path, voice_a_path, voice_b_path = _samples(cache)
    real = resample(load(real_path), 16000)
    watermark_audio = Audio(real.samples[: 30 * 16000], 16000)

    generator = AudioSeal.load_generator("audioseal_wm_16bits").eval()
    message = torch.tensor(
        [[0, 0, 0, 1, 0, 1, 1, 0, 0, 1, 1, 1, 1, 0, 1, 0]],
        dtype=torch.int32,
    )
    waveform = torch.from_numpy(watermark_audio.samples)[None, None, :]
    with torch.inference_mode():
        marked = waveform + generator.get_watermark(
            waveform, sample_rate=16000, message=message
        )
    watermark = WatermarkStage()
    clean_finding = watermark.run(watermark_audio)[0]
    marked_finding = watermark.run(
        Audio(marked.squeeze().cpu().numpy().astype(np.float32), 16000)
    )[0]
    bit_errors = sum(
        actual != expected
        for actual, expected in zip(marked_finding.detail["message_bits"], message[0].tolist())
    )

    synthetic = SyntheticSongStage()
    real_finding = synthetic.run(real)[0]
    fake_finding = synthetic.run(load(fake_path))[0]

    voice_a = resample(load(voice_a_path), 16000)
    voice_b = resample(load(voice_b_path), 16000)
    midpoint = len(voice_a.samples) // 2
    voice = VoiceMatchStage()
    voice.enroll("speaker-a", Audio(voice_a.samples[:midpoint], 16000))
    same = voice.run(Audio(voice_a.samples[midpoint:], 16000))[0]
    different = voice.run(voice_b)[0]

    result = {
        "versions": {
            name: importlib.metadata.version(name)
            for name in (
                "audioseal",
                "sonics",
                "speechbrain",
                "torch",
                "torchaudio",
                "torchvision",
            )
        },
        "audioseal": {
            "clean_score": clean_finding.score,
            "marked_score": marked_finding.score,
            "message_bit_errors": bit_errors,
        },
        "sonics": {
            "real_score": real_finding.score,
            "fake_score": fake_finding.score,
        },
        "ecapa": {
            "same_speaker_score": same.score,
            "different_speaker_score": different.score,
        },
    }
    result["passed"] = bool(
        clean_finding.score < 0.5
        and marked_finding.score >= 0.5
        and bit_errors == 0
        and real_finding.score < 0.5
        and fake_finding.score >= 0.5
        and same.score > different.score
    )
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--cache-dir", default="data/adapter_samples")
    parser.add_argument("--real", default="data/current/01-anchors-aweigh.flac")
    args = parser.parse_args(argv)

    result = verify(Path(args.cache_dir), Path(args.real))
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
