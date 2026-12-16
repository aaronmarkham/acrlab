# acrlab

A small lab for audio content recognition in a trust and safety setting:
a working fingerprint matcher, a harness that measures how any detector
holds up under evasion-style edits, and adapters for model-backed detectors.

## Install and run

```bash
pip install -e ".[dev]"
pytest
acrlab demo                              # synthetic audio, no data needed
acrlab eval-fp refs/ distractors/        # your own catalog
```

The codec rows need `ffmpeg` with libmp3lame and libopus on the PATH; they
are left out of the table when it is missing.

## What the demo shows

Output of `acrlab demo` (20 synthetic reference tracks, 20 distractors,
5-second queries):

| degradation | top-1 | EER | recall @ 1% FPR |
|---|---|---|---|
| clean | 1.00 | 0.00 | 1.00 |
| noise 10 dB | 1.00 | 0.00 | 1.00 |
| noise 0 dB | 1.00 | 0.00 | 1.00 |
| lowpass 2 kHz | 1.00 | 0.00 | 1.00 |
| clip 30% | 1.00 | 0.00 | 1.00 |
| mp3 32k | 1.00 | 0.00 | 1.00 |
| opus 16k | 1.00 | 0.00 | 1.00 |
| speed +2% | 1.00 | 0.05 | 0.85 |
| speed +5% | 0.05 | 0.49 | 0.00 |
| speed +10% | 0.07 | 0.49 | 0.00 |
| tempo +5% | 1.00 | 0.06 | 0.85 |
| tempo +10% | 0.80 | 0.30 | 0.35 |
| pitch +0.5 st | 0.57 | 0.34 | 0.33 |
| pitch +1 st | 0.07 | 0.45 | 0.05 |

Landmark fingerprinting shrugs off noise, band-limiting, clipping and
low-bitrate re-encoding. It degrades under tempo change, which stretches the
time gaps inside each hash, and collapses under pitch change, which moves
every peak to a different frequency bin. Speed change does both at once.
That gap is the reason the field moved to learned embeddings and version
identification. These numbers come from synthetic tones, so read them for
the shape, not the values.

## Evaluating any detector

`evaluate_detector` takes anything that maps audio to a score:

```python
from acrlab.evaluate import evaluate_detector, format_table, stage_scorer

rows = evaluate_detector(stage_scorer(my_stage), positives, negatives)
print(format_table(rows))
```

Positives and negatives are both degraded, so the table also catches a
detector that starts flagging legitimate audio once it has been re-encoded.

## Layout

| module | role |
|---|---|
| `fingerprint.py` | Wang-style landmark hashing with an in-memory inverted index |
| `degrade.py` | noise, lowpass, clipping, mp3/opus round-trip, speed, tempo, pitch |
| `metrics.py` | EER, recall at a fixed false-positive rate |
| `evaluate.py` | robustness harness for fingerprinters and for any scorer |
| `pipeline.py`, `stages.py` | independent stages returning `Finding`s |
| `synth.py` | deterministic music-like test audio |

## Stages

| stage | backing project | status |
|---|---|---|
| `FingerprintStage` | this repo | tested |
| `WatermarkStage` | AudioSeal | adapter written from docs, not run |
| `SyntheticSongStage` | SONICS SpecTTTra | adapter written from docs, not run |
| `VoiceMatchStage` | SpeechBrain ECAPA | adapter written from docs, not run |

## Next steps

1. Swap in a neural fingerprinter (neural-audio-fp) behind the same
   `add` / `query` interface and rerun the harness against the speed,
   tempo and pitch rows.
2. Add a spoof stage (W2V2-AASIST) and evaluate on SingFake or CtrSVDD,
   with and without Demucs vocal separation.
3. Run and verify the three model-backed adapters, then put each through
   `evaluate_detector`.
4. Add a version-ID stage (Discogs-VINet) for covers and re-recordings.
