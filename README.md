# acrlab

A small lab for audio content recognition in a trust and safety setting:
a working fingerprint matcher, a harness that measures how matchers hold up
under evasion-style edits, and adapters for model-backed detectors.

## Install and run

```bash
pip install -e ".[dev]"
pytest
acrlab demo                              # synthetic audio, no data needed
acrlab eval-fp refs/ distractors/        # your own catalog
```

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
| speed +2% | 1.00 | 0.05 | 0.85 |
| speed +5% | 0.05 | 0.49 | 0.00 |
| speed +10% | 0.07 | 0.49 | 0.00 |

Landmark fingerprinting shrugs off noise, band-limiting and clipping, and
collapses once playback speed changes by 5%. That gap is the reason the
field moved to learned embeddings and version identification. These numbers
come from synthetic tones, so read them for the shape, not the values.

## Layout

| module | role |
|---|---|
| `fingerprint.py` | Wang-style landmark hashing with an in-memory inverted index |
| `degrade.py` | noise, lowpass, clipping, speed change |
| `metrics.py` | EER, recall at a fixed false-positive rate |
| `evaluate.py` | robustness harness |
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
   `add` / `query` interface and rerun the harness against the speed rows.
2. Add codec round-trips (ffmpeg mp3/opus) and pitch-only shift to `degrade.py`.
3. Add a version-ID stage (Discogs-VINet) for covers and re-recordings.
4. Add a spoof stage (W2V2-AASIST) and evaluate on SingFake or CtrSVDD,
   with and without Demucs vocal separation.
5. Generalize `evaluate.py` to score any `Stage`, so every detector gets the
   same degradation table.
