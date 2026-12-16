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
acrlab audition                          # hear a synthetic before/after example
acrlab audition song.mp3 --effect "pitch +1 st"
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

## Embedding-based matching

`EmbeddingIndex` is the retrieval half of a neural fingerprinter: segment
the audio, embed each segment, search nearest neighbours, vote on a
consistent offset. It has the same `add` / `query` surface as
`FingerprintIndex`, so the harness scores either:

```bash
acrlab demo --matcher spectral
```

`spectral_embedder` is an untrained stand-in so this runs without weights.
On the 20-track synthetic demo it holds top-1 at 1.00 through pitch +1
semitone and tempo +10%, where the landmark matcher drops to 0.07 and 0.80,
and gives ground at 0 dB noise (0.97) and speed +10% (0.88). Its coarse
bands buy that tolerance by giving up specificity, which a 20-track catalog
does not punish and a real one would. To plug in a trained model, pass any
callable `(segments [n, samples], sample_rate) -> embeddings [n, dim]`:

```python
index = EmbeddingIndex(embed=my_model_embed, sr=8000, win_s=1.0, hop_s=0.5)
```

## Evaluating any detector

`evaluate_detector` takes anything that maps audio to a score:

```python
from acrlab.evaluate import evaluate_detector, format_table, stage_scorer

rows = evaluate_detector(stage_scorer(my_stage), positives, negatives)
print(format_table(rows))
```

Positives and negatives are both degraded, so the table also catches a
detector that starts flagging legitimate audio once it has been re-encoded.

## Auditioning degradations

Use `audition` to hear the same clip before and after a degradation. With no
file, acrlab generates a deterministic synthetic track. With no `--effect`, an
interactive terminal presents a numbered preset menu.

```bash
acrlab audition
acrlab audition song.mp3 --effect "opus 16k" --start 30 --duration 8
acrlab audition song.mp3 --effect "speed +5%" --save-dir audition-output
acrlab audition --list-effects
```

After both clips play, enter `o` or `d` to replay one, `s` to save both as WAV
files, or `q` to quit. Use `--no-interactive` to play each clip once. Playback
uses `afplay` on macOS, then falls back to `ffplay`; Linux also supports
`aplay`.

## Layout

| module | role |
|---|---|
| `fingerprint.py` | Wang-style landmark hashing with an in-memory inverted index |
| `embedding.py` | segment embeddings, nearest-neighbour search, offset voting |
| `degrade.py` | noise, lowpass, clipping, mp3/opus round-trip, speed, tempo, pitch |
| `metrics.py` | EER, recall at a fixed false-positive rate |
| `evaluate.py` | robustness harness for fingerprinters and for any scorer |
| `pipeline.py`, `stages.py` | independent stages returning `Finding`s |
| `playback.py` | local WAV export and command-line playback |
| `synth.py` | deterministic music-like test audio |

## Stages

| stage | backing project | status |
|---|---|---|
| `FingerprintStage` | this repo | tested |
| `WatermarkStage` | AudioSeal | adapter written from docs, not run |
| `SyntheticSongStage` | SONICS SpecTTTra | adapter written from docs, not run |
| `VoiceMatchStage` | SpeechBrain ECAPA | adapter written from docs, not run |

## Next steps

1. Wrap a trained fingerprinting model (neural-audio-fp or a PyTorch port)
   as an `embed` callable for `EmbeddingIndex`, and rerun the harness on a
   real catalog large enough to test specificity.
2. Add a spoof stage (W2V2-AASIST) and evaluate on SingFake or CtrSVDD,
   with and without Demucs vocal separation.
3. Run and verify the three model-backed adapters, then put each through
   `evaluate_detector`.
4. Add a version-ID stage (Discogs-VINet) for covers and re-recordings.
