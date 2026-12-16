# Version identification (covers and re-recordings)

Fingerprinting answers "is this that recording?". Version identification
answers "is this a performance of that composition?". A cover, a live take
or a re-recording shares no audio with the original: the key, tempo,
instruments and singer can all differ. The two questions map onto the two
copyrights in a piece of music, the sound recording and the composition,
and a match system needs both.

| module | role |
|---|---|
| `versionid.py` | chroma features, the 2DFTM baseline embedder, `VersionIndex`, `VersionStage`, the evaluation protocol |
| `metrics.py` | mean average precision, mean rank of the first correct version |
| `synth.py` | `make_song` / `render` / `make_cover`: one composition, many performances |

## What has and has not been run

Everything here runs without model weights and is tested. The numbers
below come from **synthetic covers**: 20 generated tunes, each rendered
three times with a different key, tempo and instrument. They show that the
pipeline and the protocol work and that the matchers differ in kind. They
say nothing about accuracy on real covers, which also change structure,
harmony, melody and vocals.

No trained model and no real cover dataset have been run.

## Result on synthetic covers

`acrlab eval-versions --matcher all` (60 tracks, 20 works):

| degradation | chroma 2DFTM | landmark fingerprint | spectral embedding |
|---|---|---|---|
| clean | 0.94 | 0.07 | 0.12 |
| mp3 32k | 0.94 | 0.07 | 0.11 |
| noise 10 dB | 0.94 | 0.08 | 0.14 |
| lowpass 2 kHz | 0.94 | 0.07 | 0.11 |
| pitch +1 st | 0.93 | 0.14 | 0.18 |
| tempo +10% | 0.94 | 0.09 | 0.13 |
| speed +10% | 0.93 | 0.11 | 0.17 |

Values are mean average precision; a random ranking scores about 0.11
here. Both fingerprint matchers are at chance, as they should be: there is
no shared audio to find. The chroma baseline is unmoved by the pitch,
tempo and speed rows that collapse fingerprinting in `acrlab demo`, since
it was built to ignore exactly those changes. At a 1% false-positive rate
on different-work pairs it recalls about 0.88 of same-work pairs.

## The baseline

`chroma_2dftm_embedder` follows Ellis and Bertin-Mahieux (2012):

1. **Chroma.** Fold the spectrum onto 12 pitch classes, about 4 frames a
   second. This drops most of the timbre and keeps harmony and melody.
2. **2-D Fourier magnitude of chroma patches.** A key change rotates the
   chroma rows, which only changes the phase of the transform, so the
   magnitude ignores it. The same holds for where in the bar a patch starts.
3. **Median over patches**, giving one vector per track.
4. **Several time scales.** The original uses beat-aligned chroma for tempo
   invariance. There is no beat tracker here, so each track is embedded at
   five time scales and two tracks are compared by their best pair.

One detail mattered in testing: each pitch class is the mean power of its
bins and the per-frame median is subtracted, so broadband noise cancels.
Without that, noise at 10 dB SNR cut the baseline's MAP from 0.94 to 0.61.

## Using it

```python
from acrlab import VersionIndex, VersionStage

index = VersionIndex()                       # chroma baseline
for work, audio in originals.items():
    index.add(work, audio)

stage = VersionStage(index, threshold=0.9)   # no threshold, nothing is flagged
stage.run(candidate)
```

Take the threshold from an evaluation, as the similarity at an acceptable
false-positive rate on different-work pairs. It belongs to the embedder.

### Plugging in a trained model

`VersionIndex` takes any function `Audio -> [k, dim]`:

```python
index = VersionIndex(embed=my_model_embed)
```

Return one vector per track, or several (chunks of a long recording):
tracks are compared by their best-matching pair. Models such as
Discogs-VINet compute a constant-Q transform and a learned embedding;
wrap that as the function.

## Evaluating

```bash
acrlab eval-versions                     # synthetic covers
acrlab eval-versions path/to/covers32k   # one sub-folder per work
acrlab eval-versions --matcher all       # fingerprint matchers through the same test
```

```python
from acrlab.versionid import evaluate_versions, format_version_table, load_work_folders

tracks, works, unreadable = load_work_folders("covers80/covers32k")
print(format_version_table(evaluate_versions(VersionIndex(), tracks, works)))
```

The protocol is the standard one: every track queries all the others, and
the other versions of its work are the right answers. References stay
clean and only the queries are degraded.

- **MAP** and **MR1** (mean rank of the first correct version) measure retrieval.
- **EER** and **recall at a fixed FPR** treat every pair of tracks as a
  same-work or different-work decision, which is the form an enforcement
  threshold takes.

Ties in the ranking are broken at random with a fixed seed. Versions of a
work sit next to each other in most datasets, so breaking ties by position
would hand a matcher that returns "no evidence" a perfect or a worst-case
score by accident.

## Still to do for issue #7

1. Run the baseline on Covers80 and record the table. Published 2DFTM
   results on real covers are far below the synthetic numbers above.
2. Wrap a trained model (Discogs-VINet) as an embedder and compare.
3. Report a larger set (Da-TACOS) once the model is in.
