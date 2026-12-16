# Spoof (synthetic voice) detection

`SpoofStage` turns a clip-level anti-spoofing model into a track-level
finding. It is built from three pieces that are useful on their own:

| module | role |
|---|---|
| `windowed.py` | cut a track into windows, skip silence, score, aggregate, localise flagged spans |
| `spoof.py` | the stage, threshold calibration, and the W2V2-AASIST adapter |
| `labeled.py` | evaluate any scorer on a labelled manifest, overall and per group |

## What has and has not been run

**The ONNX path is verified against the real model.** On 1,000 ASVspoof 2019
LA test clips (500 bona fide, 500 spoof), `w2v2_aasist_onnx_scorer` was
compared with the scores published in the
[model repository](https://huggingface.co/SpeechAntiSpoofingBenchmarks/W2V2-AASIST):

| check | result |
|---|---|
| ONNX signature | input `wav [batch, 64600]`, output `logits [batch, 2]` |
| sign | 100% agreement, so negating the bona-fide logit is right |
| agreement | correlation 0.999999; absolute difference median 9.4e-4, max 0.20 on logits of about +-6 |
| EER on these clips | 0.20% from this code, 0.20% from the published scores |
| short clips | 769 of the 1,000 are under one window; the tiling here matches the model's own |
| CPU cost | 182 ms per window, single process, no GPU (32-core aarch64) |

`scripts/check_w2v2_aasist.py` repeats the check. The export and the
PyTorch model differ by float error, so it compares with a tolerance.

Not run: the PyTorch path (`w2v2_aasist_scorer`), which the agreement above
makes optional, and anything on singing data. Everything else has tests
that need no weights.

## Using it

```python
from acrlab.spoof import SpoofStage

# pip install "acrlab[spoof]"  (onnxruntime only)
stage = SpoofStage.from_w2v2_aasist_onnx("models/W2V2-AASIST/w2v2-aasist.onnx")

cal = stage.calibrate(genuine_tracks, fpr=0.01)   # scores are raw logits until this
finding = stage.run(audio)[0]
finding.flagged, finding.detail["spans"]
```

`SpoofStage.from_w2v2_aasist(repo_dir)` is the PyTorch reference path. It
needs `speech_spoof_bench`, fairseq 0.12.2 and the 3.8 GB XLS-R base
weights, so use it to check the ONNX path, not for everyday runs.

Any other model plugs in as a function
`(windows [n, samples], sample_rate) -> scores [n]`, higher meaning more
synthetic.

### Calibration

`calibrate` sets two thresholds at the requested false-positive rate and
returns a record of what it used:

- `threshold`, from per-track scores, decides whether a track is flagged.
- `window_threshold`, from pooled window scores, decides which windows form
  the reported spans. Window scores spread wider than their per-track mean,
  so one threshold cannot serve both. Spans are reported only for flagged
  tracks.

Tracks with no audible window score NaN and are dropped and counted, never
scored as 0.0, which is a real and extreme value on a logit scale.
Calibration raises when fewer than `1 / fpr` usable tracks remain, because
the threshold would then be just the highest genuine score.

### Music

The model was trained on speech. For songs, pass a vocal separator as
`preprocess` so it hears the voice and not the backing track; silent
stretches of the stem are skipped instead of scored. No separator ships
here: wrap Demucs or similar as `Audio -> Audio`.

### Choosing the aggregate

| aggregate | catches | cost |
|---|---|---|
| `mean` | fully synthetic tracks | misses a short synthetic passage |
| `max` | one synthetic passage in a real track | inherits the worst window's false positives |
| `top_k` | in between | one more parameter (`top_frac`) |

Recalibrate after changing it: the threshold belongs to the aggregate.

## Evaluating

```python
from acrlab.labeled import ScoreCache, evaluate_labeled, read_manifest
from acrlab.evaluate import format_table

result = evaluate_labeled(
    stage.score, read_manifest("singfake/manifest.csv"),
    cache=ScoreCache("runs/scores.json"), scorer_id="w2v2-aasist-onnx/mean/full-mix",
)
print(result.coverage())
for group, rows in result.groups.items():
    print(group, format_table(rows), sep="\n")
```

Unreadable files and files with no audible window are left out and listed
in the result, so every table states how many files it covers. The default
suite is the short `spoof_suite()` (clean, mp3, opus, noise, low-pass),
since each row costs a model pass per file. The cache holds final track
scores: change `scorer_id` whenever the model, aggregate, windowing or
preprocessing changes.

The manifest is `path,label[,group]`. Put the generalisation split in
`group` (seen vs unseen singer, generator, or codec) and compare the groups,
not only the overall row. For this checkpoint the model card reports an
equal error rate of 0.22% on ASVspoof 2019 LA, the data it was trained on,
against 11.22% on In-the-Wild and 16.25% on ASVspoof 5. Expect singing to
be harder again.

The degradation rows matter here as much as for fingerprinting. A detector
can depend on a cue that ordinary processing removes: in the tests, a
stand-in detector keyed on energy above 5 kHz is perfect on clean audio and
at chance after a 4 kHz low-pass.

## Planning a run

At 182 ms per window, a 30-second track is about 14 windows at the default
hop, so about 2.6 s per degradation and about 13 s for the five-row
`spoof_suite()` on CPU. Use the score cache.

When building a manifest from the ASVspoof 2019 LA parquet files, map the
labels explicitly: `label` 0 is bona fide and 1 is spoof, and the test
split is about 89% spoof.

## Still to do for issue #5

1. Build manifests for SingFake or CtrSVDD and record a results table.
2. Compare full mix against separated vocals.
3. Report seen and unseen singers separately.
