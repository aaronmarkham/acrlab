# Spoof (synthetic voice) detection

`SpoofStage` turns a clip-level anti-spoofing model into a track-level
finding. It is built from three pieces that are useful on their own:

| module | role |
|---|---|
| `windowed.py` | cut a track into windows, skip silence, score, aggregate, localise flagged spans |
| `spoof.py` | the stage, threshold calibration, and the W2V2-AASIST adapter |
| `labeled.py` | evaluate any scorer on a labelled manifest, overall and per group |

## What has and has not been run

Everything except the real model has tests: windowing, aggregation, silence
handling, span localisation, calibration, the labelled evaluation and its
cache, and both adapters (the PyTorch one against a stub with the wrapper's
interface, the ONNX one against a toy ONNX model with the real input shape).

The W2V2-AASIST model itself has **not** been run through this code. Its
interface was confirmed by reading the
[model repository](https://huggingface.co/SpeechAntiSpoofingBenchmarks/W2V2-AASIST):
input is exactly 64,600 samples at 16 kHz, and `score_batch` returns the
bona-fide logit, so negating it gives a spoof score. What remains unchecked
is the ONNX export's output layout and numerical agreement with PyTorch.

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

## Still to do for issue #5

1. Run the ONNX scorer on real audio and confirm its output layout.
2. Check the adapter exactly: the model repository publishes per-utterance
   reference scores for ASVspoof 2019 LA and In-the-Wild, computed on the
   same first-64,600-sample window. Score a few dozen of those files and
   compare.
3. Build manifests for SingFake or CtrSVDD and record a results table.
4. Compare full mix against separated vocals.
