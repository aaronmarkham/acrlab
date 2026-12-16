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
skipping, span localisation, calibration, the labelled evaluation, and the
adapter wiring against a stub with the model card's interface.

The W2V2-AASIST model itself has **not** been run. `w2v2_aasist_scorer`
follows the interface on the
[model card](https://huggingface.co/SpeechAntiSpoofingBenchmarks/W2V2-AASIST).
The first real run should confirm the input length (the card says 64,600
samples, while its own example passes 48,000) and the score direction.

## Using it

```python
from acrlab.spoof import SpoofStage

# A local copy of the model repository, with the checkpoint and the XLS-R
# base weights the model card tells you to fetch.
stage = SpoofStage.from_w2v2_aasist("models/W2V2-AASIST", aggregate="mean")

stage.calibrate(genuine_tracks, fpr=0.01)   # scores are raw logits until this
finding = stage.run(audio)[0]
finding.flagged, finding.detail["spans"]
```

Any other model plugs in as a function
`(windows [n, samples], sample_rate) -> scores [n]`, higher meaning more
synthetic.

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
from acrlab.labeled import evaluate_labeled, read_manifest
from acrlab.evaluate import format_table

results, skipped = evaluate_labeled(stage.score, read_manifest("singfake/manifest.csv"))
for group, rows in results.items():
    print(group, format_table(rows), sep="\n")
```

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

1. Run the real model and confirm the adapter.
2. Build manifests for SingFake or CtrSVDD and record a results table.
3. Compare full mix against separated vocals.
