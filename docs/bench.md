# The detector scoreboard

`acrlab bench` scores one candidate transformation against every detector
at once: first on a single track while you tinker, then on a folder.

```bash
acrlab bench track.flac --chain pitch=0.5,tempo=1.03
acrlab bench track.flac --recipe phone-rip --start 30 --duration 10
acrlab bench --set path/to/tracks --recipe pitch-nudge
acrlab bench --list-detectors
```

## One track

```
01-anchors-aweigh.flac: speed=1.25
clip 8s to 18s, ranked against 9 other recordings

detector            clean    after    floor   kept  verdict   note
landmark         2.13e+03        2        2     0%  EVADED    original ranked 2 of 10
spectral                1    0.188    0.184    19%  EVADED    original ranked 2 of 10
chroma                  1    0.961    0.897    96%  detected  top match, 1.0x the runner-up

Evades 2 of 3 detectors that caught the original: landmark, spectral.
```

| column | meaning |
|---|---|
| clean | score when the untouched clip is the query |
| after | score when the transformed clip is the query |
| floor | the highest score the original gets from unrelated audio put through the same transformation |
| kept | after / clean |
| verdict | `detected`, `EVADED` (caught before, not after), `missed` (not caught even clean) or `-` (no verdict) |

Scores are on each detector's own scale, so compare across a row, not down
a column.

### What counts as detected

For a matcher, the original must be the top match **and** score above the
floor. Rank alone is not enough: a matcher whose score has collapsed
still ranks something first, and among ten candidates that is the right
one by luck fairly often. In testing, the landmark matcher kept under 1%
of its score after a pitch and tempo change and still ranked the original
first by a single hash.

The floor comes from about 32 clips of the background recordings, each
put through the candidate transformation and scored against the original.
By default the background is the ten bundled public-domain recordings;
`--background DIR` uses your own, which is what makes the floor mean
something for your material.

The track must not be in its own background. The file itself is left out
by path, and a copy under another name is caught by content: before
anything else, the clean clip is matched against the background with the
landmark fingerprint, and any recording that reaches half the track's own
score is left out and named in the output. That covers a re-encode, a
watermarked copy or a remaster. Unrelated audio scores a handful of
hashes against thousands, so the check has a wide margin. It will not
catch a copy that has been pitched or sped up.

For a scoring stage (synthetic voice, synthetic song, watermark), the
verdict is the stage's own flag before and after. These rows only say
something when the original is flagged to begin with, and the note says
so when it is not. A stage with no threshold reports scores only.

## A set

```
pitch=0.5,tempo=1.03
10 tracks, one 10s clip each

detector           clean   after  evaded  score kept
landmark            100%      0%    100%          0%
spectral            100%    100%      0%         89%
chroma              100%     60%     40%         93%
```

Matchers index the whole set, and each track queries it with one clip
before and after the transformation. `evaded` is the share lost among
tracks that were detected clean. The floor here comes from the best
wrong-track score across the set's queries.

This measures identification inside the set. For recall at a fixed
false-positive rate against held-out distractors, use `eval-fma` and the
other `eval-*` commands with `--recipe`.

## Detectors

| name | kind | needs |
|---|---|---|
| `landmark` | identify | nothing |
| `spectral` | identify | nothing |
| `chroma` | identify (whole track) | nothing |
| `neural` | identify | the neural fingerprint module and its weights |
| `spoof` | score | `ACRLAB_W2V2_AASIST_ONNX` pointing at the model file |
| `synthetic_song` | score | the `synthetic` extra |
| `watermark` | score | the `watermark` extra |

The first three run by default. `--detectors all` tries everything and
lists what it had to skip and why; `--detectors landmark,neural` picks.
A detector that cannot load never fails the run.

`chroma` is queried with the whole track, transformed, since a cover is a
whole performance. On real recordings its margins are thin (a floor of
about 0.92 against scores of about 0.95), which is the baseline's low
specificity showing, not the scoreboard.

## From Python

```python
from acrlab.bench import bench_track, bench_set, select_detectors
from acrlab.chain import parse_chain

result = bench_track(track, parse_chain("pitch=0.5,tempo=1.03"), background=others)
result.rows[0].evaded
result.to_dict()          # also what `--json` prints
```

`--json` and `to_dict()` are the interface for other front ends.

## Verification with real weights

All seven detectors were run end to end with real weights in review, on a
bundled recording: the LAION neural fingerprint, W2V2-AASIST (ONNX),
SONICS and AudioSeal. The neural matcher detects through `mp3=64k` and is
evaded by `speed=1.25`, which fits its training range of about 3%. An
AudioSeal-watermarked copy is still flagged after `mp3=64k` and no longer
flagged after `speed=1.25`.

**Do not read the `spoof` column on music.** It has no threshold until
calibrated, so it prints scores only, and the raw score is not
interpretable there: W2V2-AASIST is trained on speech, and on a genuine
public-domain music recording it gave +1.56, on the synthetic side of
zero, and +2.89 after a speed change.

## Limits

- All audio is decoded at 16 kHz. Detectors that would use more are not
  given it.
- A single-track run takes 6 to 12 seconds on CPU with the default
  detectors, mostly transforming the null clips. Nothing is cached yet.
- No measure of how audible the transformation is (issue #20).
