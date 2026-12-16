# Stacking transformations: chains and recipes

A red-team loop for a matcher has three steps: build a transformation,
listen to it, and measure what it does to detection. This is the tooling
for that loop.

- A **chain** is an ordered stack of steps, written as text.
- A **recipe** is a chain with a name and notes, saved to a file.

```
pitch=0.5,tempo=1.03,lowpass=6000,mp3=64k
```

Steps run left to right. The form needs no shell quoting, a step may
repeat, and order matters (`mp3=64k,pitch=1` re-encodes first).

## Steps

`acrlab recipe steps` prints this table.

| step | range | effect |
|---|---|---|
| `pitch=0.7` | -12 to 12 semitones | shift pitch, keep tempo |
| `tempo=1.04` | 0.5 to 2 x | change tempo, keep pitch |
| `speed=1.05` | 0.5 to 2 x | tempo and pitch together |
| `noise=30` | -10 to 80 dB SNR | add white noise |
| `lowpass=6000` | 100 to 24000 Hz | remove content above |
| `highpass=200` | 20 to 8000 Hz | remove content below |
| `bandlimit=11025` | 2000 to 48000 Hz | resample down and back |
| `clip=0.5` | 0.01 to 1 of peak | hard clipping |
| `gain=-6` | -40 to 40 dB | level |
| `reverb=0.4` | 0.05 to 5 s RT60 | a room, 30% wet |
| `mp3=64k`, `opus=24k` | bitrate | codec round-trip (needs ffmpeg) |

Filters adapt to the audio's sample rate: a low-pass or band-limit above
what the audio already contains is a no-op, so one recipe works on audio
decoded at 8 kHz and at 16 kHz.

## One track: listen and tinker

```bash
acrlab audition track.flac --chain pitch=0.5,tempo=1.03
```

After the first playback the prompt takes:

| key | does |
|---|---|
| `o`, `d` | replay the original or the transformed clip |
| `c pitch=1,reverb=0.3` | replace the chain and replay |
| `+ mp3=64k` | add steps to the end |
| `-` | drop the last step |
| `w name` | save the current chain as a recipe |
| `s` | save both clips as WAV |
| `q` | quit |

`--start` and `--duration` pick the clip. `--save-recipe NAME` saves
without the prompt, and `--recipe NAME` starts from a saved one.

## Recipes

```bash
acrlab recipe save pitch-nudge pitch=0.5,tempo=1.03 --notes "hard to notice"
acrlab recipe list
acrlab recipe show pitch-nudge
```

Recipes are small JSON files in `./recipes` (or `ACRLAB_RECIPE_DIR`, or
`--recipe-dir`), so they can be committed and shared. Three ship with the
repository:

| recipe | chain | models |
|---|---|---|
| `nightcore` | `speed=1.25` | a sped-up re-upload |
| `pitch-nudge` | `pitch=0.5,tempo=1.03` | small offsets, hard to hear |
| `phone-rip` | `highpass=300,lowpass=3400,reverb=0.3,noise=25,mp3=64k` | played through a speaker and re-recorded |

## At scale

Every fingerprint evaluation command takes `--chain` or `--recipe`. It
then evaluates two rows, clean and the candidate, which keeps a
catalog-sized run short enough to repeat while tinkering:

```bash
acrlab demo --recipe pitch-nudge
acrlab eval-dataset --tracks 200 --recipe pitch-nudge --matcher spectral
acrlab eval-fma --limit 1000 --chain pitch=0.5,tempo=1.03
```

In code a chain is an ordinary degradation, so it goes into any suite,
including the ones for detectors and for version ID:

```python
from acrlab.chain import load_recipe, parse_chain
from acrlab.degrade import identity

suite = {"clean": identity, "candidate": parse_chain("pitch=0.5,tempo=1.03")}
evaluate_detector(stage.score, positives, negatives, suite)
evaluate_versions(VersionIndex(), tracks, works, suite)
```

## Not here yet

- **One scoreboard across detectors.** A single command that runs a
  candidate against the fingerprint matchers, version ID, the spoof stage
  and the synthetic-song stage, on one track and then on a set.
- **A measure of audibility.** "Sounds right" is judged by ear. A
  distortion number would let a search trade audibility against evasion.
- **Search.** Sweeping a chain's parameters to find the smallest change
  that defeats a detector.
- **Time-varying and additive steps:** pitch drift, mixing in another
  signal, parametric EQ, per-step wet/dry.
