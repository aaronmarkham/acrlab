# acrlab

A small lab for audio content recognition in a trust and safety setting:
a working fingerprint matcher, a harness that measures how any detector
holds up under evasion-style edits, adapters for model-backed detectors,
sample attribution with timecodes and shares, and two local web pages for
working with all of it by ear.

| To do this | Use |
|---|---|
| See the matcher and the robustness table work | `acrlab demo` |
| Measure a matcher on real audio | `acrlab eval-fp`, `eval-dataset`, `eval-fma` |
| Hear an edit, stack edits, save one as a recipe | `acrlab audition`, `acrlab recipe` |
| Score one edit against every detector | `acrlab bench` |
| Find covers and re-recordings | `acrlab eval-versions` |
| Find which parts of a track come from which recordings | `acrlab attribute` |
| Browse your audio and run attribution in a browser | `acrlab workspace` |
| Show attribution working and failing on one screen | `acrlab demo-site` |

## Install and run

```bash
pip install -e ".[dev]"
pytest
acrlab demo                              # synthetic audio, no data needed
acrlab eval-fp refs/ distractors/        # separate real-audio directories
acrlab eval-dataset --tracks 5           # split ACRLAB_DATA_DIR automatically
acrlab audition                          # hear a synthetic before/after example
acrlab audition song.mp3 --effect "pitch +1 st"
acrlab bench song.flac --chain speed=1.25              # one edit against every detector
acrlab attribute song.flac --catalog path/to/recordings
acrlab workspace --data path/to/audio    # browse and analyze in a browser, on this machine
acrlab demo-site --serve                 # one-screen attribution demo from the bundled clips
```

The codec rows need `ffmpeg` with libmp3lame and libopus on the PATH; they
are left out of the table when it is missing.

## What the demo shows

Output of `acrlab demo` (20 synthetic reference tracks, 20 distractors,
5-second queries):

```text
AUDIO FINGERPRINT ROBUSTNESS
Matcher: landmark · 20 references · 20 distractors · 5s queries

Degradation               Top-1 match        EER ↓  Recall @ 1% FPR ↑  Result
─────────────────────────────────────────────────────────────────────────────
Clean                     100% ██████████       0%               100%  ● strong
Noise · 10 dB             100% ██████████       0%               100%  ● strong
Noise · 0 dB              100% ██████████       0%               100%  ● strong
Low-pass · 2 kHz          100% ██████████       0%               100%  ● strong
Hard clipping · 30% peak  100% ██████████       0%               100%  ● strong
MP3 · 32 kbps             100% ██████████       0%               100%  ● strong
Opus · 16 kbps            100% ██████████       0%               100%  ● strong
Speed · +2%               100% ██████████       5%                85%  ● strong
Speed · +5%                 5% ▌               49%                 0%  ● broken
Speed · +10%                8% ▊               49%                 0%  ● broken
Tempo · +5%               100% ██████████       6%                85%  ● strong
Tempo · +10%               80% ████████        30%                35%  ● degraded
Pitch · +0.5 semitone      57% █████▊          34%                32%  ● degraded
Pitch · +1 semitone         8% ▊               45%                 5%  ● broken

Summary: 9 strong · 2 degraded · 3 broken
Weakest transformation: Speed · +5%
```

A strong row has at least 80% top-1 accuracy and recall with no more than 10%
EER. A degraded row has at least 40% top-1 accuracy, 25% recall, and no more
than 35% EER. Rows below those thresholds are broken. Interactive terminals
color these labels; redirected output remains plain. Use
`acrlab demo --format markdown` to recover the original copyable Markdown
table.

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

## Trained neural fingerprint

`acrlab.neural` wraps LAION's
[neural audio fingerprint](https://huggingface.co/laion/neural-audio-fingerprint)
(Apache-2.0): a transformer that maps each 1-second window of 16 kHz audio to
a 128-d unit vector, trained contrastively to survive re-encoding, filtering,
reverb, mixing and speed changes of up to 3%. The architecture is vendored in
`_laion_model.py`. The 321 MB weights download once from a pinned revision into
`~/.cache/acrlab` (or `ACRLAB_MODEL_DIR`). Every load, of the default copy or an
explicit path, is checked against the published SHA-256; `verify=False` is the
deliberate opt-out for a different checkpoint.

```bash
pip install -e ".[neural]"
acrlab demo --matcher neural
```

```python
from acrlab.neural import laion_index
index = laion_index()   # EmbeddingIndex: 1 s windows, 0.25 s reference hop, 0.5 s query hop
```

### At catalog scale

1,000 FMA-small training tracks are indexed. 300 tracks from the test and
validation splits (artist-disjoint from training) are the unindexed
distractors. Only tracks whose licence is CC BY, CC BY-SA (copyleft, but no
NC/ND terms), CC0 or public domain are used: `--permissive-only` keeps 1,374 of
FMA-small's 8,000 (1,035 training, 243 validation, 96 test) against an explicit
allow-list in `fma.py`, and prints every licence string it kept or dropped.
Every column decodes at 16 kHz, so each row is the same signal for all three
matchers. Each track gives two 5-second queries: 2,000 positives and 600
negatives per row. Cells are top-1 / recall at 1% FPR.

```bash
for m in landmark spectral neural; do
  acrlab eval-fma --permissive-only --limit 1000 --distractors 300 \
    --distractor-split heldout --seed 0 --sample-rate 16000 \
    --matcher $m --format markdown
done
```

| degradation | landmark | spectral (untrained) | neural (LAION) |
|---|---:|---:|---:|
| clean | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
| noise 10 dB | 0.99 / 0.99 | 0.98 / 0.97 | **1.00 / 1.00** |
| noise 0 dB | 0.97 / 0.93 | 0.62 / 0.46 | **1.00 / 1.00** |
| low-pass 2 kHz | **1.00 / 1.00** | 0.36 / 0.28 | 0.99 / 0.99 |
| hard clipping, 30% peak | 0.99 / 0.99 | 0.99 / 0.99 | **0.99 / 1.00** |
| MP3 32 kbps | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
| Opus 16 kbps | 0.99 / 1.00 | **1.00 / 1.00** | **1.00 / 1.00** |
| speed +2% | 0.75 / 0.38 | **1.00 / 1.00** | **1.00 / 1.00** |
| speed +5% | 0.02 / 0.01 | 1.00 / 0.98 | **1.00 / 1.00** |
| speed +10% | 0.01 / 0.01 | **0.94 / 0.44** | 0.79 / 0.57 |
| tempo +5% | 0.98 / 0.85 | **1.00 / 1.00** | **1.00 / 1.00** |
| tempo +10% | 0.77 / 0.22 | 1.00 / 0.75 | **1.00 / 1.00** |
| pitch +0.5 semitone | 0.29 / 0.08 | **1.00 / 1.00** | **1.00 / 1.00** |
| pitch +1 semitone | 0.08 / 0.02 | **1.00 / 0.99** | 0.97 / 0.94 |

Three things show up that the 20-track synthetic demo hides:

- **The untrained spectral embedding loses specificity at scale.** It matched
  the neural model on small catalogs. At 1,000 tracks it falls to 0.62 top-1
  under 0 dB noise and 0.36 under a 2 kHz low-pass, because coarse band
  energies of different songs start to look alike. The neural model holds 1.00
  and 0.99 on those rows.
- **The trained model fixes the landmark matcher's failures** under speed,
  tempo and pitch change, and stays at or above 0.97 top-1 on every row except
  speed +10%.
- **Speed +10% is outside its training range** (±3%), and that is its weakest
  row: 0.79 top-1, 0.57 recall. The spectral baseline does better there on
  top-1 (0.94) but worse on recall (0.44).

The decode rate matters for these comparisons. An earlier version of this
table ran landmark and spectral at 8 kHz and the neural model at 16 kHz.
Noise and low-pass rows are not the same signal at different rates: at 8 kHz
spectral scored 0.19 under 0 dB noise and 0.27 under the low-pass. All three
columns above use one 16 kHz decode.

Cost on CPU (32-core aarch64, no GPU): the neural run took 106 minutes, against
30 minutes each for landmark and spectral at 16 kHz, every run including
decoding all 1,300 tracks. The model is an 80M-parameter transformer applied to every 1-second
window; a GPU or a smaller query budget is the way to go larger.

## Evaluating any detector

`evaluate_detector` takes anything that maps audio to a score:

```python
from acrlab.evaluate import evaluate_detector, format_table, stage_scorer

rows = evaluate_detector(stage_scorer(my_stage), positives, negatives)
print(format_table(rows))
```

Positives and negatives are both degraded, so the table also catches a
detector that starts flagging legitimate audio once it has been re-encoded.

## Included real-audio test material

The repository includes ten public-domain music recordings in
`data/quick_samples`. These are real performances, not synthesized test tones.
Each file is a 30-second, mono, 16 kHz FLAC excerpt. `data/current` points to
this set so commands can use a stable path when larger datasets are added.
[`data/quick_samples/SOURCES.json`](data/quick_samples/SOURCES.json) records the
Wikimedia Commons source page, original audio URL, credit, public-domain status,
and excerpt position for every file.

Set the dataset location from the repository root:

```bash
export ACRLAB_DATA_DIR="$(pwd)/data/current"
```

`eval-dataset` recursively discovers audio, deterministically shuffles it, and
uses the requested number of files as references plus the same number as
unindexed distractors. With ten included recordings, `--tracks 5` uses the
whole sample set:

```bash
acrlab eval-dataset --tracks 5
acrlab eval-dataset --tracks 5 --matcher spectral
acrlab eval-dataset --tracks 5 --seed 7 --format markdown
```

Pass `--data-dir data/current` instead of setting the environment variable, or
point either option at another audio collection. The split is reproducible for
the same directory, seed, and track count. Unreadable files are reported and
skipped. The larger FMA download remains outside Git; when available,
`data/current` can be repointed to its extracted audio directory.

To hear a real recording before and after a degradation, pass a sample path to
`audition`:

```bash
acrlab audition data/current/01-anchors-aweigh.flac \
  --effect "hard clipping 30% peak"
acrlab audition data/current/08-o-tannenbaum.flac \
  --effect "pitch +1 st" --start 5 --duration 8
```

`acrlab demo` and `acrlab audition` without an audio path continue to use
synthetic audio.

## FMA-small evaluation

Download the official FMA-small audio and metadata archives with the setup
script. It resumes partial downloads, checks the published SHA-1 digests, and
uses `bsdtar` or 7-Zip because some standard `unzip` versions cannot read the
archives. Without either, Python's `zipfile` reads them too:
`python -c "import zipfile; zipfile.ZipFile('data/fma/fma_small.zip').extractall('data/fma')"`.

```bash
python scripts/download_fma.py --data-dir data/fma
export ACRLAB_FMA_DIR="$(pwd)/data/fma"
```

Evaluate the official artist-separated splits. Training tracks become indexed
references, test tracks become unindexed distractors, and validation tracks are
left out:

```bash
acrlab eval-fma --limit 20
acrlab eval-fma --limit 20 --matcher spectral
acrlab eval-fma --limit 20 --seed 7 --format markdown
```

`--limit` is the number of indexed training tracks; `--distractors` (default:
the same number) sets the unindexed ones, drawn from `test` or, with
`--distractor-split heldout`, from test plus validation. `--permissive-only`
keeps only tracks whose FMA licence is on the allow-list (CC BY, CC BY-SA, CC0,
public domain) and lists the licences it kept and dropped. Every matcher
decodes at 16 kHz by default (`--sample-rate` overrides), so a degradation is
the same signal whichever matcher sees it. `--seed` deterministically
shuffles each official split before applying that limit, so small runs sample
across the catalog instead of taking the lowest track IDs. Decoded audio is
cached per rate, under `data/fma/cache/decoded-16000hz` by default, making
repeated runs faster. Use `--cache-dir` to put the cache elsewhere. Missing,
truncated, or undecodable tracks are reported and skipped; the loader continues
until it has the requested number or exhausts the split. FMA archives, extracted
audio, and cache files stay outside Git.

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

## Stacking transformations

Presets test one edit at a time. A chain stacks them, and a recipe saves
a chain by name:

```bash
acrlab audition track.flac --chain pitch=0.5,tempo=1.03   # listen, then tinker at the prompt
acrlab recipe save pitch-nudge pitch=0.5,tempo=1.03
acrlab eval-fma --limit 1000 --recipe pitch-nudge          # clean vs the candidate, at scale
```

At the audition prompt, `c` replaces the chain, `+` adds steps, `-` drops
the last one and `w` saves a recipe. `acrlab recipe steps` lists the
twelve available steps. See
[docs/chains-and-recipes.md](docs/chains-and-recipes.md).

`acrlab bench` then scores a candidate against every detector at once:

```bash
acrlab bench track.flac --chain speed=1.25       # one track: clean vs after, per detector
acrlab bench --set path/to/tracks --recipe pitch-nudge
```

A matcher counts as detecting the track only when it ranks the original
first and above a floor set by unrelated audio. See
[docs/bench.md](docs/bench.md).

## Samples and attribution

`acrlab attribute` asks which stretches of a track come from which
catalog recordings, how often, and what share of the track that is:

```bash
acrlab attribute song.flac --catalog path/to/recordings
acrlab attribute --benchmark      # plant samples at known places and score what is found
```

It reports each use with timecodes in the track and in the source,
repeated uses as loops, and shares under a chosen allocation rule. On a
planted-sample benchmark it places what it finds within about 0.15 s, but
it finds only about half of 2-second samples mixed 6 dB under another
recording (56% on the ten bundled recordings, 44% on forty varied tracks
with an earlier version) and none that are pitched or re-timed. It
reported no false segments on the bundled set; the earlier version
reported about one every five minutes on the varied one, and the fix has
not been rerun there. [docs/attribution.md](docs/attribution.md) has the
tables and the limits.

Catalogs of more than about 60 recordings were calibrated wrongly before
the workspace change: the floor fell to 1 and coincidences were reported
as samples. That is fixed; in review the fix gave a floor of 11 on 200
FMA-small clips, above both false segments seen there.

## In the browser

Two local pages, both served on 127.0.0.1 only.

```bash
acrlab workspace --data path/to/audio            # your audio, analyzed live
acrlab workspace mix.wav --data path/to/audio    # also open a file from elsewhere
acrlab demo-site --serve                         # a fixed demo, built from the bundled clips
```

| | `workspace` | `demo-site` |
|---|---|---|
| Audio | any folder, plus any file you open | the bundled clips, or `--catalog` |
| Results | run when you pick a file | built ahead for a grid of settings |
| Shows | library with search, per-source timeline, shares, test-track builder | added vs reported, level and edit controls, shares |
| Use it to | look at real tracks | see where the method works and where it fails |

In the workspace the catalog is the first `--limit` files (200 by
default), held in memory; 200 FMA-small MP3s were ready in about half a
minute. With an FMA `tracks.csv` in or beside the folder, files show
artist, title and genre. The same page builds test tracks: mark a region
in one file, place it in another at a level and with an edit of your
choosing, and see whether it is found. Layouts save as JSON and can be
re-run on other songs.

See [docs/workspace.md](docs/workspace.md) and
[docs/demo-site.md](docs/demo-site.md).

## Layout

| module | role |
|---|---|
| `fingerprint.py` | Wang-style landmark hashing with an in-memory inverted index |
| `embedding.py` | segment embeddings, nearest-neighbour search, offset voting |
| `neural.py`, `_laion_model.py` | trained LAION fingerprint as an `EmbeddingIndex` embedder |
| `versionid.py` | chroma baseline, track-level index and evaluation for covers and re-recordings |
| `windowed.py`, `spoof.py`, `labeled.py` | track-level scoring from clip models, the spoof stage, labelled evaluation |
| `fma.py` | FMA-small metadata, official splits, decoding, and cache |
| `degrade.py` | noise, lowpass, clipping, mp3/opus round-trip, speed, tempo, pitch |
| `chain.py`, `recipes/` | stackable transformations as text, and saved recipes |
| `bench.py` | one scoreboard: a transformation against every detector, per track or per set |
| `attribute.py`, `planted.py` | where catalog audio appears in a track, allocation rules, and the planted-sample benchmark |
| `demosite.py`, `web/` | builds and serves the local attribution page |
| `workspace.py` | local page to browse a folder of audio and run attribution on any file |
| `metrics.py` | EER, recall at a fixed false-positive rate, mean average precision |
| `evaluate.py` | robustness harness for fingerprinters and for any scorer |
| `pipeline.py`, `stages.py` | independent stages returning `Finding`s |
| `playback.py` | local WAV export and command-line playback |
| `synth.py` | deterministic music-like test audio, and compositions rendered as covers |
| `data/quick_samples` | included public-domain real-music evaluation clips |

## Stages

| stage | backing project | status |
|---|---|---|
| `FingerprintStage` | this repo | tested |
| `WatermarkStage` | AudioSeal 0.2.1 | verified on clean and generated-watermark audio |
| `SyntheticSongStage` | SONICS SpecTTTra, commit `9156ffa` | verified on real, Suno, and Udio songs |
| `VoiceMatchStage` | SpeechBrain ECAPA 1.1.2 | verified on same- and different-speaker clips |
| `SpoofStage` | W2V2-AASIST (ONNX) | verified against published scores on 1,000 ASVspoof clips; see [docs/spoof-detection.md](docs/spoof-detection.md) |
| `VersionStage` | this repo (chroma 2DFTM baseline) | tested on synthetic covers only; see [docs/version-id.md](docs/version-id.md) |

## Verified model adapters

Install only the model family you need. Model weights download on first use.

```bash
pip install -e ".[watermark]"  # AudioSeal 0.2.x
pip install -e ".[synthetic]"  # pinned SONICS and matched PyTorch family
pip install -e ".[voice]"      # SpeechBrain 1.1.x ECAPA
```

To repeat all three live checks, including model and sample downloads:

```bash
pip install -e ".[watermark,synthetic,voice,adapter-verify]"
python scripts/verify_adapters.py
```

On ARM machines, AudioSeal's bundled `moshi` modules can trigger a native
`torch.compile` build. If the compiler fails, run with
`TORCHDYNAMO_DISABLE=1`; the verification script sets this automatically on
ARM.

Recorded CPU smoke runs used Python 3.12, AudioSeal 0.2.1, SONICS `9156ffa`,
SpeechBrain 1.1.2, Torch 2.11.x, Torchaudio 2.11.x, and Torchvision 0.26.x.
They produced the expected score direction:

| adapter | negative/control score | positive/match score |
|---|---:|---:|
| AudioSeal | clean audio: 0.012 | generated watermark: 0.998 |
| SONICS gamma-5s | real music: 0.016 | Suno: 0.991; Udio: 0.941 |
| ECAPA | different speaker: -0.005 | same speaker: 0.532 |

ECAPA intentionally has no default decision threshold. The 0.532 value is an
example cosine score, not a calibrated operating point; pass a threshold only
after measuring genuine and impostor scores for the target recording domain.

Each adapter was also passed through `evaluate_detector` with the complete
degradation suite. Cells show `EER / recall @ 1% FPR`. This is a two-positive,
two-negative integration smoke test, not a benchmark; it checks API behavior,
score direction, and degradation plumbing before running larger datasets.

| degradation | AudioSeal (n=2+2) | SONICS (n=2+2) | ECAPA (n=2+2) |
|---|---:|---:|---:|
| clean | 0.00 / 1.00 | 0.00 / 1.00 | 0.00 / 1.00 |
| noise 10 dB | 0.00 / 1.00 | 0.50 / 0.50 | 0.00 / 1.00 |
| noise 0 dB | 0.00 / 1.00 | 0.50 / 0.50 | 0.00 / 1.00 |
| low-pass 2 kHz | 0.00 / 1.00 | 0.00 / 1.00 | 0.00 / 1.00 |
| hard clipping, 30% peak | 0.00 / 1.00 | 0.00 / 1.00 | 0.00 / 1.00 |
| MP3 32 kbps | 0.00 / 1.00 | 0.00 / 1.00 | 0.00 / 1.00 |
| Opus 16 kbps | 0.00 / 1.00 | 0.00 / 1.00 | 0.00 / 1.00 |
| speed +2% | 0.50 / 0.50 | 0.00 / 1.00 | 0.00 / 1.00 |
| speed +5% | 0.50 / 0.50 | 0.00 / 1.00 | 0.00 / 1.00 |
| speed +10% | 0.50 / 0.00 | 0.00 / 1.00 | 0.00 / 1.00 |
| tempo +5% | 0.00 / 1.00 | 0.00 / 1.00 | 0.00 / 1.00 |
| tempo +10% | 0.00 / 1.00 | 0.00 / 1.00 | 0.00 / 1.00 |
| pitch +0.5 semitone | 0.00 / 1.00 | 0.00 / 1.00 | 0.00 / 1.00 |
| pitch +1 semitone | 1.00 / 0.00 | 0.50 / 0.00 | 0.00 / 1.00 |

`WatermarkStage` consumes 16 kHz mono audio as batch × channel × samples and
returns AudioSeal's fraction of positively detected frames. The message bits
are meaningful only when the watermark is detected. `SyntheticSongStage`
derives its sample rate and clip length from the checkpoint configuration,
applies sigmoid to the model's `BCEWithLogitsLoss` logits, and uses
`WindowedDetector` to pull the final window back to the audio end and skip
silence. `VoiceMatchStage` returns cosine similarity to each enrolled,
L2-normalized ECAPA embedding and flags nothing until the caller supplies a
domain-calibrated threshold.

## Covers and re-recordings

Fingerprinting matches a recording; version identification matches a
composition. `acrlab eval-versions --matcher all` puts all three matchers
through the standard cover-retrieval protocol on synthetic covers, where
each tune is re-rendered in a new key, at a new tempo, on a new instrument:

| matcher | MAP, clean | MAP, pitch +1 st | MAP, tempo +10% |
|---|---|---|---|
| chroma 2DFTM baseline | 0.94 | 0.93 | 0.94 |
| landmark fingerprint | 0.07 | 0.14 | 0.09 |
| spectral embedding | 0.12 | 0.18 | 0.13 |

Chance is about 0.11. These are synthetic covers, which change far less
than real ones do, and no trained model or real cover dataset has been run
yet. [docs/version-id.md](docs/version-id.md) has the method, the full
table and how to plug in a model.

## Catalog scale

`FingerprintIndex` keeps its postings in three int32 arrays sorted by hash
(12 bytes per stored hash at rest; merging newly added tracks briefly needs
about twice that) and can be written to disk, so a catalog is hashed once:

```python
index.save("catalog.npz")
index = FingerprintIndex.load("catalog.npz")
```

`python benchmarks/bench_index.py --tracks 2000` reports build time, query
time and memory on synthetic tracks.

## Next steps

1. Add an approximate nearest-neighbour backend (FAISS) to `EmbeddingIndex`
   and run the neural matcher on the full permissive FMA set and beyond.
2. Expand the adapter smoke tests into benchmark-sized evaluations on SONICS,
   VoxCeleb, and an AudioSeal-watermarked speech corpus.
3. Add vocal separation before `VoiceMatchStage` and compare full-mix versus
   separated-vocal speaker scores.
4. Run the version-ID baseline on Covers80, then wrap a trained model
   (Discogs-VINet) as a `VersionIndex` embedder and compare.

## Licence

acrlab's own code is licensed under the Apache License 2.0; see
[`LICENSE`](LICENSE). Datasets, model weights and third-party code that acrlab
downloads or wraps keep their own licences (for example the FMA allow-list
above, and the vendored LAION model code noted in `src/acrlab/_laion_model.py`).
