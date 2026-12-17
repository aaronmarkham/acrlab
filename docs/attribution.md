# Sample detection and attribution

Identification asks whether a track is a known recording. This asks a
different question: **which stretches of a track come from which
recordings, how often, and what share of the track is that?** A two-second
vocal hit dropped into a new song. A four-bar loop used thirty times.

The use is allocation as much as enforcement. A track can be free to
contain samples, provided each use is found and credited accurately.

```bash
acrlab attribute song.flac --catalog path/to/recordings
acrlab attribute song.flac --catalog path/to/recordings --json
acrlab attribute --benchmark
```

## What it reports

```
example.flac: 0:30.00 long, 33.0% attributed to 2 recording(s)

in track             source                    in source             strength
0:04.10 - 0:05.94    01-anchors-aweigh         0:10.10 - 0:11.94           8%
0:11.79 - 0:12.99    01-anchors-aweigh         0:10.80 - 0:12.00          11%
0:18.06 - 0:19.92    01-anchors-aweigh         0:10.06 - 0:11.92           5%
0:23.12 - 0:28.11    05-drunken-sailor         0:03.12 - 0:08.11           8%

source                      seconds   share  uses  strength
05-drunken-sailor               5.0   16.6%     1        8%
01-anchors-aweigh               4.9   16.3%     3        8%

loop: 01-anchors-aweigh 0:10.06 - 0:12.00 used 3 times, at 0:04.10, 0:11.79, 0:18.06

allocation by time: 01-anchors-aweigh 16.3%, 05-drunken-sailor 16.6%, unattributed 67.0%
```

That track had a 2-second clip planted at 4, 11 and 18 seconds and a
6-second clip at 23 seconds, each as loud as the host recording. The
second use is found 0.8 s late and the long clip is cut a second short:
the host was loud there. True coverage was 40%; 33% was reported.

- **Segment:** one use, with timecodes in the track and in the source.
- **Loop:** the same stretch of a source used more than once.
- **Strength:** how much of the source's own evidence survives in the
  mix, from 0 to 1. It falls as the sample gets quieter or more
  processed. It is a confidence signal, not a loudness measurement.
- **Unattributed:** everything no catalog recording accounts for.

## Allocation is a rule, not a constant

The report is evidence. Turning it into shares is a separate step:

| rule | what it does | where it misleads |
|---|---|---|
| `time` | share of the track's duration; overlapping samples split the shared time | a quiet background loop counts like a lead vocal |
| `uses` | each use counts once, however long | one long lift counts like one short hit |

They disagree by design, and which is right is a licensing decision.
`ALLOCATION_RULES` is a dictionary; add your own.

There is deliberately no prominence-weighted rule. `strength` moves with
prominence but is far from proportional to it, and a number that looks
like a fair share should not be built on it.

## How it works

1. **Every alignment, not the best one.** `FingerprintIndex.alignments`
   returns each run of matching hashes that agree on (recording, time
   offset), with the stretch of the track the run covers. `query` keeps
   only the strongest per recording, which hides repeated uses.
2. **A floor measured on the catalog.** Catalog recordings are run through
   the same procedure against every recording but themselves. Each one's
   strongest stray match is noted, and the floor is the 95th percentile of
   those plus a margin (`--floor-quantile`).
3. **A floor raised by the track.** A track that resembles one catalog
   recording, same ensemble, same key and tempo, throws far more stray
   matches at it than any catalog pair predicted. Stray matches are mostly
   two hashes, fewer three, fewer four, falling by a steady factor (about
   a quarter per step where it could be measured). For each recording the
   track matches weakly ten times or more, that factor and the count give
   the strongest stray to expect, and the floor for that recording is
   raised to it. The report lists these in `raised_floors`.
4. **Two thresholds.** A run must beat the floor to start a segment.
   Weaker runs at the same offset then extend it, which recovers edges
   and stretches where other material covers the sample.
5. **Echoes removed.** A stretch that comes from a recording also lines
   up weakly with that recording's other verses. Those are dropped.
6. **A second look.** Each segment's own audio is queried alone and must
   still line up, or the segment is discarded.

### Related recordings

Real catalogs contain recordings that share audio: alternate versions,
two cuts from one session. A pair is listed in `SampleFinder.related`
only when its match is far outside the stray level, three times (median
+ margin), and such pairs take no part in setting the floor. The command
line prints each pair with its evidence so it can be checked.

## How well it works

`acrlab attribute --benchmark` plants clips at known places and scores
what comes back. One factor changes per row from the baseline.

### On the ten bundled recordings

Each in turn the host with the other nine as the catalog; 90 planted
samples per row.

| condition | found | onset error | IoU | false / min | share error |
|---|---|---|---|---|---|
| baseline: 2 s, 6 dB under the host, unedited | 56% | 0.05 s | 0.86 | 0.00 | 10.1 pts |
| 1 s long | 37% | 0.12 s | 0.79 | 0.00 | 6.9 pts |
| 4 s long | 68% | 0.12 s | 0.86 | 0.07 | 14.9 pts |
| 8 s long | 77% | 0.16 s | 0.85 | 0.00 | 21.5 pts |
| as loud as the host | 91% | 0.09 s | 0.87 | 0.00 | 4.0 pts |
| 12 dB under the host | 26% | 0.10 s | 0.82 | 0.00 | 15.3 pts |
| low-pass 3 kHz + reverb | 39% | 0.20 s | 0.77 | 0.00 | 13.4 pts |
| MP3 64k | 70% | 0.11 s | 0.83 | 0.00 | 7.4 pts |
| pitch +1 semitone | 0% | - | - | 0.00 | 19.9 pts |
| speed +5% | 0% | - | - | 0.00 | 19.0 pts |
| looped: one 2 s excerpt, three times | 62% | 0.06 s | 0.83 | 0.00 | 9.3 pts |
| nothing planted | - | - | - | 0.00 | 0.0 pts |

`found`: planted samples located (a reported segment for the right
recording covering at least half). `onset error`: median, for located
samples. `share error`: mean gap between reported and true attributed
share of the track, in percentage points.

**These ten recordings are too few and too alike to stand on their own.**
They are public-domain band and choral pieces, 30 seconds each, and the
method was developed on them.

### On a larger, more varied catalog (earlier version)

In review, an earlier version of this code was run on 40 permissively
licensed FMA-small tracks of mixed genres (288 planted samples per row).
That version set the floor at the median with no per-track adjustment:

| condition | found | false / min |
|---|---|---|
| baseline: 2 s, 6 dB under the host | 44% | 0.13 |
| as loud as the host | 87% | 0.13 |
| 12 dB under the host | 16% | 0.15 |
| 1 s long | 32% | 0.21 |
| pitch +1 semitone | <1% | 0.23 |
| nothing planted | - | 0.19 |

So on varied music recall was about 20 points lower than on the bundled
set, and it did report false segments: roughly one every five minutes
with nothing planted. The 95th-percentile floor and the per-track floor
were added in response. They remove the false segments on the bundled
set without costing recall there. **They have not been run on the FMA
set**, so whether they fix it, and what they cost in recall on varied
music, is not known.

### Reading it

- **What it finds, it places well.** Onsets within about 0.15 s.
- **It misses a lot.** Roughly half of 2-second samples at -6 dB, most at
  -12 dB, and most 1-second hits. The share error is almost all
  under-reporting: what is missed is counted as unattributed.
- **Pitched or re-timed samples are invisible.** Landmark hashes do not
  survive either edit, and that is how samples are usually used.
- **False segments are a function of the catalog.** None on ten similar
  recordings; one every five minutes on forty varied ones before the
  floor changes.

### How far to trust these numbers

- A planted clip is a clean excerpt added on top of unrelated audio. A
  real sample is chopped, processed and mixed into a production. Treat
  the tables as an upper bound.
- Every setting here was chosen while looking at the bundled recordings:
  the gap between pooled runs, the second look, and the per-track floor,
  whose fall-off model comes from two of those ten. The bundled table
  uses placements not looked at before the code was frozen, but the
  recordings are the same.
- Neither floor is a calibrated false-positive rate.
- Before the workspace change, calibration went wrong on any catalog longer
  than `null_seconds` whose recordings did not divide it exactly (200 FMA
  clips of 29.977 s, for one). The leftover fraction of a second was spent
  on near-empty crops that score zero, the floor fell to 1, and dozens of
  pairs were listed as related. Calibration now stops when less than 5 s of
  budget is left. The benchmark tables here used ten and forty recordings,
  which are under the budget, so they are not affected.

### A correction

An earlier version of this page and of the pull request said two bundled
recordings, "Die Stem van Suid-Afrika" and "Nkosi Sikelel' iAfrika",
share audio. That was not established. Their best match is five or six
hashes, which the larger run showed is within the stray level. What is
true is that each throws four to five times as many weak matches at the
other as other pairs do, which is what the per-track floor now handles.

### What was tried and not adopted

A denser fingerprint (smaller peak neighbourhood, more pairs per peak)
raised recall to about 90% at -6 dB and brought 3 to 5 false segments a
minute. That was before the per-track floor existed, so it is worth
trying again.

## Limits

- Only the landmark index is supported. A matcher that returns one best
  match per recording cannot separate repeated uses or place edges, and
  `SampleFinder` refuses it. Finding pitched samples needs a trained
  matcher with an `alignments` method of its own.
- A re-sung or replayed part shares no audio with the source. That is a
  version-ID or voice-likeness question and is not reported here.
- Exact duplicates in the catalog are not merged; both will be credited.
- A false positive here moves money, not just a flag. Use `strength` and
  the score to decide what goes to a person.

## From Python

```python
from acrlab import FingerprintIndex
from acrlab.attribute import SampleFinder, allocate

finder = SampleFinder(FingerprintIndex(), catalog)     # catalog: {name: Audio}
report = finder.report(track)
report.segments, report.loops, report.references
allocate(report, "time")
report.to_dict()                                       # what --json prints
```
