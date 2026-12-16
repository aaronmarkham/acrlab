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
2. **A measured floor.** Catalog recordings are run through the same
   procedure against every recording but themselves. The floor is the
   median of their strongest stray match, plus a margin.
3. **Two thresholds.** A run must beat the floor to start a segment.
   Weaker runs at the same offset then extend it, which recovers edges
   and stretches where other material covers the sample.
4. **Echoes removed.** A stretch that comes from a recording also lines
   up weakly with that recording's other verses. Those are dropped.
5. **A second look.** Each segment's own audio is queried alone and must
   still line up, or the segment is discarded.

### Related recordings

Real catalogs contain recordings that share audio: alternate versions,
two cuts from one session. `SampleFinder.related` lists pairs that match
each other above the floor, and the command line prints them. In the ten
bundled recordings it found one such pair, and that pair had been setting
the floor for everything until the floor was changed from the maximum to
the median.

## How well it works

`acrlab attribute --benchmark` plants clips at known places and scores
what comes back. Nine bundled recordings, each in turn the host with the
rest as the catalog; 81 planted samples per row. One factor changes per
row from the baseline.

| condition | found | onset error | IoU | false / min | share error |
|---|---|---|---|---|---|
| baseline: 2 s, 6 dB under the host, unedited | 65% | 0.16 s | 0.83 | 0.00 | 8.5 pts |
| 1 s long | 44% | 0.07 s | 0.79 | 0.00 | 6.1 pts |
| 4 s long | 69% | 0.15 s | 0.85 | 0.00 | 14.3 pts |
| 8 s long | 70% | 0.16 s | 0.87 | 0.00 | 22.2 pts |
| as loud as the host | 90% | 0.06 s | 0.87 | 0.00 | 3.8 pts |
| 12 dB under the host | 28% | 0.12 s | 0.82 | 0.00 | 14.7 pts |
| low-pass 3 kHz + reverb | 48% | 0.13 s | 0.81 | 0.00 | 11.7 pts |
| MP3 64k | 65% | 0.11 s | 0.84 | 0.00 | 8.2 pts |
| pitch +1 semitone | 0% | - | - | 0.00 | 19.9 pts |
| speed +5% | 0% | - | - | 0.07 | 18.9 pts |
| looped: one 2 s excerpt, three times | 63% | 0.09 s | 0.86 | 0.00 | 8.2 pts |
| nothing planted | - | - | - | 0.00 | 0.0 pts |

`found`: planted samples located (a reported segment for the right
recording covering at least half). `onset error`: median, for located
samples. `share error`: mean gap between reported and true attributed
share of the track, in percentage points.

Reading it:

- **What it finds, it places well.** Onsets within about 0.15 s, and no
  false segments in about 40 minutes of audio with nothing planted in it.
- **It misses a lot.** A third of 2-second samples at -6 dB, most at
  -12 dB, and over half of 1-second hits. The share error is almost all
  under-reporting: what is missed is counted as unattributed.
- **Pitched or re-timed samples are invisible.** Landmark hashes do not
  survive either edit, and that is how samples are usually used.
- **Long samples are not easier.** Under other material the matching
  hashes come in scraps more than a second apart, and no scrap clears the
  floor alone.

### How far to trust these numbers

- A planted clip is a clean excerpt added on top of unrelated audio. A
  real sample is chopped, processed and mixed into a production. Treat
  the table as an upper bound.
- Nine public-domain recordings of similar style, 30 seconds each.
- The settings (gap between pooled runs, the second look) were chosen
  while looking at benchmark results with other random placements. The
  table above is from placements not used for that, and agrees with
  them, but the recordings are the same.
- The floor is a loose bound, not a calibrated false-positive rate.

### What was tried and not adopted

A denser fingerprint (smaller peak neighbourhood, more pairs per peak)
raised recall to about 90% at -6 dB, and brought 3 to 5 false segments a
minute: recordings of similar instrumentation line up by coincidence at
many offsets, and a fixed floor does not hold. It needs a floor that
adapts to the track being examined before it is usable.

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
