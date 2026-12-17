# The attribution page

`acrlab demo-site` builds a one-screen web page that shows sample
attribution working and failing: a timeline of where samples were added
to a song, what `SampleFinder` reported, audio for both, and each source's
share of the track.

```bash
acrlab demo-site --serve                 # build from the bundled clips, then open http://127.0.0.1:8000/
acrlab demo-site --quick                 # two levels only; a faster build
acrlab demo-site --catalog path/to/recordings --host song.flac --hook a.flac --passage b.flac
acrlab demo-site --no-build --serve      # serve what is already built
```

The page is written to `acrlab-demo-site/` (change it with `--out`). It is
a build product: `index.html`, `data.json` and an `audio/` folder, about
4 MB for the full grid. Do not commit it.

## What the controls do

| Control | Values | Meaning |
|---|---|---|
| Level | off, -12, -9, -6, -3, 0 dB | how loud the added samples are against the song |
| Edit | unedited, pitch +1 semitone, speed +5%, muffled, MP3 64k | what was done to the samples before mixing them in |
| Split | by time, by uses | the allocation rule for the share bars |

Every setting is a finished run. The build plants the same four samples
(a 2-second hook three times, a 6-second passage once) at every level and
edit, runs the attribution code on each track, and stores the reports. The
page picks among them and computes nothing, so what it shows is exactly
what `acrlab attribute` would print for that track.

Moving a control swaps the track and keeps the playhead, so two settings
can be compared by ear. The arrows step through reported segments and
missed samples; each can be played in the song or in the source alone.

A sample counts as located when a reported segment of the right source
covers at least half of it, the same test the benchmark uses. Shorter
matches still appear on the timeline and still earn a share.

## Limits

- One hand-made track per setting. A single result is an example, not a
  rate; `acrlab attribute --benchmark` gives rates over many placements.
- The layout is fixed: a 30-second song, sources at least 12 and 9
  seconds long. Longer songs are cut to their first 30 seconds.
- The bundled clips are found only in a checkout of the repository. Installed
  without one, the default build uses synthetic tracks; pass `--catalog`.
- MP3 audio and the MP3 edit need ffmpeg. Without it the audio is WAV
  (about 27 MB) and the MP3 edit is left out.
- It cannot run attribution on a track you give it from the page. That
  needs a server that runs the code on request, which is the rest of #19.

## Serving

`--serve` listens on 127.0.0.1 only. It answers byte-range requests, which
browsers need to seek in audio and Python's plain `http.server` does not
provide. Opening `index.html` straight from disk also works in most
browsers.
