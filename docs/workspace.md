# The workspace

`acrlab workspace` serves a local web page for your own audio: browse a
folder, pick any file, and see where recordings from that folder appear
in it. Unlike `demo-site`, nothing is precomputed. Each result is
`SampleFinder.report` run on the file when you pick it.

```bash
acrlab workspace --data path/to/audio            # then open http://127.0.0.1:8000/
acrlab workspace mix.wav other.flac --data path/to/audio   # also open files from elsewhere
acrlab workspace --data fma_small --limit 500    # a bigger catalog
acrlab workspace                                  # the bundled clips (repository checkout only)
```

## What is on the page

- **Library.** Every audio file under the folder, searchable by name and
  folder. With an FMA `tracks.csv` in the folder, beside it, or in a
  sibling `fma_metadata` folder, files also show artist, title and genre
  and can be searched by them.
- **Open a file.** Any audio file on your machine. It is copied to a
  temporary folder that is removed when the server stops.
- **Track.** Waveform, playback, and one row per source recording showing
  where it was found. Arrows step through segments; each can be played in
  the track or in its source, and "Open source" switches to that recording.
- **Share of the track.** By time or by number of uses.

## The catalog

The first `--limit` files by path (200 unless you say otherwise; 0 for
all) are decoded and held in memory as the catalog. A track can only be
attributed to those. Files past the limit can still be browsed, played and
analyzed; they are marked "not in catalog".

Loading runs in the background and the page shows progress. In review, 200
FMA-small MP3s were ready in 32 seconds using about 650 MB, and a
30-second upload took 1.6 seconds to analyze. It has not been timed on all
of FMA-small; raise `--limit` in steps.

A file that is in the catalog is not compared with itself. A file that
contains a catalog recording nearly whole is reported as such: a mix built
on one of the catalog's songs shows that song across its length, with the
samples in rows beneath it.

## Limits

- The matcher is the landmark fingerprint, so everything in
  [attribution.md](attribution.md) applies: quiet, pitched and re-timed
  samples are missed, and an empty result does not mean a clean track.
- Results are kept until the server stops. Restart it after changing the
  files in the folder.
- No sample builder yet: you cannot cut a region from one file and place
  it in another from the page. That is the next part of #19.

## Access

The server listens on 127.0.0.1 only. It refuses requests whose Host
header is not this machine, and uploads without a header that a page on
another site cannot send. The API and the audio are also refused to any
request a browser marks as coming from another site. Files are reached by an id looked up in the
list of files it found at startup, never by building a path from the
request.
