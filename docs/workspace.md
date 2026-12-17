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

## Building a test track

The panel at the bottom of the page makes a track with samples at places
you choose, then scores what the tool finds against what you put in.

1. Open the file the samples go into and press **Use this file as the song**.
2. Open another file. Drag across its waveform to mark a region (or press
   **Mark 2 s at the playhead**), listen to it, and press **Add as sample**.
3. In the sample's row set where it goes in the song, its level against the
   song in dB, and an edit: any chain from `acrlab recipe steps`, such as
   `pitch=1` or `lowpass=3000,reverb=0.3`. Saved recipes are offered as you
   type. **Duplicate** places the same sample again; **Playhead** takes the
   position from the song's playhead when the song is open.
4. Press **Build and analyze**.

The built track opens with an "Added" row above the "Found" rows. A dashed
block is a sample that was not located. The summary reads like the
benchmark: located, false reports, share attributed against share added. A
sample counts as located when a found segment of the right source covers
at least half of it, the same rule as `acrlab attribute --benchmark`.

Things to know:

- When the song is in the catalog it is left out of the comparison, so
  only the samples can be reported. Sample sources stay in.
- A sample taken from a file that is not in the catalog cannot be found.
  That is allowed, and the page says so.
- The last ten built tracks are kept, as "Test N: song" at the top of the
  library, until the server stops.

**Layouts.** Name a layout and press Save to write it as JSON in
`./layouts` (or `--layouts DIR`, or `ACRLAB_LAYOUT_DIR`). Load it later,
pick a different song, and run the same samples on it. A layout refers to
files by their path under the data folder, so it loads in any workspace
opened on the same folder; files it cannot find are left out and named.
A layout that uses an opened, uploaded or built file is not saved: those
files are temporary, so the layout could not be run again. You can still
build with them.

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
- The builder runs one layout at a time. Sweeping a level or an edit over
  many songs is `acrlab attribute --benchmark`, or #20.

## Access

The server listens on 127.0.0.1 only. It refuses requests whose Host
header is not this machine, and uploads without a header that a page on
another site cannot send. The API and the audio are also refused to any
request a browser marks as coming from another site. Files are reached by an id looked up in the
list of files it found at startup, never by building a path from the
request.
