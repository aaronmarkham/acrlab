"""The local attribution page: what gets built, and the server that plays it."""
import json
import threading
import urllib.request

import pytest

from acrlab import cli
from acrlab.demosite import build_site, display_name, make_server, usable_edits
from acrlab.playback import write_wav
from acrlab.synth import make_track


@pytest.fixture(scope="module")
def recordings():
    return {f"{i:02d}-track-{name}": make_track(40 + i, duration_s=30.0)
            for i, name in enumerate(["song", "hook", "passage", "other", "another"])}


@pytest.fixture(scope="module")
def site(recordings, tmp_path_factory):
    out = tmp_path_factory.mktemp("site")
    lines = []
    index = build_site(out, recordings, levels=(-12, 0),
                       edits=[("clean", "Unedited", None), ("pitch", "Pitch +1 st", "pitch=1")],
                       progress=lines.append)
    return out, index, json.loads((out / "data.json").read_text()), lines


def test_one_case_per_setting_plus_the_empty_track(site):
    out, index, data, lines = site
    assert set(data["cases"]) == {"off", "clean_12", "clean_0", "pitch_12", "pitch_0"}
    assert len(lines) == 5
    assert data["levels"] == [-12, 0]
    assert (data["host"], data["hook"], data["passage"]) == (
        "00-track-song", "01-track-hook", "02-track-passage")
    for case in data["cases"].values():
        assert (out / case["audio"]).stat().st_size > 1000
        assert len(case["peaks"]) == 240 and case["duration"] == 30.0
    assert data["sources"]["00-track-song"]["audio"] is None
    assert (out / data["sources"]["01-track-hook"]["audio"]).is_file()


def test_reports_are_the_attribution_codes_own(site):
    _, _, data, _ = site
    off, loud = data["cases"]["off"], data["cases"]["clean_0"]
    assert off["planted"] == [] and off["found"] == [] and off["nFalse"] == 0
    assert loud["nPlanted"] == 4 and loud["nLocated"] >= 3 and loud["nFalse"] == 0
    assert [p["start"] for p in loud["planted"]] == [4.0, 11.0, 18.0, 23.0]
    assert loud["trueAttributed"] == pytest.approx(0.4)
    assert set(loud["allocation"]) == {"time", "uses"}
    assert all(f["correct"] for f in loud["found"])
    # A landmark fingerprint does not survive a pitch shift; the page must show that, not hide it.
    assert data["cases"]["pitch_0"]["nLocated"] == 0


def test_page_carries_its_data_inline(site):
    _, index, data, _ = site
    html = index.read_text()
    assert "/*DATA*/" not in html
    assert '"clean_0"' in html and "const DATA = {" in html
    assert "http://" not in html and "https://" not in html      # nothing fetched from elsewhere


def test_build_rejects_what_it_cannot_lay_out(recordings, tmp_path):
    with pytest.raises(ValueError, match="at least three"):
        build_site(tmp_path, dict(list(recordings.items())[:2]))
    with pytest.raises(ValueError, match="not one of"):
        build_site(tmp_path, recordings, host="missing")
    with pytest.raises(ValueError, match="different"):
        build_site(tmp_path, recordings, hook="00-track-song")
    short = dict(recordings, **{"00-track-song": make_track(1, duration_s=12.0)})
    with pytest.raises(ValueError, match="needs 30 s"):
        build_site(tmp_path, short)


def test_names_and_edits():
    assert display_name("01-anchors-aweigh") == "Anchors Aweigh"
    assert display_name("sub/dir/my_song.flac") == "My Song"
    kept = usable_edits([("clean", "Unedited", None), ("bad", "Bad", "mp3=64k,nosuchstep=1")])
    assert [e[0] for e in kept] == ["clean"]


def test_server_answers_byte_ranges(site):
    out, _, data, _ = site
    server = make_server(out, 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{server.server_address[1]}/"
        name = data["cases"]["off"]["audio"]
        whole = (out / name).read_bytes()

        def get(headers):
            with urllib.request.urlopen(urllib.request.Request(base + name, headers=headers)) as r:
                return r.status, r.headers, r.read()

        status, headers, body = get({})
        assert status == 200 and body == whole and headers["Accept-Ranges"] == "bytes"
        status, headers, body = get({"Range": "bytes=100-199"})
        assert status == 206 and body == whole[100:200]
        assert headers["Content-Range"] == f"bytes 100-199/{len(whole)}"
        status, _, body = get({"Range": "bytes=-50"})
        assert status == 206 and body == whole[-50:]
        status, _, body = get({"Range": f"bytes={len(whole) - 10}-"})
        assert status == 206 and body == whole[-10:]
        with pytest.raises(urllib.error.HTTPError) as err:
            get({"Range": f"bytes={len(whole) + 5}-"})
        assert err.value.code == 416
        with urllib.request.urlopen(base) as r:
            assert b"Sample attribution" in r.read()
    finally:
        server.shutdown()
        server.server_close()


def test_cli_builds_from_a_folder(recordings, tmp_path, capsys):
    folder = tmp_path / "catalog"
    folder.mkdir()
    for name, audio in recordings.items():
        write_wav(folder / f"{name}.wav", audio)
    out = tmp_path / "out"
    cli.main(["demo-site", "--catalog", str(folder), "--out", str(out), "--quick",
              "--host", "00-track-song.wav"])
    data = json.loads((out / "data.json").read_text())
    assert data["levels"] == [-6, 0] and data["host"] == "00-track-song.wav"
    assert data["sources"]["00-track-song.wav"]["name"] == "Track Song"
    assert "wrote" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        cli.main(["demo-site", "--out", str(tmp_path / "empty"), "--no-build", "--serve"])
