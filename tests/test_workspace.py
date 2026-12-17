"""The local workspace: listing files, analyzing them, and the HTTP front."""
import json
import threading
import urllib.error
import urllib.request

import pytest

from acrlab import FingerprintIndex
from acrlab.attribute import SampleFinder
from acrlab.planted import Plant, plant
from acrlab.playback import write_wav
from acrlab.synth import make_track
from acrlab.workspace import Workspace, fma_labels, make_workspace_server, peaks


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    root = tmp_path_factory.mktemp("data")
    (root / "sub").mkdir()
    tracks = {}
    for i in range(6):
        name = f"sub/{i:06d}.wav" if i >= 4 else f"{i:06d}.wav"
        tracks[name] = make_track(60 + i, duration_s=20.0)
        write_wav(root / name, tracks[name])
    (root / "notes.txt").write_text("not audio")
    (root / "broken.wav").write_bytes(b"RIFF not really")
    mix, _ = plant(make_track(99, duration_s=30.0), tracks, [Plant("000001.wav", 5.0, 4.0, 8.0, 6.0)])
    outside = tmp_path_factory.mktemp("elsewhere") / "my mix.wav"
    write_wav(outside, mix)
    return root, outside


@pytest.fixture(scope="module")
def workspace(folder):
    root, outside = folder
    ws = Workspace(root, limit=5, opened=[outside])
    ws.build()
    yield ws
    ws.close()


def test_lists_audio_only_and_builds_a_catalog_from_the_first_files(workspace):
    state = workspace.status()
    assert state["ready"] and state["phase"] == "ready" and state["floor"] > 0
    assert state["files"] == 8                       # six tracks, the broken file, the opened mix
    assert state["catalogSize"] == 4                 # limit 5, one of them unreadable
    assert [s[0] for s in state["skipped"]] == ["broken.wav"]
    page = workspace.library()
    assert page["total"] == 8 and page["items"][0]["id"] == "opened/my mix.wav"
    by_id = {item["id"]: item for item in page["items"]}
    assert by_id["000000.wav"]["inCatalog"] and not by_id["sub/000005.wav"]["inCatalog"]
    assert by_id["sub/000004.wav"]["folder"] == "sub" and by_id["000000.wav"]["duration"] == 20.0
    assert workspace.library("sub 000005")["total"] == 1
    assert workspace.library(offset=6, limit=5)["items"][-1]["id"] == "sub/000005.wav"


def test_analyzes_an_opened_file_against_the_catalog(workspace):
    result = workspace.analyze("opened/my mix.wav")
    assert [s["ref"] for s in result["segments"]] == ["000001.wav"]
    seg = result["segments"][0]
    assert abs(seg["start"] - 8.0) < 0.5 and abs(seg["end"] - 12.0) < 0.5 and abs(seg["refStart"] - 5.0) < 0.5
    assert 0.1 < result["attributed"] < 0.15 and not result["excludedSelf"]
    assert set(result["allocation"]) == {"time", "uses"} and len(result["peaks"]) == 600
    assert result["refs"]["000001.wav"]["inCatalog"]
    assert workspace.analyze("opened/my mix.wav") is result          # kept, not recomputed


def test_a_catalog_file_is_not_matched_against_itself(workspace):
    result = workspace.analyze("000002.wav")
    assert result["excludedSelf"] and result["segments"] == [] and result["attributed"] == 0.0


def test_report_exclude_drops_only_the_named_recordings():
    catalog = {f"c{i}": make_track(30 + i, duration_s=20.0) for i in range(4)}
    finder = SampleFinder(FingerprintIndex(), catalog)
    assert [s.reference for s in finder.report(catalog["c1"]).segments] == ["c1"]
    assert finder.report(catalog["c1"], exclude=["c1"]).segments == []
    assert [s.reference for s in finder.report(catalog["c1"], exclude=["c2"]).segments] == ["c1"]


def test_ids_are_looked_up_not_joined(workspace):
    for bad in ("../elsewhere/my mix.wav", "/etc/passwd", "notes.txt", ""):
        with pytest.raises(KeyError):
            workspace.path(bad)


def test_upload_must_be_audio(workspace):
    with pytest.raises(ValueError, match="not an audio type"):
        workspace.save_upload("script.sh", b"echo")
    with pytest.raises(ValueError, match="could not read"):
        workspace.save_upload("fake.wav", b"nope")
    before = workspace.status()["files"]
    first = workspace.save_upload("my mix.wav", workspace.path("opened/my mix.wav").read_bytes())
    assert first == "opened/2-my mix.wav" and workspace.status()["files"] == before + 1
    assert workspace.analyze(first)["segments"][0]["ref"] == "000001.wav"


def test_rejects_folders_it_cannot_use(tmp_path):
    with pytest.raises(ValueError, match="not a directory"):
        Workspace(tmp_path / "missing")
    with pytest.raises(ValueError, match="no audio"):
        Workspace(tmp_path)
    write_wav(tmp_path / "one.wav", make_track(1, duration_s=5.0))
    with pytest.raises(ValueError, match="at least two"):
        Workspace(tmp_path)


def test_analysis_waits_for_the_catalog(folder):
    ws = Workspace(folder[0], limit=5)
    with pytest.raises(RuntimeError, match="still loading"):
        ws.analyze("000000.wav")
    ws.close()


def test_fma_labels_and_peaks(tmp_path):
    (tmp_path / "tracks.csv").write_text(
        ",artist,track,track,set\n,name,title,genre_top,split\ntrack_id,,,,\n"
        "2,AWOL,Food,Hip-Hop,training\nnot-a-number,x,y,z,w\n", encoding="utf-8")
    assert fma_labels(tmp_path) == {"000002": {"artist": "AWOL", "title": "Food", "genre": "Hip-Hop"}}
    assert fma_labels(tmp_path / "fma_small")["000002"]["artist"] == "AWOL"     # metadata beside the audio folder
    (tmp_path / "a" / "b").mkdir(parents=True)
    assert fma_labels(tmp_path / "a" / "b") == {}
    (tmp_path / "a" / "b" / "tracks.csv").write_text("just,one,row\n")
    assert fma_labels(tmp_path / "a" / "b") == {}
    p = peaks(make_track(3, duration_s=5.0), n=50)
    assert len(p) == 50 and max(p) == pytest.approx(1.0, abs=0.01) and min(p) >= 0


def test_http_api(workspace):
    server = make_workspace_server(workspace, 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"

    def call(path, method="GET", headers=None, body=None):
        request = urllib.request.Request(base + path, data=body, method=method, headers=headers or {})
        try:
            with urllib.request.urlopen(request) as r:
                return r.status, r.headers, r.read()
        except urllib.error.HTTPError as err:
            return err.code, err.headers, err.read()

    try:
        status, _, body = call("/")
        assert status == 200 and b"acrlab workspace" in body
        assert json.loads(call("/api/status")[2])["ready"]
        assert json.loads(call("/api/library?q=sub")[2])["total"] == 2
        status, _, body = call("/api/analyze?id=opened/my%20mix.wav")
        assert status == 200 and json.loads(body)["segments"][0]["ref"] == "000001.wav"
        assert json.loads(call("/api/peaks?id=sub/000004.wav")[2])["duration"] == 20.0

        whole = workspace.path("000000.wav").read_bytes()
        status, headers, body = call("/audio?id=000000.wav", headers={"Range": "bytes=10-19"})
        assert status == 206 and body == whole[10:20]

        # nothing outside the listed files, and nothing from the package folder
        for path in ("/audio?id=../pyproject.toml", "/audio?id=/etc/passwd", "/workspace.html",
                     "/attribution.html", "/../workspace.py", "/api/nothing", "/api/analyze?id=nope"):
            assert call(path)[0] == 404, path
        # only this machine, by name
        assert call("/api/status", headers={"Host": "evil.example"})[0] == 403
        assert call("/", headers={"Host": "evil.example"})[0] == 403
        # a page on another site cannot start an analysis or fetch audio, but a link to the page works
        for site in ("cross-site", "same-site"):
            assert call("/api/analyze?id=000000.wav", headers={"Sec-Fetch-Site": site})[0] == 403
            assert call("/audio?id=000000.wav", headers={"Sec-Fetch-Site": site})[0] == 403
            assert call("/", headers={"Sec-Fetch-Site": site})[0] == 200
        for site in ("same-origin", "none"):
            assert call("/api/status", headers={"Sec-Fetch-Site": site})[0] == 200
            assert call("/audio?id=000000.wav", headers={"Sec-Fetch-Site": site})[0] == 200
        assert call("/api/open?name=a.wav", "POST", {"X-Acrlab": "1", "Sec-Fetch-Site": "cross-site"}, wav := workspace.path("opened/my mix.wav").read_bytes())[0] == 403
        # uploads need the header a foreign page cannot send
        wav = workspace.path("opened/my mix.wav").read_bytes()
        assert call("/api/open?name=a.wav", "POST", body=wav)[0] == 403
        assert call("/api/open?name=a.wav", "POST", {"X-Acrlab": "1"}, b"junk")[0] == 400
        assert call("/api/library", "POST", {"X-Acrlab": "1"}, b"x")[0] == 404
        status, _, body = call("/api/open?name=a.wav", "POST", {"X-Acrlab": "1"}, wav)
        assert status == 200 and json.loads(body)["id"] == "opened/a.wav"
    finally:
        server.shutdown()
        server.server_close()
