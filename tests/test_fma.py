import csv
import io
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from acrlab import cli, fma
from acrlab.fma import FmaDataset
from acrlab.synth import make_track


def write_metadata(root: Path, rows: list[tuple[int, str, str]]) -> None:
    metadata_dir = root / "fma_metadata"
    metadata_dir.mkdir(parents=True)
    with (metadata_dir / "tracks.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(["", "set", "set"])
        writer.writerow(["", "split", "subset"])
        writer.writerow(["track_id", "", ""])
        writer.writerows(rows)


def write_track(root: Path, track_id: int, duration_s: float = 6.0) -> Path:
    padded = f"{track_id:06d}"
    path = root / "fma_small" / padded[:3] / f"{padded}.mp3"
    path.parent.mkdir(parents=True, exist_ok=True)
    sample_count = int(8000 * duration_s)
    samples = np.sin(2 * np.pi * 440 * np.arange(sample_count) / 8000).astype(np.float32)
    sf.write(path, samples, 8000, format="WAV")
    return path


def test_records_use_small_subset_and_official_splits(tmp_path):
    write_metadata(
        tmp_path,
        [
            (2, "training", "small"),
            (3, "validation", "small"),
            (4, "test", "small"),
            (5, "training", "medium"),
        ],
    )
    (tmp_path / "fma_small").mkdir()
    dataset = FmaDataset(tmp_path)

    assert [track.track_id for track in dataset.records("training")] == [2]
    assert [track.track_id for track in dataset.records("validation")] == [3]
    assert [track.track_id for track in dataset.records("test")] == [4]
    assert dataset.records("training")[0].path.name == "000002.mp3"


def test_iter_audio_skips_bad_track_and_reuses_cache(tmp_path, monkeypatch):
    write_metadata(tmp_path, [(1, "training", "small"), (2, "training", "small")])
    bad = tmp_path / "fma_small" / "000" / "000001.mp3"
    bad.parent.mkdir(parents=True)
    bad.write_bytes(b"not audio")
    write_track(tmp_path, 2)
    errors = io.StringIO()

    dataset = FmaDataset(tmp_path, error_stream=errors)
    loaded = list(dataset.iter_audio("training", limit=1))

    assert [track_id for track_id, _audio in loaded] == ["000002"]
    assert loaded[0][1].sr == 8000
    assert "Skipping FMA track 1" in errors.getvalue()
    assert (tmp_path / "cache" / "decoded-8000hz" / "000002.npz").is_file()

    def cache_only(path, **_kwargs):
        if Path(path).name == "000001.mp3":
            raise RuntimeError("still corrupt")
        pytest.fail("cache missed")

    monkeypatch.setattr(fma, "load", cache_only)
    cached = list(FmaDataset(tmp_path).iter_audio("training", limit=1))
    assert [track_id for track_id, _audio in cached] == ["000002"]


def test_short_track_is_skipped_and_not_cached(tmp_path):
    write_metadata(tmp_path, [(1, "training", "small"), (2, "training", "small")])
    write_track(tmp_path, 1, duration_s=0.2)
    write_track(tmp_path, 2)
    errors = io.StringIO()

    loaded = list(FmaDataset(tmp_path, error_stream=errors).iter_audio("training", limit=1))

    assert [track_id for track_id, _audio in loaded] == ["000002"]
    assert "shorter than the 5s minimum" in errors.getvalue()
    assert not (tmp_path / "cache" / "decoded-8000hz" / "000001.npz").exists()


def test_corrupt_zip_cache_is_redecoded(tmp_path):
    write_metadata(tmp_path, [(3, "training", "small")])
    write_track(tmp_path, 3)
    cache = tmp_path / "cache" / "decoded-8000hz" / "000003.npz"
    cache.parent.mkdir(parents=True)
    cache.write_bytes(b"PK\x03\x04" + b"\0" * 64)
    errors = io.StringIO()

    loaded = list(FmaDataset(tmp_path, error_stream=errors).iter_audio("training", limit=1))

    assert [track_id for track_id, _audio in loaded] == ["000003"]
    assert "Ignoring unreadable cache" in errors.getvalue()
    with np.load(cache, allow_pickle=False) as repaired:
        assert int(repaired["sample_rate"]) == 8000


def test_seeded_split_is_reproducible_and_not_csv_order(tmp_path):
    rows = [(track_id, "training", "small") for track_id in range(1, 7)]
    write_metadata(tmp_path, rows)
    for track_id, _split, _subset in rows:
        write_track(tmp_path, track_id)
    dataset = FmaDataset(tmp_path)

    first = [track_id for track_id, _audio in dataset.iter_audio("training", 3, seed=7)]
    second = [track_id for track_id, _audio in dataset.iter_audio("training", 3, seed=7)]

    assert first == second
    assert first != ["000001", "000002", "000003"]


def test_clear_error_when_mp3_decoding_is_unavailable(tmp_path, monkeypatch):
    write_metadata(tmp_path, [(1, "training", "small")])
    (tmp_path / "fma_small").mkdir()
    monkeypatch.setattr(sf, "available_formats", lambda: {"WAV": "WAV"})

    with pytest.raises(RuntimeError, match="libsndfile 1.1 or newer"):
        list(FmaDataset(tmp_path).iter_audio("training", limit=1))


def test_eval_fma_uses_training_references_and_test_distractors(monkeypatch):
    audio = make_track(1, duration_s=1)
    captured = {}

    class FakeDataset:
        def __init__(self, root, cache_dir=None, **options):
            captured.update(root=root, cache_dir=cache_dir)
            captured.update(options)

        def iter_audio(self, split, limit, seed=None):
            captured[f"{split}_seed"] = seed
            return iter([(f"{split}-1", audio)][:limit])

    def capture(references, distractors, _fpr, matcher, output_format):
        captured.update(
            references=list(references),
            distractors=len(distractors),
            matcher=matcher,
            output_format=output_format,
        )

    monkeypatch.setattr(cli, "FmaDataset", FakeDataset)
    monkeypatch.setattr(cli, "_report", capture)
    cli.main([
        "eval-fma", "--data-dir", "/tmp/fma", "--cache-dir", "/tmp/cache",
        "--limit", "1", "--matcher", "spectral", "--format", "markdown",
    ])

    assert captured == {
        "root": "/tmp/fma",
        "cache_dir": "/tmp/cache",
        "training_seed": 0,
        "test_seed": 0,
        "references": ["training-1"],
        "distractors": 1,
        "matcher": "spectral",
        "output_format": "markdown",
        "sample_rate": 16000,
    }


def test_eval_fma_runs_end_to_end_on_fixture(tmp_path, capsys):
    if "MP3" not in sf.available_formats():
        pytest.skip("libsndfile has no MP3 support")
    write_metadata(tmp_path, [(2, "training", "small"), (4, "test", "small")])
    write_track(tmp_path, 2)
    write_track(tmp_path, 4)

    cli.main([
        "eval-fma", "--data-dir", str(tmp_path), "--limit", "1",
        "--matcher", "landmark", "--format", "terminal",
    ])

    output = capsys.readouterr().out
    assert "AUDIO FINGERPRINT ROBUSTNESS" in output
    assert "1 reference · 1 distractor" in output


def test_permissive_only_keeps_licences_without_nc_or_nd(tmp_path):
    metadata_dir = tmp_path / "fma_metadata"
    metadata_dir.mkdir(parents=True)
    rows = [
        (2, "training", "small", "Attribution"),
        (3, "training", "small", "Attribution-NonCommercial-ShareAlike 3.0 International"),
        (4, "training", "small", "Creative Commons Attribution-NonCommercial-NoDerivatives 4.0"),
        (5, "training", "small", "Attribution-ShareAlike"),
        (6, "test", "small", "Attribution-Noncommercial-No Derivative Works 3.0 United States"),
        (7, "test", "small", "Public Domain Mark 1.0"),
    ]
    with (metadata_dir / "tracks.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(["", "set", "set", "track"])
        writer.writerow(["", "split", "subset", "license"])
        writer.writerow(["track_id", "", "", ""])
        writer.writerows(rows)
    (tmp_path / "fma_small").mkdir()

    everything = FmaDataset(tmp_path)
    permissive = FmaDataset(tmp_path, permissive_only=True)

    assert [t.track_id for t in everything.records("training")] == [2, 3, 4, 5]
    assert [t.track_id for t in permissive.records("training")] == [2, 5]
    assert [t.track_id for t in permissive.records("test")] == [7]


def test_permissive_only_needs_the_license_column(tmp_path):
    write_metadata(tmp_path, [(2, "training", "small")])
    (tmp_path / "fma_small").mkdir()
    with pytest.raises(ValueError, match="license"):
        FmaDataset(tmp_path, permissive_only=True).records("training")


def test_license_allow_list_fails_closed():
    from acrlab.fma import is_permissive
    assert is_permissive("Attribution")
    assert is_permissive("Attribution 2.0 UK: England ")  # FMA's trailing space
    assert is_permissive("Public Domain Mark 1.0")
    assert not is_permissive("Attribution-Non Commercial 3.0")  # unlisted spelling
    assert not is_permissive("Art Libre")
    assert not is_permissive("")


def test_eval_fma_rejects_non_positive_distractors(tmp_path):
    with pytest.raises(SystemExit):
        cli.main(["eval-fma", "--data-dir", str(tmp_path), "--limit", "1", "--distractors", "0"])
