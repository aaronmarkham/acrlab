import urllib.error
from pathlib import Path

import pytest

from scripts import download_fma


def test_corrupt_complete_archive_fails_immediately_on_416(tmp_path, monkeypatch):
    destination = tmp_path / "sample.zip"
    destination.write_bytes(b"corrupt")
    archive = download_fma.Archive(
        "sample.zip", "https://example.invalid/sample.zip", "expected", "marker"
    )
    calls = 0

    def reject_range(_request, timeout):
        nonlocal calls
        calls += 1
        raise urllib.error.HTTPError(archive.url, 416, "range", {}, None)

    monkeypatch.setattr(download_fma, "sha1", lambda _path: "wrong")
    monkeypatch.setattr(download_fma.urllib.request, "urlopen", reject_range)
    monkeypatch.setattr(
        download_fma.time, "sleep", lambda _delay: pytest.fail("should not retry")
    )

    with pytest.raises(RuntimeError, match="remove the file to restart"):
        download_fma.download(archive, destination)

    assert calls == 1


def test_local_write_error_is_not_retried(tmp_path, monkeypatch):
    destination = tmp_path / "sample.zip"
    archive = download_fma.Archive(
        "sample.zip", "https://example.invalid/sample.zip", "expected", "marker"
    )

    class Response:
        status = 200
        headers = {}

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self, _size):
            return b"content"

    original_open = Path.open

    def fail_destination(path, *args, **kwargs):
        if path == destination:
            raise PermissionError("read-only destination")
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(
        download_fma.urllib.request, "urlopen", lambda *_args, **_kwargs: Response()
    )
    monkeypatch.setattr(Path, "open", fail_destination)
    monkeypatch.setattr(
        download_fma.time, "sleep", lambda _delay: pytest.fail("should not retry")
    )

    with pytest.raises(PermissionError, match="read-only destination"):
        download_fma.download(archive, destination)
