"""Trained neural fingerprinting for `EmbeddingIndex`.

`laion_embedder` wraps LAION's neural audio fingerprint
(https://huggingface.co/laion/neural-audio-fingerprint, Apache-2.0): every
1-second window of 16 kHz mono audio becomes a 128-d unit vector, trained with
a contrastive loss to survive re-encoding, resampling, filtering, reverb,
mixing and speed changes of up to 3%. The architecture is vendored in
`_laion_model.py`; the 321 MB weights are downloaded once, from a pinned
revision. Every load, of the default copy or an explicit path, is checked
against the published SHA-256 unless `verify=False` is passed.

    from acrlab.neural import laion_embedder, laion_index
    index = laion_index()            # EmbeddingIndex with the model's geometry
    index.add("track", audio)
    index.query(clip)

Install with `pip install acrlab[neural]`.
"""
from __future__ import annotations

import hashlib
import os
import sys
import tempfile
import urllib.request
from pathlib import Path

import numpy as np

from .embedding import EmbeddingIndex, Embedder

LAION_REVISION = "5dd84fa09ddbfb36f0d3740d896fea213cba5d47"
LAION_URL = f"https://huggingface.co/laion/neural-audio-fingerprint/resolve/{LAION_REVISION}/model.pt"
LAION_SHA256 = "2fb85d11bbd5149719e3c289f12830cff7d61aba9bb4e700de37f606eff35b03"
LAION_SR = 16000
LAION_WIN = 16000  # the model scores exactly one second


def default_weights_path() -> Path:
    root = os.environ.get("ACRLAB_MODEL_DIR")
    base = Path(root).expanduser() if root else Path.home() / ".cache" / "acrlab"
    return base / "laion-neural-audio-fingerprint" / LAION_REVISION / "model.pt"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def verify_laion_weights(path: str | Path) -> Path:
    """Raise unless `path` is the pinned checkpoint (by SHA-256)."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"no LAION weights at {path}")
    if _sha256(path) != LAION_SHA256:
        raise ValueError(
            f"{path} does not match the pinned SHA-256 ({LAION_SHA256[:12]}...); remove it to "
            "re-download, or pass verify=False to load a different checkpoint on purpose"
        )
    return path


def fetch_laion_weights(path: str | Path | None = None) -> Path:
    """Return a verified local copy of the weights, downloading it if needed.

    A file whose SHA-256 does not match is never used: an existing one raises
    (remove it to re-download), and a fresh download is deleted. Each process
    downloads to its own temporary file, removed if the download fails or is
    interrupted, and the verified file is moved into place atomically."""
    path = Path(path) if path is not None else default_weights_path()
    if path.exists():
        return verify_laion_weights(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"acrlab: downloading LAION fingerprint weights (321 MB) to {path}", file=sys.stderr)
    handle, partial_name = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".partial")
    partial = Path(partial_name)
    try:
        request = urllib.request.Request(LAION_URL, headers={"User-Agent": "acrlab"})
        with urllib.request.urlopen(request, timeout=120) as response, os.fdopen(handle, "wb") as out:
            while chunk := response.read(8 * 1024 * 1024):
                out.write(chunk)
        if _sha256(partial) != LAION_SHA256:
            raise ValueError(f"downloaded weights from {LAION_URL} failed the SHA-256 check")
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)
    return path


def load_laion_fingerprinter(
    weights: str | Path | None = None, device: str = "cpu", *, verify: bool = True
):
    """The model in eval mode. `weights=None` uses (and if needed fetches)
    the pinned checkpoint. An explicit path is checked against the same
    SHA-256; pass `verify=False` only to load a different checkpoint on
    purpose (a fine-tune, say), knowing results no longer match the README."""
    import torch

    from ._laion_model import Fingerprinter

    if weights is None:
        path = fetch_laion_weights()
    else:
        path = verify_laion_weights(weights) if verify else Path(weights)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    cfg = checkpoint["cfg"]
    if (cfg["arch"], cfg["stem"], cfg["block"]) != ("FPTransformer", "patch", "fused"):
        raise ValueError(f"unexpected checkpoint architecture {cfg}")
    model = Fingerprinter(cfg["d"], cfg["layers"], cfg["heads"], cfg["ffn"], cfg["dim_out"])
    model.load_state_dict(checkpoint["model"])
    return model.to(device).eval()


def laion_embedder(
    weights: str | Path | None = None, *, device: str = "cpu", batch_size: int = 64,
    model=None, verify: bool = True,
) -> Embedder:
    """`Embedder` for `EmbeddingIndex`: `(segments [n, 16000], 16000) -> [n, 128]`.

    Pass `model` to reuse an already loaded network (or a stand-in in tests)."""
    import torch

    net = model if model is not None else load_laion_fingerprinter(weights, device, verify=verify)

    def embed(segments: np.ndarray, sr: int) -> np.ndarray:
        if sr != LAION_SR or segments.ndim != 2 or segments.shape[1] != LAION_WIN:
            raise ValueError(
                f"the LAION fingerprint needs [n, {LAION_WIN}] segments at {LAION_SR} Hz, "
                f"got {segments.shape} at {sr} Hz; use laion_index() for the right geometry"
            )
        out = []
        with torch.inference_mode():
            for start in range(0, len(segments), batch_size):
                batch = torch.from_numpy(np.ascontiguousarray(segments[start : start + batch_size], dtype=np.float32))
                out.append(net(batch.to(device)).float().cpu().numpy())
        return np.concatenate(out) if out else np.empty((0, 128), dtype=np.float32)

    return embed


def laion_index(
    weights: str | Path | None = None,
    *,
    device: str = "cpu",
    hop_s: float = 0.25,
    query_stride: int = 2,
    neighbours: int = 10,
    embedder: Embedder | None = None,
    verify: bool = True,
) -> EmbeddingIndex:
    """`EmbeddingIndex` with the model card's matching geometry: 1 s windows,
    references every 0.25 s, queries every 0.5 s (`query_stride=2`)."""
    return EmbeddingIndex(
        embedder or laion_embedder(weights, device=device, verify=verify),
        sr=LAION_SR, win_s=LAION_WIN / LAION_SR, hop_s=hop_s,
        query_stride=query_stride, neighbours=neighbours,
    )
