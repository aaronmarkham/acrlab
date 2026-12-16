"""Check the W2V2-AASIST ONNX scorer against the scores published with the model.

The model repository publishes one bona-fide logit per ASVspoof 2019 LA test
utterance, computed on the first 64,600 samples. This scores the same clips
with acrlab's own windowing and scorer and compares. Agreement confirms the
export, its output layout, the sign convention and the short-clip tiling.

Needs: pip install "acrlab[spoof]" pyarrow, plus three files from Hugging Face:

  model   SpeechAntiSpoofingBenchmarks/W2V2-AASIST            w2v2-aasist.onnx
  scores  same repository   .eval_results/SpeechAntiSpoofingBenchmarks/ASVspoof2019_LA/scores.txt
  audio   dataset SpeechAntiSpoofingBenchmarks/ASVspoof2019_LA   data/test-00000-of-00009.parquet

    python scripts/check_w2v2_aasist.py --onnx w2v2-aasist.onnx \\
        --scores scores.txt --parquet test-00000-of-00009.parquet --clips 300

Exits non-zero if the scores disagree beyond the tolerances. The export and
the PyTorch model differ by float error, so this compares with a tolerance.
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import time

import numpy as np
import soundfile as sf

from acrlab.metrics import eer
from acrlab.spoof import W2V2_AASIST_SR, W2V2_AASIST_WIN_S, w2v2_aasist_onnx_scorer
from acrlab.types import Audio
from acrlab.windowed import WindowedDetector

BONA_FIDE, SPOOF = 0, 1  # the dataset's `label` column


def read_scores(path: str) -> dict[str, float]:
    """`<utterance_id> <bona-fide logit>` per line."""
    with open(path) as handle:
        return {uid: float(score) for uid, score in (line.split() for line in handle if line.strip())}


def compare(onnx: str, scores: str, parquet: str, clips: int = 300, seed: int = 0) -> dict:
    import pyarrow.parquet as pq

    reference = read_scores(scores)
    table = pq.read_table(parquet, columns=["audio", "label", "notes"])
    ids = [json.loads(note)["utterance_id"] for note in table.column("notes").to_pylist()]
    labels = np.array(table.column("label").to_pylist())
    rng = np.random.default_rng(seed)
    pick = np.sort(np.concatenate([
        rng.choice(np.nonzero(labels == value)[0],
                   min(clips // 2, int((labels == value).sum())), replace=False)
        for value in (BONA_FIDE, SPOOF)
    ]))

    scorer = w2v2_aasist_onnx_scorer(onnx)
    detector = WindowedDetector(scorer, sr=W2V2_AASIST_SR, win_s=W2V2_AASIST_WIN_S, min_rms_db=None)
    audio = table.column("audio")
    ours, published, n_tiled = [], [], 0
    start = time.perf_counter()
    for row in pick:
        samples, sr = sf.read(io.BytesIO(audio[int(row)].as_py()["bytes"]), dtype="float32")
        windows, _ = detector.windows(Audio(samples, sr))
        n_tiled += len(samples) * W2V2_AASIST_SR // sr < windows.shape[1]
        ours.append(float(scorer(windows[:1], W2V2_AASIST_SR)[0]))
        published.append(-reference[ids[row]])  # negated: higher = more synthetic
    elapsed = time.perf_counter() - start
    ours_a, published_a = np.array(ours), np.array(published)
    diff = np.abs(ours_a - published_a)
    spoof = labels[pick] == SPOOF
    return {
        "clips": len(pick),
        "tiled_short_clips": int(n_tiled),
        "ms_per_window": 1000 * elapsed / len(pick),
        "max_abs_diff": float(diff.max()),
        "median_abs_diff": float(np.median(diff)),
        "correlation": float(np.corrcoef(ours_a, published_a)[0, 1]),
        "sign_agreement": float(np.mean(np.sign(ours_a) == np.sign(published_a))),
        "eer_ours": eer(ours_a[spoof], ours_a[~spoof]),
        "eer_published": eer(published_a[spoof], published_a[~spoof]),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--onnx", required=True)
    parser.add_argument("--scores", required=True)
    parser.add_argument("--parquet", required=True)
    parser.add_argument("--clips", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-abs-diff", type=float, default=0.25)
    parser.add_argument("--min-sign-agreement", type=float, default=0.99)
    args = parser.parse_args(argv)

    result = compare(args.onnx, args.scores, args.parquet, args.clips, args.seed)
    for key, value in result.items():
        print(f"{key:>18}: {value:.6g}")
    ok = (result["max_abs_diff"] <= args.max_abs_diff
          and result["sign_agreement"] >= args.min_sign_agreement)
    print("PASS" if ok else "FAIL: scores disagree beyond tolerance")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
