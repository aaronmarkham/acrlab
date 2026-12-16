"""Build/query time and peak memory for the landmark index on synthetic tracks.

    python benchmarks/bench_index.py --tracks 500

Run one size per process: peak RSS is a process-wide high-water mark.
"""
from __future__ import annotations

import argparse
import resource
import sys
import time

from acrlab import FingerprintIndex
from acrlab.audio import crop
from acrlab.degrade import noise
from acrlab.synth import make_track


def rss_mb() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1024 * 1024 if sys.platform == "darwin" else 1024)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tracks", type=int, default=100)
    parser.add_argument("--queries", type=int, default=20)
    args = parser.parse_args()

    # A small pool of distinct tracks, cycled, keeps synthesis out of the
    # measurement while still filling the index with realistic hash counts.
    pool = [make_track(i) for i in range(min(args.tracks, 50))]
    baseline = rss_mb()

    index = FingerprintIndex()
    start = time.perf_counter()
    n_hashes = sum(index.add(f"t{i}", pool[i % len(pool)]) for i in range(args.tracks))
    build_s = time.perf_counter() - start

    queries = [noise(10)(crop(pool[i % len(pool)], 5.0, 5.0)) for i in range(args.queries)]
    index.query(queries[0])  # include any lazy index finalisation in build cost
    first_s = time.perf_counter() - start - build_s
    start = time.perf_counter()
    for q in queries:
        index.query(q)
    query_ms = 1000 * (time.perf_counter() - start) / len(queries)

    print(
        f"tracks={args.tracks} hashes={n_hashes} build_s={build_s:.1f} "
        f"first_query_s={first_s:.2f} query_ms={query_ms:.1f} "
        f"index_rss_mb={rss_mb() - baseline:.0f}"
    )


if __name__ == "__main__":
    main()
