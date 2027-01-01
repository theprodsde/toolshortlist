#!/usr/bin/env python3
"""Synthetic serving benchmark for ann_index.Int8VectorIndex.

Measures, per catalog size: build time, serving memory (int8 index vs raw
float32), and per-query latency p50/p99/p99.9 plus recall@10 vs exact
float search for

  * exact-float      -- float32 matrix scan (ground truth, recall 1.0)
  * exact-quantized  -- int8 scan of every vector (quantization ceiling)
  * ivf              -- IVF pruning at the index's default nprobe
  * ivf-wide         -- IVF at 4x default nprobe (latency/recall trade)
  * ivf-allowed-1pct -- IVF search restricted to a random 1% permission
                        set; recall is measured within that set.  At these
                        sizes the allowed set is small enough to take the
                        exact-within-permissions path.

Data is synthetic and *clustered* by default (``--clusters`` topic centres,
vectors/queries drawn around them), because real tool catalogs are topical.
``--distribution random`` generates isotropic vectors instead: that is the
adversarial case for IVF pruning and recall will be far worse -- run it to
see how much the headline depends on cluster structure.  Neither is a
substitute for measuring on real tool embeddings.

Latency is single-query, sequential, on whatever machine runs this script;
on a shared VM treat absolute numbers as indicative, not as a serving SLO.
p99.9 over a few hundred queries is close to the observed maximum and is
reported with the query count so it is not over-read.

Usage:
    python3 bench_ann.py                      # 1k/10k/50k
    python3 bench_ann.py --sizes 1000,10000,50000,200000
    python3 bench_ann.py --distribution random --sizes 50000
    python3 bench_ann.py --json results.json
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from toolshortlist.ann_index import Int8VectorIndex, recall_at_k  # noqa: E402

CHUNK = 8192


def _normalise_rows_inplace(data: np.ndarray) -> None:
    for start in range(0, len(data), CHUNK):
        block = data[start:start + CHUNK]
        block /= np.linalg.norm(block, axis=1, keepdims=True)


def generate(n: int, dim: int, n_queries: int, clusters: int, noise: float,
             distribution: str, rng: np.random.Generator):
    """Return (ids, float32 vectors, float32 queries), rows normalised."""
    ids = [f"tool_{i:06d}" for i in range(n)]
    vectors = np.empty((n, dim), dtype=np.float32)
    queries = np.empty((n_queries, dim), dtype=np.float32)
    if distribution == "random":
        for start in range(0, n, CHUNK):
            end = min(start + CHUNK, n)
            vectors[start:end] = rng.standard_normal(
                (end - start, dim), dtype=np.float32)
        queries[:] = rng.standard_normal((n_queries, dim), dtype=np.float32)
    else:
        centres = rng.standard_normal((clusters, dim), dtype=np.float32)
        _normalise_rows_inplace(centres)
        assign = rng.integers(0, clusters, size=n)
        for start in range(0, n, CHUNK):
            end = min(start + CHUNK, n)
            vectors[start:end] = centres[assign[start:end]] + noise * \
                rng.standard_normal((end - start, dim), dtype=np.float32)
        q_assign = rng.integers(0, clusters, size=n_queries)
        queries[:] = centres[q_assign] + noise * rng.standard_normal(
            (n_queries, dim), dtype=np.float32)
    _normalise_rows_inplace(vectors)
    _normalise_rows_inplace(queries)
    return ids, vectors, queries


def exact_float_topk(vectors: np.ndarray, query: np.ndarray, k: int):
    scores = vectors @ query
    take = min(k, len(scores))
    chosen = np.argpartition(-scores, take - 1)[:take]
    return [int(i) for i in chosen[np.argsort(-scores[chosen])]]


def timed(fn, queries, warmup: int = 20):
    """Run fn(query) per query; return (latencies_ms, results)."""
    for query in queries[:warmup]:
        fn(query)
    latencies = []
    results = []
    for query in queries:
        t0 = time.perf_counter()
        results.append(fn(query))
        latencies.append((time.perf_counter() - t0) * 1000.0)
    return latencies, results


def summarise(latencies, results, exact_ids, k: int) -> dict:
    arr = np.asarray(latencies)
    recall = float(np.mean([
        recall_at_k([i for i, _ in res], exact, k=k)
        for res, exact in zip(results, exact_ids)]))
    return {
        "p50_ms": float(np.percentile(arr, 50)),
        "p99_ms": float(np.percentile(arr, 99)),
        "p999_ms": float(np.percentile(arr, 99.9)),
        "mean_ms": float(arr.mean()),
        "recall_at_k": recall,
    }


def bench_size(n: int, args) -> dict:
    rng = np.random.default_rng(args.seed + n)
    ids, vectors, queries = generate(
        n, args.dim, args.queries, args.clusters, args.noise,
        args.distribution, rng)
    k = args.k

    # Ground truth + exact-float latency in one pass.
    exact_lat, exact_pos = timed(
        lambda q: [(ids[i], 0.0) for i in exact_float_topk(vectors, q, k)],
        queries)
    exact_ids = [[i for i, _ in res] for res in exact_pos]

    index = Int8VectorIndex(seed=args.seed)
    t0 = time.perf_counter()
    index.build(ids, vectors)
    build_s = time.perf_counter() - t0

    modes = {}
    modes["exact-float"] = summarise(exact_lat, exact_pos, exact_ids, k)

    lat, res = timed(lambda q: index.search_exact(q, k=k), queries)
    modes["exact-quantized"] = summarise(lat, res, exact_ids, k)

    lat, res = timed(lambda q: index.search(q, k=k), queries)
    modes[f"ivf-nprobe{index.nprobe}"] = summarise(lat, res, exact_ids, k)

    wide = min(index.nlist, index.nprobe * 4)
    if wide != index.nprobe:
        lat, res = timed(lambda q: index.search(q, k=k, nprobe=wide), queries)
        modes[f"ivf-nprobe{wide}"] = summarise(lat, res, exact_ids, k)

    # Permission pre-filter: random 1% allowed set, recall within the set.
    allowed_count = max(k, n // 100)
    allowed_idx = np.sort(rng.choice(n, size=allowed_count, replace=False))
    allowed_ids = [ids[int(i)] for i in allowed_idx]
    allowed_vectors = vectors[allowed_idx]
    sub_queries = queries[:min(len(queries), 200)]
    exact_allowed = [[allowed_ids[i] for i in
                      exact_float_topk(allowed_vectors, q, k)]
                     for q in sub_queries]
    lat, res = timed(
        lambda q: index.search(q, k=k, allowed_ids=allowed_ids), sub_queries)
    modes["ivf-allowed-1pct"] = summarise(lat, res, exact_allowed, k)

    breakdown = index.memory_breakdown()
    return {
        "n": n,
        "dim": args.dim,
        "nlist": index.nlist,
        "nprobe_default": index.nprobe,
        "build_s": build_s,
        "memory_bytes": index.memory_bytes(),
        "float32_bytes": breakdown["float32_equivalent"],
        "memory_breakdown": breakdown,
        "modes": modes,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sizes", default="1000,10000,50000",
                        help="comma-separated catalog sizes")
    parser.add_argument("--dim", type=int, default=384)
    parser.add_argument("--queries", type=int, default=300)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--clusters", type=int, default=128,
                        help="topic centres for clustered distribution")
    parser.add_argument("--noise", type=float, default=0.045,
                        help="per-component noise sigma around a centre "
                             "(centre components are ~1/sqrt(dim))")
    parser.add_argument("--distribution", choices=("clustered", "random"),
                        default="clustered")
    parser.add_argument("--seed", type=int, default=20270101)
    parser.add_argument("--json", default=None, help="also write JSON here")
    args = parser.parse_args()

    sizes = [int(s) for s in args.sizes.split(",") if s.strip()]
    print(f"python {platform.python_version()} | numpy {np.__version__} | "
          f"cpus {os.cpu_count()} | dim {args.dim} | queries {args.queries} "
          f"| k {args.k} | distribution {args.distribution}"
          + (f" (clusters {args.clusters}, noise {args.noise})"
             if args.distribution == "clustered" else "")
          + f" | seed {args.seed}")
    print("single-query sequential latency; shared-VM numbers are "
          "indicative, p99.9 at this query count is near-max.\n")

    rows = []
    for n in sizes:
        row = bench_size(n, args)
        rows.append(row)
        print(f"## N={n:,}  nlist={row['nlist']}  "
              f"nprobe={row['nprobe_default']}  build={row['build_s']:.2f}s  "
              f"memory={row['memory_bytes'] / 1e6:.2f} MB vs float32 "
              f"{row['float32_bytes'] / 1e6:.2f} MB "
              f"({row['float32_bytes'] / row['memory_bytes']:.2f}x smaller)")
        print("| mode | p50 ms | p99 ms | p99.9 ms | recall@"
              f"{args.k} |")
        print("|---|---:|---:|---:|---:|")
        for mode, stats in row["modes"].items():
            print(f"| {mode} | {stats['p50_ms']:.3f} | {stats['p99_ms']:.3f} "
                  f"| {stats['p999_ms']:.3f} | {stats['recall_at_k']:.4f} |")
        print()

    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump({"args": vars(args), "rows": rows}, fh, indent=2)
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
