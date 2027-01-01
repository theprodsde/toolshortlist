# Copyright 2026 Karan Gehlod / TheProdSDE
# SPDX-License-Identifier: Apache-2.0
"""Scaling-curve benchmark core: metrics, percentiles, deterministic
subset selection, environment capture, results-schema validation.

Stdlib only. Retrieval arms live in scaling_arms.py, latency in
scaling_perf.py, figures in scaling_plots.py; the one-command entry
point is run_benchmark.py.
"""
import hashlib
import math
import os
import pathlib
import platform
import statistics
import subprocess
import sys

SCHEMA_VERSION = "1.0"
SEED = 20261229
SCALES = (40, 98, 331, 44453)
PROVENANCES = ("newly_run", "recorded", "unavailable")


def deterministic_subset(tools, size, seed=SEED):
    """Hash-ordered subset: same seed + same ids -> same subset,
    independent of input order. Selection never looks at results."""
    if size > len(tools):
        raise ValueError(f"subset {size} > pool {len(tools)}")
    ordered = sorted(tools, key=lambda t: hashlib.sha256(
        f"{seed}:{t['id']}".encode()).hexdigest())
    return ordered[:size]


def evaluate_rankings(rankings, gold, token_of, extra_tokens=0):
    """rankings/gold: {query_id: ranked ids / gold id set}.
    token_of: {tool_id: schema/doc tokens}. extra_tokens is charged
    per query (e.g. a namespace index the arm must load)."""
    if not rankings:
        raise ValueError("no rankings to evaluate")
    rows = []
    for qid, ranked in rankings.items():
        gold_ids = gold[qid]
        if not gold_ids:
            raise ValueError(f"query {qid} has empty gold")
        row = {}
        for k in (6, 10, 20):
            top = ranked[:k]
            row[f"recall_at_{k}"] = len(set(top) & gold_ids) / len(gold_ids)
            row[f"completeness_at_{k}"] = (
                1.0 if gold_ids <= set(top) else 0.0)
            row[f"tokens_at_{k}"] = (
                sum(token_of[t] for t in top) + extra_tokens)
        rows.append(row)
    out = {"queries": len(rows),
           "mean_gold": round(statistics.mean(
               len(gold[q]) for q in rankings), 4)}
    for key in rows[0]:
        out[key] = round(statistics.mean(r[key] for r in rows), 4)
    return out


def percentiles(samples_ms):
    """Nearest-rank percentiles. p99.99 needs ~10k samples to be
    more than the max; callers must report n beside every value."""
    if not samples_ms:
        raise ValueError("no latency samples")
    ordered = sorted(samples_ms)

    def at(q):
        rank = min(len(ordered), max(1, math.ceil(q * len(ordered))))
        return round(ordered[rank - 1], 3)

    return {"n": len(ordered), "p50_ms": at(0.50), "p95_ms": at(0.95),
            "p99_ms": at(0.99), "p99_9_ms": at(0.999),
            "p99_99_ms": at(0.9999),
            "max_ms": round(ordered[-1], 3),
            "mean_ms": round(statistics.mean(ordered), 3)}


def rrf_fuse(rankings, k, rrf_k=60):
    """Reciprocal-rank fusion; deterministic ties by tool id."""
    score = {}
    for ranking in rankings:
        for rank, tid in enumerate(ranking):
            score[tid] = score.get(tid, 0.0) + 1.0 / (rrf_k + rank)
    return [t for t, _ in sorted(score.items(),
                                  key=lambda kv: (-kv[1], kv[0]))[:k]]


def pareto_frontier(points):
    """Non-dominated points: fewer tokens, higher quality.
    points: dicts with 'tokens' and 'quality' keys."""
    front = []
    for p in points:
        dominated = any(
            o is not p and o["tokens"] <= p["tokens"]
            and o["quality"] >= p["quality"]
            and (o["tokens"] < p["tokens"]
                 or o["quality"] > p["quality"])
            for o in points)
        if not dominated:
            front.append(p)
    return sorted(front, key=lambda p: p["tokens"])


def _read_first(path, prefix):
    try:
        for line in pathlib.Path(path).read_text(encoding="utf-8").splitlines():
            if line.startswith(prefix):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return None


def _git(root, *args):
    try:
        out = subprocess.run(["git", "-C", str(root), *args],
                             capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or None
    except (OSError, subprocess.TimeoutExpired):
        return None


def capture_environment(root):
    """Machine + runtime specs stated beside every latency number."""
    mem_kb = _read_first("/proc/meminfo", "MemTotal")
    env = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_model": _read_first("/proc/cpuinfo", "model name"),
        "logical_cpus": os.cpu_count(),
        "ram_gib": (round(int(mem_kb.split()[0]) / 1048576, 1)
                    if mem_kb else None),
        "python": sys.version.split()[0],
        "git_commit": _git(root, "rev-parse", "HEAD"),
        "git_branch": _git(root, "rev-parse", "--abbrev-ref", "HEAD"),
        "git_dirty": bool(_git(root, "status", "--porcelain")),
    }
    for mod in ("numpy", "matplotlib"):
        try:
            env[mod] = __import__(mod).__version__
        except ImportError:
            env[mod] = None
    return env


def sha256_file(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def validate_results(results):
    """Fail loud on a malformed results document; a silently wrong
    headline table is worse than no table."""
    if results.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("schema_version mismatch: "
                         f"{results.get('schema_version')!r}")
    for key in ("environment", "scales", "latency", "caveats"):
        if key not in results:
            raise ValueError(f"results missing {key!r}")
    pools = [s["pool_tools"] for s in results["scales"]]
    if pools != list(SCALES):
        raise ValueError(f"scales must be {SCALES}, got {pools}")
    for scale in results["scales"]:
        for arm in scale["arms"]:
            if arm["provenance"] not in PROVENANCES:
                raise ValueError(f"bad provenance {arm['provenance']!r}")
            for key, value in arm.items():
                if (key.startswith(("recall_at_", "completeness_at_"))
                        and value is not None
                        and not 0.0 <= value <= 1.0):
                    raise ValueError(
                        f"{scale['pool_tools']}/{arm['arm']} {key}="
                        f"{value} outside [0,1]")
    return True
