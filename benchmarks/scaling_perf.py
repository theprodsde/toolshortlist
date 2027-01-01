# Copyright 2026 Karan Gehlod / TheProdSDE
# SPDX-License-Identifier: Apache-2.0
"""Latency: newly measured lexical/LSA arms at 98 tools with
n>=10,000 (so p99.99 is a measured percentile, not the max), plus
the recorded 331-tool Phase C latency table where embedding arms
have smaller n and p99.99 equals the max — labelled as such.

Warm, single-query, index build and model load excluded, query
encoding included: the product shape (one routing decision).
"""
import gc
import json
import math
import resource
import time

import scaling_arms
import scaling_core as core

MIN_SAMPLES = 10000


def _peak_rss_mib():
    # ru_maxrss is KiB on Linux; it is a process peak, so it only
    # ever grows across arms — reported as peak-so-far, not per-arm.
    return round(resource.getrusage(
        resource.RUSAGE_SELF).ru_maxrss / 1024, 1)


def measure_arm(name, rank, prompts, index_bytes, extra_tokens,
                pool_tools):
    repeats = math.ceil(MIN_SAMPLES / len(prompts))
    rank(prompts[0])  # warm
    samples, cpu_samples = [], []
    gc.collect()
    gc.disable()  # GC pauses are not routing latency; stated here
    try:
        cpu_start = time.process_time()
        for _ in range(repeats):
            for prompt in prompts:
                t0 = time.perf_counter()
                c0 = time.process_time()
                rank(prompt)
                cpu_samples.append(
                    (time.process_time() - c0) * 1000)
                samples.append((time.perf_counter() - t0) * 1000)
        cpu_ms = ((time.process_time() - cpu_start) * 1000
                  / len(samples))
    finally:
        gc.enable()
    entry = {"arm": name, "pool_tools": pool_tools,
             "provenance": "newly_run",
             "cpu_ms_per_query": round(cpu_ms, 3),
             # Wall tail on a shared VM includes scheduler
             # preemption; CPU percentiles exclude it (timer
             # overhead ~1us/sample included).
             "cpu_percentiles": core.percentiles(cpu_samples),
             "gc_disabled_during_measurement": True,
             "index_bytes_estimate": index_bytes,
             "extra_tokens_per_query": extra_tokens,
             "process_peak_rss_mib_after_arm": _peak_rss_mib(),
             "p99_99_is_max": len(samples) < MIN_SAMPLES}
    entry.update(core.percentiles(samples))
    return entry


def newly_run_latency(root):
    catalogue = json.loads(
        (root / "data/github_mcp_catalogue.json").read_text(encoding="utf-8"))
    tools = catalogue["tools"]
    pool_ids = {t["id"] for t in tools}
    prompts = [q["text"] for q in json.loads(
        (root / "data/queries_dev.json").read_text(encoding="utf-8"))["queries"]
        if len(q["expected_tools"]) == 1
        and q["expected_tools"][0] in pool_ids]
    prompts.sort()
    rankers = scaling_arms.build_github_rankers(tools)
    return [measure_arm(name, rank, prompts, index_bytes, extra,
                        len(tools))
            for name, (rank, index_bytes, extra) in rankers.items()
            if name != "random"]


def recorded_latency(root):
    data = json.loads(
        (root / "data/mcpatlas_phasec_latency.json").read_text(encoding="utf-8"))
    entries = []
    for name, rec in data.items():
        entries.append({
            "arm": name, "pool_tools": 331,
            "provenance": "recorded",
            "source": "data/mcpatlas_phasec_latency.json "
                      "(docs/mcpatlas-phase-c.md: warm, single "
                      "query, VM 1.5 CPU; model load and "
                      "catalogue embedding excluded)",
            "n": rec["n"], "p50_ms": rec["p50"],
            "p95_ms": None,  # not recorded; never interpolated
            "p99_ms": rec["p99"], "p99_9_ms": rec["p99.9"],
            "p99_99_ms": rec["p99.99"], "max_ms": rec["max"],
            "mean_ms": rec["mean"],
            "cpu_ms_per_query": None,
            "index_bytes_estimate": None,
            "process_peak_rss_mib_after_arm": None,
            "p99_99_is_max": rec["n"] < MIN_SAMPLES,
        })
    return entries
