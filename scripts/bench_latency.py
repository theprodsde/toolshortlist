# Copyright 2026 Karan Gehlod / TheProdSDE
# SPDX-License-Identifier: Apache-2.0
"""Tail-latency bench (Phase C): p50/p99/p99.9/p99.99/max per
strategy, warm, single-query (the product shape: one decision, no
LLM). Repeated runs over dev prompts; sample size reported with
every percentile — p99.99 needs ~10k samples to be more than the
max, so fast strategies get 10k+, slow ones fewer and say so.
Model load excluded (warm), catalogue embedding excluded (offline
index build), query encoding included.
"""
import json
import pathlib
import statistics
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import mcpatlas  # noqa: E402
import nstree  # noqa: E402
import phasec  # noqa: E402
import toolret  # noqa: E402
from run_mcpatlas_baselines import load  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]


def percentiles(samples_ms):
    s = sorted(samples_ms)
    def at(q):
        return round(s[min(len(s) - 1, int(q * len(s)))], 3)
    return {"n": len(s), "p50": at(0.5), "p99": at(0.99),
            "p99.9": at(0.999), "p99.99": at(0.9999),
            "max": round(s[-1], 3),
            "mean": round(statistics.mean(s), 3)}


def bench(fn, prompts, repeats):
    samples = []
    for _ in range(repeats):
        for p in prompts:
            t0 = time.perf_counter()
            fn(p)
            samples.append((time.perf_counter() - t0) * 1000)
    return percentiles(samples)


def main():
    tasks, tools, _ = load()
    tool_ids = [t["id"] for t in tools]
    split = json.loads((ROOT / "data/mcpatlas_split.json").read_text())
    by_id = {t["id"]: t for t in tasks}
    prompts = [by_id[i]["prompt"] for i in split["dev"]]
    alias_texts = [f"{phasec.full_tool_text(t)} "
                   f"{phasec.alias_text(t)}" for t in tools]
    bm25 = toolret.Bm25(alias_texts)
    tree = nstree.NamespaceTree(tools)

    import numpy as np
    from fastembed import TextEmbedding
    from fastembed.rerank.cross_encoder import TextCrossEncoder
    embedder = TextEmbedding("BAAI/bge-base-en-v1.5", threads=2, cache_dir=str(pathlib.Path.home()/"workspace/.fastembed_cache"))
    tool_vecs = np.array(list(embedder.embed(alias_texts,
                                             batch_size=64)))
    tool_vecs /= np.linalg.norm(tool_vecs, axis=1, keepdims=True)
    prefix = ("Represent this sentence for searching relevant "
              "passages: ")

    def embedding_query(p):
        q = np.array(list(embedder.embed([prefix + p])))[0]
        q /= np.linalg.norm(q)
        return np.argsort(-(tool_vecs @ q))[:100]

    def hybrid_query(p):
        emb = [tool_ids[i] for i in embedding_query(p)]
        lex = [tool_ids[i] for i in bm25.rank(p, 100)]
        score = {}
        for ranking in (lex, emb):
            for r, tid in enumerate(ranking):
                score[tid] = score.get(tid, 0) + 1 / (60 + r)
        return sorted(score, key=lambda t: -score[t])[:100]

    def decompose_query(p):
        per = []
        for q in phasec.decompose(p):
            emb = [tool_ids[i] for i in embedding_query(q)]
            lex = [tool_ids[i] for i in bm25.rank(q, 100)]
            score = {}
            for ranking in (lex, emb):
                for r, tid in enumerate(ranking):
                    score[tid] = score.get(tid, 0) + 1 / (60 + r)
            per.append(sorted(score, key=lambda t: -score[t])[:100])
        return phasec.merge_multiquery(per, 100)

    reranker = TextCrossEncoder("Xenova/ms-marco-MiniLM-L-6-v2", threads=2, cache_dir=str(pathlib.Path.home()/"workspace/.fastembed_cache"))
    cand_docs = alias_texts[:50]

    def rerank_query(p):
        return list(reranker.rerank(p, cand_docs))

    strategies = [
        ("nstree_m3", lambda p: tree.route(p, top_servers=3), 70),
        ("bm25_alias", lambda p: bm25.rank(p, 100), 70),
        ("embedding_bge", embedding_query, 7),
        ("hybrid", hybrid_query, 7),
        ("decompose_hybrid", decompose_query, 2),
        ("rerank50_model_comparison", rerank_query, 1),
    ]
    results = {}
    for name, fn, repeats in strategies:
        fn(prompts[0])  # warm
        results[name] = bench(fn, prompts, repeats)
        print(name, results[name])
    (ROOT / "data/mcpatlas_phasec_latency.json").write_text(
        json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
