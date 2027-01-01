# Copyright 2026 Karan Gehlod / TheProdSDE
# SPDX-License-Identifier: Apache-2.0
"""ToolRet Phase A baselines (docs/toolret-phase-a.md).

One pool: all 44,453 tools. Headline setting is query-only; the
GPT-4o target-aware instruction is reported only as a labelled upper
bound. Strategies: BM25, embedding (fastembed all-MiniLM-L6-v2,
optional dependency), RRF hybrid, random control. Namespace routing
is not run: ToolRet tools have no namespace/server fields, and
routing by query category would peek at gold provenance.

Writes data/toolret_split.json (frozen ids, published) and
data/toolret_baselines.json (aggregates only, published). Raw data
stays in gitignored data/toolret/.
"""
import collections
import json
import math
import pathlib
import random
import statistics
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import toolret  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
KS = (5, 10, 20)
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def load():
    data = ROOT / "data" / "toolret"
    if not (data / "queries.jsonl").exists():
        raise SystemExit("run scripts/download_toolret.py first")
    queries = [json.loads(line) for line in open(data / "queries.jsonl")]
    tools = [json.loads(line) for line in open(data / "tools.jsonl")]
    for q in queries:
        q["gold"] = set(toolret.parse_labels(q["labels"]))
    return queries, tools


def doc_tokens(text):
    """ceil(bytes/4) estimator, same as Phase 1. These are tool
    DOCUMENTATION tokens, not MCP schema tokens."""
    return math.ceil(len(text.encode()) / 4)


def evaluate(rankings, queries, tool_tokens):
    """rankings: query id -> ranked tool ids (top 20)."""
    rows = []
    for q in queries:
        ranked = rankings[q["id"]]
        row = {"category": q["category"]}
        for k in KS:
            row[f"recall@{k}"] = toolret.recall_at(ranked, q["gold"], k)
        row["ndcg@10"] = toolret.ndcg_at(ranked, q["gold"], 10)
        row["completeness@10"] = toolret.completeness_at(
            ranked, q["gold"], 10)
        row["doc_tokens@10"] = sum(tool_tokens[t] for t in ranked[:10])
        rows.append(row)
    agg = {m: round(statistics.mean(r[m] for r in rows), 4)
           for m in rows[0] if m != "category"}
    # ToolRet paper averages the three category means; keep both.
    by_cat = collections.defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r["ndcg@10"])
    agg["ndcg@10_category_mean"] = round(
        statistics.mean(statistics.mean(v) for v in by_cat.values()), 4)
    agg["ndcg@10_by_category"] = {
        c: round(statistics.mean(v), 4) for c, v in sorted(by_cat.items())}
    agg["queries"] = len(rows)
    return agg


def main():
    queries, tools = load()
    tool_ids = [t["id"] for t in tools]
    tool_tokens = {t["id"]: doc_tokens(t["documentation"]) for t in tools}
    dev_ids, test_ids = toolret.frozen_split(queries)
    (ROOT / "data" / "toolret_split.json").write_text(json.dumps(
        {"seed": toolret.SEED, "dev_fraction": toolret.DEV_FRACTION,
         "stratified_by": "source config", "dev": dev_ids,
         "test": test_ids}, indent=1))
    by_id = {q["id"]: q for q in queries}
    splits = {"dev": [by_id[i] for i in dev_ids],
              "test": [by_id[i] for i in test_ids]}

    results = {"pool_tools": len(tools),
               "flat_doc_tokens": sum(tool_tokens.values()),
               "token_estimator": "ceil(bytes/4) documentation tokens",
               "embedding_model": EMBED_MODEL, "settings": {}}

    bm25 = toolret.Bm25([t["documentation"] for t in tools])
    embedder = None
    tool_vecs = None
    try:
        import numpy as np
        from fastembed import TextEmbedding
        embedder = TextEmbedding(EMBED_MODEL, threads=2)
        t0 = time.time()
        cache = ROOT / "data" / "toolret" / "tool_vecs.npy"
        if cache.exists():
            tool_vecs = np.load(cache)
        else:
            vecs = []
            docs = [t["documentation"][:384] for t in tools]
            for i in range(0, len(docs), 2048):
                vecs.extend(embedder.embed(docs[i:i + 2048],
                                           batch_size=64))
                print(f"embedded {min(i + 2048, len(docs))}/{len(docs)}",
                      flush=True)
            tool_vecs = np.array(vecs)
            np.save(cache, tool_vecs)
        tool_vecs /= np.linalg.norm(tool_vecs, axis=1, keepdims=True)
        print(f"embedded {len(tools)} tools in {time.time()-t0:.0f}s")
    except ImportError:
        print("fastembed unavailable: embedding baseline skipped "
              "(pip install -r requirements-toolret.txt)")

    for setting in ("query_only", "query_plus_instruction_upper_bound"):
        def text(q):
            return q["query"] if setting == "query_only" else (
                q["query"] + " " + q["instruction"])
        rankings = {"bm25": {}, "random": {}}
        rng = random.Random(toolret.SEED)
        for q in queries:
            rankings["bm25"][q["id"]] = [
                tool_ids[i] for i in bm25.rank(text(q), 20)]
            rankings["random"][q["id"]] = rng.sample(tool_ids, 20)
        if embedder is not None:
            import numpy as np
            qvecs = np.array(list(embedder.embed(
                [text(q) for q in queries], batch_size=256)))
            qvecs /= np.linalg.norm(qvecs, axis=1, keepdims=True)
            sims = qvecs @ tool_vecs.T
            rankings["embedding"] = {}
            rankings["hybrid_rrf"] = {}
            for qi, q in enumerate(queries):
                top = np.argpartition(-sims[qi], 20)[:20]
                top = top[np.argsort(-sims[qi][top])]
                emb = [tool_ids[i] for i in top]
                rankings["embedding"][q["id"]] = emb
                score = collections.defaultdict(float)
                for rank, tid in enumerate(rankings["bm25"][q["id"]]):
                    score[tid] += 1 / (60 + rank)
                for rank, tid in enumerate(emb):
                    score[tid] += 1 / (60 + rank)
                rankings["hybrid_rrf"][q["id"]] = [
                    t for t, _ in sorted(score.items(),
                                         key=lambda kv: -kv[1])[:20]]
        results["settings"][setting] = {
            strategy: {split: evaluate(r, qs, tool_tokens)
                       for split, qs in splits.items()}
            for strategy, r in rankings.items()}
        for strategy, r in rankings.items():
            a = results["settings"][setting][strategy]["test"]
            print(f"{setting} {strategy}: test nDCG@10={a['ndcg@10']} "
                  f"(cat-mean {a['ndcg@10_category_mean']}) "
                  f"R@10={a['recall@10']} C@10={a['completeness@10']} "
                  f"doc_tokens@10={a['doc_tokens@10']:.0f}")

    (ROOT / "data" / "toolret_baselines.json").write_text(
        json.dumps(results, indent=1))
    print("wrote data/toolret_split.json, data/toolret_baselines.json")


if __name__ == "__main__":
    main()
