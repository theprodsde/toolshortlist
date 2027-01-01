# Copyright 2026 Karan Gehlod / TheProdSDE
# SPDX-License-Identifier: Apache-2.0
"""MCP-Atlas Phase B baselines (docs/mcpatlas-phase-b.md).

Prompt-only headline over the harvested native catalogue. Strategies:
BM25, embedding (fastembed all-MiniLM-L6-v2, optional), RRF hybrid,
namespace routing (top-m servers, m chosen on dev), random control,
plus a labelled ENABLED_TOOLS upper-bound diagnostic. Gold is
trajectory-derived: recall is a lower bound. No 400+ claim: the
native catalogue is what it is, and its size is reported.

Writes data/mcpatlas_split.json and data/mcpatlas_baselines.json
(aggregates + tool names + schema snapshot hash; schemas stay in
gitignored data/mcpatlas/).
"""
import collections
import hashlib
import json
import pathlib
import random
import statistics
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import mcpatlas  # noqa: E402
import toolret  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
KS = (5, 10, 20)
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def load():
    tasks_file = ROOT / "data" / "mcpatlas_tasks.json"
    schemas_file = ROOT / "data" / "mcpatlas" / "schemas.json"
    if not tasks_file.exists() or not schemas_file.exists():
        raise SystemExit("run download_mcpatlas.py and "
                         "harvest_mcpatlas_schemas.py first")
    tasks = json.loads(tasks_file.read_text(encoding="utf-8"))["tasks"]
    schemas = json.loads(schemas_file.read_text(encoding="utf-8"))
    tools = []
    for server, server_tools in sorted(schemas.items()):
        for t in server_tools:
            tools.append({
                "id": f"{server}_{t['name']}",
                "server": server,
                "name": t["name"],
                "description": t.get("description") or "",
                "inputSchema": t.get("inputSchema") or {},
            })
    tools.sort(key=lambda t: t["id"])
    snapshot_sha = hashlib.sha256(
        schemas_file.read_bytes()).hexdigest()
    return tasks, tools, snapshot_sha


def evaluate(rankings, tasks, tool_tokens, servers_of):
    rows = []
    for task in tasks:
        ranked = rankings[task["id"]]
        gold = set(task["gold"])
        gold_servers = {servers_of[g] for g in gold
                        if servers_of.get(g)}
        row = {}
        for k in KS:
            row[f"recall@{k}"] = toolret.recall_at(ranked, gold, k)
            row[f"schema_tokens@{k}"] = sum(
                tool_tokens[t] for t in ranked[:k] if t in tool_tokens)
        row["completeness@10"] = toolret.completeness_at(
            ranked, gold, 10)
        row["completeness@20"] = toolret.completeness_at(
            ranked, gold, 20)
        top_servers = {servers_of[t] for t in ranked[:10]
                       if servers_of.get(t)}
        row["server_recall@10"] = (
            len(top_servers & gold_servers) / len(gold_servers)
            if gold_servers else 0.0)
        rows.append(row)
    agg = {m: round(statistics.mean(r[m] for r in rows), 4)
           for m in rows[0]}
    agg["tasks"] = len(rows)
    return agg


def main():
    tasks, tools, snapshot_sha = load()
    tool_ids = [t["id"] for t in tools]
    servers = sorted({t["server"] for t in tools})
    servers_of = {t["id"]: t["server"] for t in tools}
    for task in tasks:
        for g in task["gold"]:
            servers_of.setdefault(g, mcpatlas.server_of(g, servers))
    tool_tokens = {t["id"]: mcpatlas.schema_tokens(t) for t in tools}
    gold_all = {g for t in tasks for g in t["gold"]}
    missing_gold = sorted(gold_all - set(tool_ids))

    dev_ids, test_ids = mcpatlas.frozen_split(tasks)
    (ROOT / "data" / "mcpatlas_split.json").write_text(json.dumps(
        {"seed": mcpatlas.SEED, "dev_size": mcpatlas.DEV_SIZE,
         "stratified_by": "gold-server count",
         "dev": dev_ids, "test": test_ids}, indent=1))
    by_id = {t["id"]: t for t in tasks}
    splits = {"dev": [by_id[i] for i in dev_ids],
              "test": [by_id[i] for i in test_ids]}

    index_tokens = mcpatlas.count_tokens(mcpatlas.index_text(tools))
    results = {
        "pool_tools": len(tools),
        "pool_servers": len(servers),
        "flat_schema_tokens": sum(tool_tokens.values()),
        "namespace_index_tokens": index_tokens,
        "tokenizer": mcpatlas.TOKENIZER,
        "schema_snapshot_sha256": snapshot_sha,
        "gold_tools_distinct": len(gold_all),
        "gold_missing_from_pool": missing_gold,
        "reconstructed_schema_servers": sorted(
            s for s, ts in json.loads(
                (ROOT / "data" / "mcpatlas" / "schemas.json")
                .read_text(encoding="utf-8")).items()
            if any(t.get("_reconstructed") for t in ts)),
        "embedding_model": EMBED_MODEL,
        "settings": {},
    }
    print(f"pool {len(tools)} tools / {len(servers)} servers, "
          f"flat {results['flat_schema_tokens']} schema tokens, "
          f"index {index_tokens} tokens, "
          f"missing gold {missing_gold}")

    bm25 = toolret.Bm25([mcpatlas.tool_text(t) for t in tools])
    rankings = {"bm25": {}, "random": {}}
    rng = random.Random(mcpatlas.SEED)
    t0 = time.time()
    for task in tasks:
        rankings["bm25"][task["id"]] = [
            tool_ids[i] for i in bm25.rank(task["prompt"], 20)]
        rankings["random"][task["id"]] = rng.sample(tool_ids, 20)
    latency = {"bm25_ms_per_query":
               round((time.time() - t0) / len(tasks) * 1000, 3)}

    # Namespace: choose top-m on dev by completeness@20, then tokens.
    ns_by_m = {}
    for m in (1, 2, 3, 4):
        ranked_by_id, loaded_by_id = {}, {}
        t0 = time.time()
        for task in tasks:
            ranked, loaded = mcpatlas.namespace_rank(
                task["prompt"], tools, top_servers=m, k=20)
            ranked_by_id[task["id"]] = ranked
            loaded_by_id[task["id"]] = loaded
        ns_by_m[m] = (ranked_by_id, loaded_by_id)
        if m == 2:
            latency["namespace_ms_per_query"] = round(
                (time.time() - t0) / len(tasks) * 1000, 3)
    dev_scores = {}
    for m, (ranked_by_id, loaded_by_id) in ns_by_m.items():
        agg = evaluate(ranked_by_id, splits["dev"], tool_tokens,
                       servers_of)
        loaded_tokens = statistics.mean(
            sum(tool_tokens[t] for t in loaded_by_id[t["id"]])
            for t in splits["dev"])
        dev_scores[m] = (agg["completeness@20"], -loaded_tokens)
        print(f"namespace m={m} dev completeness@20="
              f"{agg['completeness@20']} recall@10={agg['recall@10']} "
              f"loaded_tokens={loaded_tokens:.0f}")
    best_m = max(dev_scores, key=dev_scores.get)
    rankings["namespace"] = ns_by_m[best_m][0]
    # Dev-tuned index shape: names-only namespace documents beat
    # full-description documents on dev (see docs); m re-chosen on
    # dev the same way. Reported alongside the frozen variant.
    ns_names_by_m = {}
    for m in (1, 2, 3, 4):
        ranked_by_id, loaded_by_id = {}, {}
        for task in tasks:
            ranked, loaded = mcpatlas.namespace_rank(
                task["prompt"], tools, top_servers=m, k=20,
                index="names")
            ranked_by_id[task["id"]] = ranked
            loaded_by_id[task["id"]] = loaded
        ns_names_by_m[m] = (ranked_by_id, loaded_by_id)
    dev_scores_names = {}
    for m, (ranked_by_id, loaded_by_id) in ns_names_by_m.items():
        agg = evaluate(ranked_by_id, splits["dev"], tool_tokens,
                       servers_of)
        loaded_tokens = statistics.mean(
            sum(tool_tokens[t] for t in loaded_by_id[t["id"]])
            for t in splits["dev"])
        dev_scores_names[m] = (agg["completeness@20"],
                               -loaded_tokens)
        print(f"namespace-names m={m} dev completeness@20="
              f"{agg['completeness@20']} recall@10={agg['recall@10']} "
              f"loaded_tokens={loaded_tokens:.0f}")
    best_m_names = max(dev_scores_names, key=dev_scores_names.get)
    rankings["namespace_names"] = ns_names_by_m[best_m_names][0]
    results["namespace_names_top_servers_chosen_on_dev"] = \
        best_m_names
    loaded_by_id = ns_names_by_m[best_m_names][1]
    results["namespace_top_servers_chosen_on_dev"] = best_m

    # Loaded-set view for the chosen m (the product shape).
    loaded_by_id = ns_names_by_m[best_m_names][1]  # names variant
    loaded_view = {}
    for split, split_tasks in splits.items():
        recalls, completes, tokens = [], [], []
        for task in split_tasks:
            loaded = set(loaded_by_id[task["id"]])
            gold = set(task["gold"])
            recalls.append(len(loaded & gold) / len(gold))
            completes.append(1.0 if gold <= loaded else 0.0)
            tokens.append(sum(tool_tokens[t] for t in loaded))
        loaded_view[split] = {
            "loaded_recall": round(statistics.mean(recalls), 4),
            "loaded_completeness": round(
                statistics.mean(completes), 4),
            "loaded_schema_tokens": round(statistics.mean(tokens), 1),
            "plus_index_tokens": index_tokens,
        }
    results["namespace_loaded_set"] = loaded_view

    # Embedding + hybrid (optional dependency).
    try:
        import numpy as np
        from fastembed import TextEmbedding
        embedder = TextEmbedding(EMBED_MODEL, threads=2)
        tool_vecs = np.array(list(embedder.embed(
            [mcpatlas.tool_text(t)[:384] for t in tools],
            batch_size=64)))
        tool_vecs /= np.linalg.norm(tool_vecs, axis=1, keepdims=True)
        qvecs = np.array(list(embedder.embed(
            [t["prompt"] for t in tasks], batch_size=64)))
        qvecs /= np.linalg.norm(qvecs, axis=1, keepdims=True)
        sims = qvecs @ tool_vecs.T
        rankings["embedding"] = {}
        rankings["hybrid_rrf"] = {}
        for qi, task in enumerate(tasks):
            top = np.argpartition(-sims[qi], 20)[:20]
            top = top[np.argsort(-sims[qi][top])]
            emb = [tool_ids[i] for i in top]
            rankings["embedding"][task["id"]] = emb
            score = collections.defaultdict(float)
            for rank, tid in enumerate(rankings["bm25"][task["id"]]):
                score[tid] += 1 / (60 + rank)
            for rank, tid in enumerate(emb):
                score[tid] += 1 / (60 + rank)
            rankings["hybrid_rrf"][task["id"]] = [
                t for t, _ in sorted(score.items(),
                                     key=lambda kv: -kv[1])[:20]]
    except ImportError:
        print("fastembed unavailable: embedding baseline skipped "
              "(pip install -r requirements-mcpatlas.txt)")

    # Labelled upper bound: BM25 restricted to ENABLED_TOOLS.
    upper = {}
    for task in tasks:
        enabled = [e for e in task["enabled"] if e in tool_tokens]
        sub = [t for t in tools if t["id"] in set(enabled)]
        if not sub:
            upper[task["id"]] = []
            continue
        sub_bm25 = toolret.Bm25([mcpatlas.tool_text(t) for t in sub])
        upper[task["id"]] = [sub[i]["id"] for i in
                             sub_bm25.rank(task["prompt"], 20)]
    rankings["bm25_enabled_upper_bound"] = upper

    results["latency"] = latency
    results["settings"]["prompt_only"] = {
        strategy: {split: evaluate(r, qs, tool_tokens, servers_of)
                   for split, qs in splits.items()}
        for strategy, r in rankings.items()}
    for strategy, r in rankings.items():
        a = results["settings"]["prompt_only"][strategy]["test"]
        print(f"test {strategy}: R@10={a['recall@10']} "
              f"C@10={a['completeness@10']} C@20={a['completeness@20']} "
              f"serverR@10={a['server_recall@10']} "
              f"schema_tokens@10={a['schema_tokens@10']:.0f}")
    print("namespace loaded-set test:", loaded_view["test"])

    (ROOT / "data" / "mcpatlas_baselines.json").write_text(
        json.dumps(results, indent=1))
    print("wrote data/mcpatlas_split.json, "
          "data/mcpatlas_baselines.json")


if __name__ == "__main__":
    main()
