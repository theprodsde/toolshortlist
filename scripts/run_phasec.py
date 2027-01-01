# Copyright 2026 Karan Gehlod / TheProdSDE
# SPDX-License-Identifier: Apache-2.0
"""Phase C improvement experiment (docs/mcpatlas-phase-c.md).

Dev-first: default run evaluates dev (150) only and ablates each
lever separately. `--final` additionally evaluates the frozen
combined config on test (350) once. Prompt-only headline;
ENABLED_TOOLS never read. Pre-declared bar: R@10>=0.35 and
completeness@20>=0.15 on test.

Costs charged per arm: schema tokens@10, namespace index tokens
(namespace-feature arm), rerank pair tokens (cross-encoder arm),
decomposition LLM tokens = 0 (heuristic, declared).
"""
import argparse
import collections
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
KS = (10, 20, 50, 100)
MINILM = "sentence-transformers/all-MiniLM-L6-v2"
BGE = "BAAI/bge-base-en-v1.5"
BGE_QUERY_PREFIX = ("Represent this sentence for searching "
                    "relevant passages: ")
RERANKER = "Xenova/ms-marco-MiniLM-L-6-v2"
BAR = {"recall@10": 0.35, "completeness@20": 0.15}


def evaluate(rankings, tasks, tool_tokens):
    rows = []
    for task in tasks:
        ranked, gold = rankings[task["id"]], set(task["gold"])
        row = {f"recall@{k}": toolret.recall_at(ranked, gold, k)
               for k in KS}
        row["completeness@10"] = toolret.completeness_at(
            ranked, gold, 10)
        row["completeness@20"] = toolret.completeness_at(
            ranked, gold, 20)
        for k in (1, 3, 5, 10):
            row[f"precision@{k}"] = (
                len(set(ranked[:k]) & gold) / k)
        row["mrr"] = next((1 / (i + 1) for i, t in enumerate(ranked)
                           if t in gold), 0.0)
        row["schema_tokens@10"] = sum(
            tool_tokens[t] for t in ranked[:10] if t in tool_tokens)
        rows.append(row)
    return {m: round(statistics.mean(r[m] for r in rows), 4)
            for m in rows[0]} | {"tasks": len(rows)}


def gold_type_breakdown(rankings, tasks):
    hits = collections.defaultdict(lambda: [0, 0, 0])
    for task in tasks:
        ranked = rankings[task["id"]]
        for g in task["gold"]:
            bucket = hits[phasec.gold_type(g)]
            bucket[0] += g in ranked[:10]
            bucket[1] += g in ranked[:50]
            bucket[2] += 1
    return {t: {"recall@10": round(h[0] / h[2], 4),
                "recall@50": round(h[1] / h[2], 4), "gold": h[2]}
            for t, h in sorted(hits.items())}


def embed_rankings(model_name, tool_texts, queries, tool_ids,
                   query_prefix=""):
    import numpy as np
    from fastembed import TextEmbedding
    embedder = TextEmbedding(model_name, threads=2, cache_dir=str(pathlib.Path.home()/"workspace/.fastembed_cache"))
    tool_vecs = np.array(list(embedder.embed(tool_texts,
                                             batch_size=64)))
    tool_vecs /= np.linalg.norm(tool_vecs, axis=1, keepdims=True)
    qvecs = np.array(list(embedder.embed(
        [query_prefix + q for q in queries], batch_size=64)))
    qvecs /= np.linalg.norm(qvecs, axis=1, keepdims=True)
    sims = qvecs @ tool_vecs.T
    rankings, scores = [], []
    for qi in range(len(queries)):
        order = np.argsort(-sims[qi])
        rankings.append([tool_ids[i] for i in order])
        scores.append({tool_ids[i]: float(sims[qi][i])
                       for i in order[:100]})
    return rankings, scores


def rrf(rankings_list, k=100):
    score = collections.defaultdict(float)
    for ranking in rankings_list:
        for rank, tid in enumerate(ranking[:100]):
            score[tid] += 1 / (60 + rank)
    return [t for t, _ in sorted(score.items(),
                                 key=lambda kv: -kv[1])[:k]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-rerank", action="store_true")
    ap.add_argument("--final", action="store_true",
                    help="also evaluate frozen combined config on test")
    args = ap.parse_args()
    tasks, tools, snapshot_sha = load()
    tool_ids = [t["id"] for t in tools]
    servers_of = {t["id"]: t["server"] for t in tools}
    tool_tokens = {t["id"]: mcpatlas.schema_tokens(t) for t in tools}
    split = json.loads((ROOT / "data/mcpatlas_split.json").read_text(encoding="utf-8"))
    by_id = {t["id"]: t for t in tasks}
    dev = [by_id[i] for i in split["dev"]]
    test = [by_id[i] for i in split["test"]]
    eval_tasks = dev + test if args.final else dev
    prompts = [t["prompt"] for t in eval_tasks]
    print(f"pool {len(tools)} tools; evaluating "
          f"{'dev+test' if args.final else 'dev only'} "
          f"({len(eval_tasks)} tasks)")

    old_texts = [mcpatlas.tool_text(t) for t in tools]
    full_texts = [phasec.full_tool_text(t) for t in tools]
    alias_texts = [f"{phasec.full_tool_text(t)} "
                   f"{phasec.alias_text(t)}" for t in tools]

    arms = {}          # name -> {task_id: ranked}
    costs = {}         # name -> extra charged tokens/query

    def add(name, rankings, extra_tokens=0):
        arms[name] = {t["id"]: r for t, r in zip(eval_tasks,
                                                 rankings)}
        costs[name] = extra_tokens

    t0 = time.time()
    bm25 = toolret.Bm25(old_texts)
    bm25_rank = [[tool_ids[i] for i in bm25.rank(p, len(tools))]
                 for p in prompts]
    add("bm25", bm25_rank)
    bm25_alias = toolret.Bm25(alias_texts)
    add("bm25+aliases", [[tool_ids[i] for i in
                          bm25_alias.rank(p, len(tools))]
                         for p in prompts])

    minilm_old, _ = embed_rankings(
        MINILM, [t[:384] for t in old_texts], prompts, tool_ids)
    add("minilm_trunc(phaseB)", minilm_old)
    minilm_full, _ = embed_rankings(MINILM, full_texts, prompts,
                                    tool_ids)
    add("minilm_full", minilm_full)
    bge_old, _ = embed_rankings(BGE, [t[:384] for t in old_texts],
                                prompts, tool_ids, BGE_QUERY_PREFIX)
    add("bge_old", bge_old)
    bge_full, bge_scores = embed_rankings(
        BGE, full_texts, prompts, tool_ids, BGE_QUERY_PREFIX)
    add("bge_full", bge_full)
    bge_alias, _ = embed_rankings(BGE, alias_texts, prompts,
                                  tool_ids, BGE_QUERY_PREFIX)
    add("bge_full+aliases", bge_alias)
    hybrid = [rrf([b, e]) for b, e in zip(bm25_rank, bge_full)]
    add("hybrid_bm25+bge_full", hybrid)
    hybrid_alias = [rrf([b, e]) for b, e in zip(bm25_rank, bge_alias)]
    add("hybrid_bm25+bge_alias", hybrid_alias)
    print(f"stage-1 arms done {time.time()-t0:.0f}s")

    # Lever A: decomposition multi-query (heuristic, 0 LLM tokens).
    subqueries = [phasec.decompose(p) for p in prompts]
    flat_subs = [q for qs in subqueries for q in qs]
    sub_bge, _ = embed_rankings(BGE, alias_texts, flat_subs,
                                tool_ids, BGE_QUERY_PREFIX)
    sub_bm25 = [[tool_ids[i] for i in bm25_alias.rank(q, 100)]
                for q in flat_subs]
    decomp, idx = [], 0
    for qs in subqueries:
        per_sub = [rrf([sub_bm25[idx + j], sub_bge[idx + j]])
                   for j in range(len(qs))]
        idx += len(qs)
        # Full-prompt ranking first, then clause quotas.
        decomp.append(phasec.merge_multiquery(per_sub, 100))
    add("decompose+hybrid_alias", decomp)
    decomp_bge, idx = [], 0
    for qs in subqueries:
        decomp_bge.append(phasec.merge_multiquery(
            [sub_bge[idx + j] for j in range(len(qs))], 100))
        idx += len(qs)
    add("decompose+bge_alias", decomp_bge)
    mean_subs = statistics.mean(len(qs) for qs in subqueries)
    print(f"decomposition: mean {mean_subs:.2f} subqueries/task, "
          f"0 LLM tokens (heuristic)")

    # Lever E: namespace-as-feature on hybrid_alias RRF scores.
    by_server = collections.defaultdict(list)
    for t in tools:
        by_server[t["server"]].append(t)
    servers = sorted(by_server)
    ns_bm25 = toolret.Bm25(
        [s + " " + " ".join(t["name"].replace("_", " ")
                            for t in by_server[s]) for s in servers])
    index_tokens = mcpatlas.count_tokens(mcpatlas.index_text(tools))
    for base_name, base in (("hybrid_alias", hybrid_alias),
                            ("bge_alias", bge_alias),
                            ("decompose_bge", decomp_bge)):
     for alpha in ((0.1, 0.3) if base_name == "hybrid_alias"
                   else (0.3,)):
        boosted = []
        for task, ranking in zip(eval_tasks, base):
            raw = ns_bm25.scores(task["prompt"]) \
                if hasattr(ns_bm25, "scores") else None
            if raw is None:
                order = ns_bm25.rank(task["prompt"], len(servers))
                server_scores = {servers[i]: 1 - r / len(servers)
                                 for r, i in enumerate(order)}
            else:
                top = max(raw) or 1.0
                server_scores = {s: raw[i] / top
                                 for i, s in enumerate(servers)}
            scored = [(tid, 1 / (60 + r))
                      for r, tid in enumerate(ranking)]
            boosted.append(phasec.apply_namespace_boost(
                scored, servers_of, server_scores, alpha))
        add(f"{base_name}+ns_feature_a{alpha}", boosted,
            extra_tokens=index_tokens)

    # Namespace tree/graph traversal (no LLM, tag scoring).
    tree = nstree.NamespaceTree(tools)
    for m in (2, 3, 5):
        add(f"nstree_m{m}", [tree.route(p, top_servers=m)
                             for p in prompts])
    add("nstree_m3+graph", [tree.route(p, top_servers=3,
                                       graph_boost=0.3)
                            for p in prompts])
    # Per-subtask view of decomposition: each clause retrieves
    # top-3; hit = any gold in a clause's top-1/top-3.
    subtask = {"clauses": 0, "top1_hit": 0, "top3_hit": 0}
    idx = 0
    for task, qs in zip(eval_tasks, subqueries):
        gold = set(task["gold"])
        for j in range(len(qs)):
            ranking = rrf([sub_bm25[idx + j], sub_bge[idx + j]])
            subtask["clauses"] += 1
            subtask["top1_hit"] += bool(set(ranking[:1]) & gold)
            subtask["top3_hit"] += bool(set(ranking[:3]) & gold)
        idx += len(qs)
    print("per-subtask clause hit rates:",
          {k: round(v / subtask["clauses"], 4)
           if k != "clauses" else v for k, v in subtask.items()})

    # Lever C: cross-encoder rerank top-50 (labelled model
    # comparison, not the no-LLM product direction).
    from fastembed.rerank.cross_encoder import TextCrossEncoder
    reranker = TextCrossEncoder(RERANKER, threads=2, cache_dir=str(pathlib.Path.home()/"workspace/.fastembed_cache"))
    tool_by_id = {t["id"]: t for t in tools}

    def rerank(base_rankings, name):
        out, pair_tokens = [], []
        for task, ranking in zip(eval_tasks, base_rankings):
            cand = ranking[:50]
            docs = [phasec.full_tool_text(tool_by_id[c])[:512]
                    for c in cand]
            scores = list(reranker.rerank(task["prompt"], docs))
            order = sorted(range(len(cand)),
                           key=lambda i: -scores[i])
            out.append([cand[i] for i in order] + ranking[50:])
            pair_tokens.append(sum(
                mcpatlas.count_tokens(task["prompt"] + d)
                for d in docs))
        add(name, out,
            extra_tokens=round(statistics.mean(pair_tokens)))
        print(f"{name}: mean rerank pair tokens/query "
              f"{statistics.mean(pair_tokens):.0f}")

    if not args.skip_rerank:
        rerank(hybrid_alias, "hybrid_alias+rerank50")
        rerank(decomp, "combined_decompose+rerank50")

    results = {"bar": BAR, "pool_tools": len(tools),
               "schema_snapshot_sha256": snapshot_sha,
               "models": {"minilm": MINILM, "bge": BGE,
                          "reranker": RERANKER},
               "mean_subqueries": round(mean_subs, 2),
               "decomposition_llm_tokens": 0,
               "per_subtask_clause_hits": subtask,
               "arms": {}}
    for name, rankings in arms.items():
        def loaded_needed(split_tasks):
            ks = []
            for task in split_tasks:
                ranked, gold = rankings[task["id"]], set(task["gold"])
                ks.append(next((i + 1 for i in range(len(ranked))
                                if gold <= set(ranked[:i + 1])),
                               len(ranked) + 1))
            ks.sort()
            return {f"p{int(q*100)}_k": ks[min(len(ks) - 1,
                    int(q * len(ks)))] for q in (0.5, 0.8, 0.9)}
        entry = {"dev": evaluate(rankings, dev, tool_tokens),
                 "loaded_k_for_completeness_dev": loaded_needed(dev),
                 "extra_tokens_per_query": costs[name],
                 "gold_type_dev": gold_type_breakdown(rankings, dev)}
        if args.final:
            entry["test"] = evaluate(rankings, test, tool_tokens)
            entry["gold_type_test"] = gold_type_breakdown(
                rankings, test)
        results["arms"][name] = entry
        d = entry["dev"]
        line = (f"dev {name}: R@10={d['recall@10']} "
                f"R@50={d['recall@50']} C@20={d['completeness@20']} "
                f"tok@10={d['schema_tokens@10']:.0f}"
                f"+{costs[name]}")
        if args.final:
            t = entry["test"]
            line += (f" | test R@10={t['recall@10']} "
                     f"C@20={t['completeness@20']}")
        print(line)

    out = ROOT / "data" / ("mcpatlas_phasec_final.json"
                           if args.final else
                           "mcpatlas_phasec_dev.json")
    out.write_text(json.dumps(results, indent=1))
    print("wrote", out.name)


if __name__ == "__main__":
    main()
