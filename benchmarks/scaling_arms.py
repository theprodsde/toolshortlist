# Copyright 2026 Karan Gehlod / TheProdSDE
# SPDX-License-Identifier: Apache-2.0
"""Retrieval arms per scale.

40/98 tools: newly run here (BM25 / corpus-LSA embedding / RRF
hybrid / Phase-C lexical proxy / random) over the GitHub MCP
catalogue with the synthetic dev queries that target it.
331 (MCP-Atlas) and 44,453 (ToolRet): recorded aggregates from
data/*.json, labelled recorded — full neural reruns need fastembed
plus locally harvested/downloaded data. --full additionally reruns
BM25 from raw local data when present, as a verification check that
never replaces the recorded headline arms.
"""
import json
import math
import pathlib
import pickle
import random
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]
                       / "scripts"))
sys.path.insert(0, str(pathlib.Path(__file__).parent))

import phasec  # noqa: E402
import scaling_core as core  # noqa: E402
import toolret  # noqa: E402
from run_baselines import LsaIndex, NamespaceRouter, tool_text  # noqa: E402

TOP_K = 20


def _arm(name, variant, provenance, source, metrics=None, **extra):
    arm = {"arm": name, "variant": variant, "provenance": provenance,
           "source": source, "queries": None, "recall_at_6": None,
           "recall_at_10": None, "recall_at_20": None,
           "completeness_at_10": None, "completeness_at_20": None,
           "tokens_at_6": None, "tokens_at_10": None,
           "tokens_at_20": None, "extra_tokens_per_query": 0,
           "ndcg_at_10": None}
    if metrics:
        arm.update(metrics)
    arm.update(extra)
    return arm


def _bm25_scores(index, query):
    """Raw scores from a toolret.Bm25 index (same formula as rank)."""
    scores = [0.0] * index.n
    for term in set(toolret.tokens(query)):
        idf = index.idf.get(term)
        if idf is None:
            continue
        for i, freq in index.postings[term]:
            norm = 1.2 * (0.25 + 0.75 * index.doc_len[i]
                          / index.avg_len)
            scores[i] += idf * freq * 2.2 / (freq + norm)
    return scores


def _phasec_shape(tool):
    return {"server": tool["namespace_path"], "name": tool["name"],
            "description": tool.get("description") or "",
            "inputSchema": tool.get("input_schema") or {}}


def build_github_rankers(tools):
    """Rankers over a GitHub-catalogue-shaped pool. Returns
    {arm: (rank_fn, index_bytes_estimate, extra_tokens)}."""
    ids = [t["id"] for t in tools]
    bm25 = toolret.Bm25([tool_text(t) for t in tools])
    lsa = LsaIndex(tools)
    alias_docs = []
    for t in tools:
        shaped = _phasec_shape(t)
        alias_docs.append(f"{phasec.full_tool_text(shaped)} "
                          f"{phasec.alias_text(shaped)}")
    alias_bm25 = toolret.Bm25(alias_docs)
    namespaces = sorted({t["namespace_path"] for t in tools})
    ns_docs = []
    for ns in namespaces:
        members = [t for t in tools if t["namespace_path"] == ns]
        ns_docs.append(ns.replace("/", " ") + " " + " ".join(
            f"{t['name'].replace('_', ' ')} {t['description']} "
            f"{' '.join(t['tags'])}" for t in members))
    ns_bm25 = toolret.Bm25(ns_docs)
    ns_of = {t["id"]: t["namespace_path"] for t in tools}
    index_tokens = NamespaceRouter(tools).index_tokens_estimate()

    def rank_bm25(q):
        return [ids[i] for i in bm25.rank(q, TOP_K)]

    def rank_lsa(q):
        return [ids[i] for i in lsa.rank(q)[:TOP_K]]

    def rank_hybrid(q):
        return core.rrf_fuse([rank_bm25(q), rank_lsa(q)], TOP_K)

    def rank_phasec_proxy(q):
        per_sub = [[ids[i] for i in alias_bm25.rank(sub, TOP_K)]
                   for sub in phasec.decompose(q)]
        merged = phasec.merge_multiquery(per_sub, TOP_K)
        ns_scores = _bm25_scores(ns_bm25, q)
        peak = max(ns_scores) or 1.0
        server_scores = {ns: s / peak
                         for ns, s in zip(namespaces, ns_scores)}
        scored = [(tid, 1.0 / (60 + r))
                  for r, tid in enumerate(merged)]
        return phasec.apply_namespace_boost(
            scored, ns_of, server_scores, alpha=0.3)

    def rank_random(q):
        rng = random.Random(f"{core.SEED}:{q}")
        return rng.sample(ids, min(TOP_K, len(ids)))

    def bm25_bytes(index):
        return len(pickle.dumps((dict(index.postings), index.idf,
                                 index.doc_len)))

    lsa_bytes = int(lsa.doc_vectors.nbytes + lsa.term_vectors.nbytes
                    + len(pickle.dumps(lsa.vocab_index)))
    return {
        "bm25": (rank_bm25, bm25_bytes(bm25), 0),
        "embedding": (rank_lsa, lsa_bytes, 0),
        "hybrid": (rank_hybrid, bm25_bytes(bm25) + lsa_bytes, 0),
        "phasec": (rank_phasec_proxy,
                   bm25_bytes(alias_bm25) + bm25_bytes(ns_bm25),
                   index_tokens),
        "random": (rank_random, 0, 0),
    }


_VARIANTS = {
    "bm25": "BM25 over name+namespace+description+tags",
    "embedding": "embedding: corpus TF-IDF+SVD LSA (not a neural "
                 "embedder; words absent from the catalogue have "
                 "no representation)",
    "hybrid": "RRF hybrid of BM25 + LSA embedding",
    "phasec": "Phase C lexical proxy: heuristic decompose + "
              "BM25 over full-schema+alias text + namespace-as-"
              "feature alpha=0.3 (no bge embedder at this scale; "
              "not the recorded 331-tool Phase C arm)",
    "random": "seeded random control",
}


def github_scale(root, pool_tools):
    catalogue = json.loads(
        (root / "data/github_mcp_catalogue.json").read_text(encoding="utf-8"))
    all_tools = catalogue["tools"]
    tools = (all_tools if pool_tools == len(all_tools)
             else core.deterministic_subset(all_tools, pool_tools))
    pool_ids = {t["id"] for t in tools}
    queries = [q for q in json.loads(
        (root / "data/queries_dev.json").read_text(encoding="utf-8"))["queries"]
        if len(q["expected_tools"]) == 1
        and q["expected_tools"][0] in pool_ids]
    queries.sort(key=lambda q: q["id"])
    gold = {q["id"]: set(q["expected_tools"]) for q in queries}
    token_of = {t["id"]: t["schema_tokens"] for t in tools}
    arms = []
    for name, (rank, _bytes, extra) in build_github_rankers(
            tools).items():
        rankings = {q["id"]: rank(q["text"]) for q in queries}
        metrics = core.evaluate_rankings(rankings, gold, token_of,
                                         extra_tokens=extra)
        metrics.pop("mean_gold")
        arms.append(_arm(name, _VARIANTS[name], "newly_run",
                         "benchmarks/run_benchmark.py over "
                         "data/github_mcp_catalogue.json + "
                         "data/queries_dev.json", metrics,
                         extra_tokens_per_query=extra))
    subset_note = (
        "full 98-tool catalogue" if pool_tools == len(all_tools)
        else f"deterministic hash subset (seed {core.SEED}, "
             "sha256(seed:tool_id) order) of the 98-tool catalogue; "
             "selection never looks at results")
    return {
        "pool_tools": pool_tools,
        "label": f"GitHub MCP catalogue ({subset_note})",
        "setting": "single-tool, recall@6 headline (external "
                   "40-tool BM25 router setting replicated in shape "
                   "only: different tools and queries)",
        "split": "dev (synthetic template queries: direct + "
                 "paraphrase; held-out never read)",
        "queries": len(queries), "mean_gold": 1.0,
        "token_kind": "schema tokens, ceil(bytes/4) estimator "
                      "(catalogue metadata)",
        "flat_tokens": sum(token_of.values()),
        "notes": "Queries are template-generated from tool names, "
                 "so lexical arms saturate: this scale measures "
                 "the easy sub-case, not routing quality. "
                 "Completeness@20 equals recall@20 here because "
                 "every query has exactly one gold tool.",
        "arms": arms,
    }


def recorded_mcpatlas_scale(root):
    final = json.loads(
        (root / "data/mcpatlas_phasec_final.json").read_text(encoding="utf-8"))
    base = json.loads(
        (root / "data/mcpatlas_baselines.json").read_text(encoding="utf-8"))
    tasks = json.loads(
        (root / "data/mcpatlas_tasks.json").read_text(encoding="utf-8"))["tasks"]
    split = json.loads((root / "data/mcpatlas_split.json").read_text(encoding="utf-8"))
    test = [t for t in tasks if t["id"] in set(split["test"])]
    mapping = [
        ("bm25", "bm25", "BM25 over server+name+description"),
        ("embedding", "bge_full",
         "embedding: BAAI/bge-base-en-v1.5 over full schema text"),
        ("hybrid", "hybrid_bm25+bge_full",
         "RRF hybrid BM25 + bge-base full-text"),
        ("phasec", "decompose_bge+ns_feature_a0.3",
         "Phase C: heuristic decompose (0 LLM tokens) + bge-base "
         "full-schema+aliases + namespace-as-feature alpha=0.3; "
         "pre-declared bar R@10>=0.35, C@20>=0.15 NOT met"),
    ]
    arms = []
    for name, key, variant in mapping:
        rec = final["arms"][key]
        m = rec["test"]
        extra = rec.get("extra_tokens_per_query", 0)
        arms.append(_arm(
            name, variant, "recorded",
            "data/mcpatlas_phasec_final.json (test split)",
            {"queries": m["tasks"], "recall_at_10": m["recall@10"],
             "recall_at_20": m["recall@20"],
             "completeness_at_10": m["completeness@10"],
             "completeness_at_20": m["completeness@20"],
             "tokens_at_10": round(m["schema_tokens@10"] + extra, 2)},
            extra_tokens_per_query=extra))
    m = base["settings"]["prompt_only"]["random"]["test"]
    arms.append(_arm(
        "random", "seeded random control", "recorded",
        "data/mcpatlas_baselines.json (test split)",
        {"queries": m["tasks"], "recall_at_10": m["recall@10"],
         "recall_at_20": m["recall@20"],
         "completeness_at_10": m["completeness@10"],
         "completeness_at_20": m["completeness@20"],
         "tokens_at_10": m["schema_tokens@10"]}))
    return {
        "pool_tools": base["pool_tools"],
        "label": "MCP-Atlas native catalogue, 36 servers "
                 "(ScaleAI/MCP-Atlas, CC BY 4.0; schemas harvested "
                 "locally, some reconstructed and labelled in "
                 "data/mcpatlas_baselines.json)",
        "setting": "multi-tool prompt-only; gold = distinct tools "
                   "in the reference trajectory (lower-bound recall)",
        "split": "test (350 of 500; config frozen on dev)",
        "queries": len(test),
        "mean_gold": round(sum(len(t["gold"]) for t in test)
                           / len(test), 4),
        "token_kind": "schema tokens, tiktoken cl100k_base; "
                      "tokens_at_10 includes any charged index",
        "flat_tokens": base["flat_schema_tokens"],
        "notes": "recall@6 and tokens@6/@20 were not recorded for "
                 "the Phase C arms: null here, never interpolated. "
                 "Schema snapshot sha256 "
                 + base["schema_snapshot_sha256"],
        "arms": arms,
    }


def recorded_toolret_scale(root):
    data = json.loads(
        (root / "data/toolret_baselines.json").read_text(encoding="utf-8"))
    setting = data["settings"]["query_only"]
    mapping = [
        ("bm25", "bm25", "BM25 over tool documentation"),
        ("embedding", "embedding",
         "embedding: all-MiniLM-L6-v2, documentation truncated "
         "to 384 chars"),
        ("hybrid", "hybrid_rrf", "RRF hybrid BM25 + MiniLM"),
        ("random", "random", "seeded random control"),
    ]
    arms = []
    for name, key, variant in mapping:
        m = setting[key]["test"]
        arms.append(_arm(
            name, variant, "recorded",
            "data/toolret_baselines.json (query-only, test split)",
            {"queries": m["queries"],
             "recall_at_10": m["recall@10"],
             "recall_at_20": m["recall@20"],
             "completeness_at_10": m["completeness@10"],
             "tokens_at_10": m["doc_tokens@10"],
             "ndcg_at_10": m["ndcg@10"]}))
    arms.insert(3, _arm(
        "phasec", "not run: ToolRet tools have no namespace, "
        "server or schema fields, so decomposition+namespace "
        "Phase C is not testable here", "unavailable",
        "docs/toolret-phase-a.md"))
    return {
        "pool_tools": data["pool_tools"],
        "label": "ToolRet (Shi et al., ACL 2025) all-tools-in-one "
                 "pool; data download-only, never vendored "
                 "(no declared licence)",
        "setting": "query-only headline (the target-aware "
                   "instruction field is an upper bound only and "
                   "is not used here)",
        "split": "test (6,369 of 7,961; frozen split ids in "
                 "data/toolret_split.json)",
        "queries": setting["bm25"]["test"]["queries"],
        "mean_gold": None,
        "token_kind": "documentation tokens, ceil(bytes/4) "
                      "estimator (not MCP schema tokens)",
        "flat_tokens": data["flat_doc_tokens"],
        "notes": "recall@6 and completeness@20 were not recorded: "
                 "null here. Mean gold per query is 1.77 over the "
                 "full 7,961-query set (14,106 labels); the test-"
                 "split mean is not in the recorded aggregates, "
                 "so mean_gold is null. Pinned revisions and "
                 "hashes: scripts/download_toolret.py. ToolRet "
                 "data is download-only and never vendored.",
        "arms": arms,
    }


class FastBm25:
    """Numpy-accelerated BM25 with identical scoring to
    toolret.Bm25 (weights precomputed from its index), for the
    44,453-tool verification rerun. Ties break by document index,
    zero-score fill in index order, exactly as the reference."""

    def __init__(self, docs):
        import numpy as np
        self._np = np
        ref = toolret.Bm25(docs)
        self.n = ref.n
        self._terms = {}
        for term, postings in ref.postings.items():
            idx = np.array([i for i, _ in postings], dtype=np.int64)
            weights = np.array([
                ref.idf[term] * f * 2.2 / (
                    f + 1.2 * (0.25 + 0.75 * ref.doc_len[i]
                               / ref.avg_len))
                for i, f in postings])
            self._terms[term] = (idx, weights)

    def rank(self, query, k):
        np = self._np
        scores = np.zeros(self.n)
        for term in set(toolret.tokens(query)):
            entry = self._terms.get(term)
            if entry is not None:
                idx, weights = entry
                scores[idx] += weights
        positive = np.flatnonzero(scores > 0)
        order = positive[np.lexsort((positive, -scores[positive]))]
        ranked = [int(i) for i in order[:k]]
        if len(ranked) < k:
            seen = set(ranked)
            ranked.extend(i for i in range(self.n)
                          if i not in seen)
        return ranked[:k]


def _verification(name, status, **extra):
    entry = {"check": name, "status": status}
    entry.update(extra)
    return entry


def verify_mcpatlas_bm25(root):
    schemas_file = root / "data/mcpatlas/schemas.json"
    if not schemas_file.exists():
        return _verification(
            "mcpatlas_bm25_331", "unavailable",
            reason="data/mcpatlas/schemas.json not present "
                   "(harvested locally, gitignored); run "
                   "scripts/download_mcpatlas.py and "
                   "scripts/harvest_mcpatlas_schemas.py first")
    import mcpatlas
    digest = core.sha256_file(schemas_file)
    recorded = json.loads(
        (root / "data/mcpatlas_baselines.json").read_text(encoding="utf-8"))
    schemas = json.loads(schemas_file.read_text(encoding="utf-8"))
    tools = []
    for server, server_tools in sorted(schemas.items()):
        for t in server_tools:
            tools.append({"id": f"{server}_{t['name']}",
                          "server": server, "name": t["name"],
                          "description": t.get("description") or "",
                          "inputSchema": t.get("inputSchema") or {}})
    tools.sort(key=lambda t: t["id"])
    tasks = json.loads(
        (root / "data/mcpatlas_tasks.json").read_text(encoding="utf-8"))["tasks"]
    split = json.loads((root / "data/mcpatlas_split.json").read_text(encoding="utf-8"))
    test = [t for t in tasks if t["id"] in set(split["test"])]
    bm25 = toolret.Bm25([mcpatlas.tool_text(t) for t in tools])
    ids = [t["id"] for t in tools]
    rankings = {t["id"]: [ids[i] for i in bm25.rank(t["prompt"],
                                                    TOP_K)]
                for t in test}
    token_of = {t["id"]: math.ceil(
        len(mcpatlas.schema_text(t).encode()) / 4) for t in tools}
    metrics = core.evaluate_rankings(
        rankings, {t["id"]: set(t["gold"]) for t in test}, token_of)
    rec = recorded["settings"]["prompt_only"]["bm25"]["test"]
    return _verification(
        "mcpatlas_bm25_331", "newly_run",
        schema_snapshot_sha256=digest,
        snapshot_matches_recorded=(
            digest == recorded["schema_snapshot_sha256"]),
        pool_tools=len(tools), metrics=metrics,
        recorded_recall_at_10=rec["recall@10"],
        delta_recall_at_10=round(
            metrics["recall_at_10"] - rec["recall@10"], 4),
        recorded_completeness_at_20=rec["completeness@20"],
        delta_completeness_at_20=round(
            metrics["completeness_at_20"]
            - rec["completeness@20"], 4),
        note="tokens use the ceil(bytes/4) estimator here, not "
             "the recorded tiktoken counts; not compared")


def verify_toolret_bm25(root):
    queries_file = root / "data/toolret/queries.jsonl"
    tools_file = root / "data/toolret/tools.jsonl"
    if not (queries_file.exists() and tools_file.exists()):
        return _verification(
            "toolret_bm25_44453", "unavailable",
            reason="data/toolret/*.jsonl not present (download-"
                   "only, never vendored); run "
                   "scripts/download_toolret.py first")
    tools = [json.loads(line)
             for line in tools_file.read_text(encoding="utf-8").splitlines()]
    queries = [json.loads(line)
               for line in queries_file.read_text(encoding="utf-8").splitlines()]
    split = json.loads((root / "data/toolret_split.json").read_text(encoding="utf-8"))
    test_ids = set(split["test"])
    test = [q for q in queries if q["id"] in test_ids]
    bm25 = FastBm25([t["documentation"] for t in tools])
    ids = [t["id"] for t in tools]
    rankings = {q["id"]: [ids[i] for i in bm25.rank(q["query"],
                                                    TOP_K)]
                for q in test}
    token_of = {t["id"]: math.ceil(
        len(t["documentation"].encode()) / 4) for t in tools}
    metrics = core.evaluate_rankings(
        rankings,
        {q["id"]: set(toolret.parse_labels(q["labels"]))
         for q in test},
        token_of)
    recorded = json.loads(
        (root / "data/toolret_baselines.json").read_text(encoding="utf-8"))
    rec = recorded["settings"]["query_only"]["bm25"]["test"]
    return _verification(
        "toolret_bm25_44453", "newly_run",
        pool_tools=len(tools), metrics=metrics,
        recorded_recall_at_10=rec["recall@10"],
        delta_recall_at_10=round(
            metrics["recall_at_10"] - rec["recall@10"], 4),
        recorded_completeness_at_10=rec["completeness@10"],
        delta_completeness_at_10=round(
            metrics["completeness_at_10"]
            - rec["completeness@10"], 4),
        recorded_tokens_at_10=rec["doc_tokens@10"],
        note="numpy-accelerated BM25, scoring identical to "
             "scripts/toolret.py Bm25 (equivalence unit-tested)")
