#!/usr/bin/env python3
# Copyright 2026 Karan Gehlod / TheProdSDE
# SPDX-License-Identifier: Apache-2.0
"""Head-to-head (DEV ONLY): Anthropic-style BM25 tool-search
REIMPLEMENTATION vs toolshortlist arms, MCP-Atlas dev split (n=150).

No live API. Frozen test is never read for scoring: only dev ids
from the split file are evaluated, and no arm/config was selected
using test outcomes in this harness. Results and losses:
docs/benchmarks/head-to-head-anthropic-bm25.md; committed raw
output: benchmarks/head_to_head/results.json (re-running this
script overwrites it; latency numbers will differ).

Exact local requirements (this is NOT a turnkey portable
benchmark -- the embedding arms depend on a local vector cache
that is not in the repo):

  - numpy (only for the cached-vector embedding arms; imported
    lazily so the fixture tests run without it).
  - data/mcpatlas_tasks.json and data/mcpatlas_split.json in
    this repo (committed aggregates/split).
  - data/mcpatlas/schemas.json -- gitignored harvest output,
    NOT in the repo; regenerate with the scripts in
    docs/results.md (harvest_mcpatlas_schemas.py) or point
    TOOLSHORTLIST_MCPATLAS_SCHEMAS at an existing copy. The
    committed results.json records the sha256 it was run with.
  - The Phase D Qwen vector cache (qwen3-0.6b-q-tools-*.npy,
    qwen3-0.6b-q-clauses-*.npy, cold-clause-variants.npz),
    also not in the repo. Default location is the original
    author's local cache, ~/workspace/.toolshortlist-phase-d-cache;
    set TOOLSHORTLIST_PHASE_D_CACHE to wherever yours lives.
    A cache miss is a hard failure: this harness never embeds
    or downloads.

Arms (same 331-tool corpus, same top_k=20, same token estimator):
  a anthropic_bm25_reimpl : BM25 (k1=1.2, b=0.75, standard values;
    Anthropic does not publish parameters/tokenizer) over the
    DOCUMENTED searched fields -- tool name, description, argument
    names, argument descriptions (platform.claude.com tool-search
    docs, accessed 2027-01-01). Query = task prompt truncated to the
    documented 500-char BM25 query limit. In the real product the
    MODEL writes a natural-language query (and may search repeatedly,
    default limit 5); here the task prompt stands in for that query,
    one search only. That limitation cuts both ways and is stated in
    the results doc.
  a2 anthropic_bm25_reimpl_fullprompt : sensitivity, no truncation.
  b core_bm25_aliases : toolshortlist Router(strategy="bm25"),
    BM25 over full schema text + mechanical schema-derived aliases.
  c cold_recommended : Router + ColdConfig.recommended(), cached
    Qwen3-Embedding-0.6B-Q vectors (no re-embedding, no download).
  d candidate_v2 : Router + ColdConfig.candidate_v2(), same cache.
    Dev number only: its pre-registered frozen-test confirmation
    FAILED (39/350, C@20 0.1114 vs >= 53/350 required;
    docs/benchmarks/candidate-v2-confirmation.md). It stays
    experimental and non-default; do not quote the dev C@20
    0.1533 as test performance.

Tokens: package estimator ceil(utf8_bytes/4) for every arm (tiktoken
not installed in this environment; published flat total 84,659 used
tiktoken cl100k_base -- do not mix the two).
Latency: router/search only, warm index, per-task wall time.
Embedding arms use CACHED query/clause vectors, so query-embedding
time is EXCLUDED (stated wherever latency is quoted); BM25 arms have
no such exclusion. Anthropic arm excludes network/model round-trip.
"""
import hashlib
import json
import os
import pathlib
import random
import statistics
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
import phasec  # noqa: E402  (scripts/phasec.py; gold_type/decompose)

from toolshortlist import Catalogue, ColdConfig, Router, Tool  # noqa: E402
from toolshortlist.bm25 import Bm25Index  # noqa: E402
from toolshortlist.text import decompose_query, index_text, split_name  # noqa: E402

TASKS_FILE = REPO / "data/mcpatlas_tasks.json"
SPLIT_FILE = REPO / "data/mcpatlas_split.json"
# Gitignored harvest output; see module docstring.
SCHEMAS_FILE = pathlib.Path(os.environ.get(
    "TOOLSHORTLIST_MCPATLAS_SCHEMAS",
    REPO / "data/mcpatlas/schemas.json"))
# Local Phase D vector cache, not in the repo; see docstring.
CACHE = pathlib.Path(os.environ.get(
    "TOOLSHORTLIST_PHASE_D_CACHE",
    pathlib.Path.home() / "workspace/.toolshortlist-phase-d-cache"))
TOP_K = 20
TOKEN_BUDGET = 4000  # equal-budget prefix view, all arms
LATENCY_REPEATS = 5
BOOTSTRAP_SEED = 20270101
BOOTSTRAP_N = 10000


def sha256(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def load_corpus():
    for path, hint in (
            (TASKS_FILE, "committed repo data"),
            (SPLIT_FILE, "committed repo data"),
            (SCHEMAS_FILE, "gitignored harvest output; regenerate "
                           "it or set TOOLSHORTLIST_MCPATLAS_SCHEMAS")):
        if not path.exists():
            raise SystemExit(f"missing {path} ({hint}); see the "
                             f"module docstring")
    tasks_doc = json.loads(TASKS_FILE.read_text(encoding="utf-8"))
    split = json.loads(SPLIT_FILE.read_text(encoding="utf-8"))
    schemas = json.loads(SCHEMAS_FILE.read_text(encoding="utf-8"))
    tools = []
    for server, server_tools in sorted(schemas.items()):
        for t in server_tools:
            tools.append({
                "id": f"{server}_{t['name']}", "server": server,
                "name": t["name"],
                "description": t.get("description") or "",
                "inputSchema": t.get("inputSchema") or {},
            })
    tools.sort(key=lambda t: t["id"])
    by_id = {t["id"]: t for t in tasks_doc["tasks"]}
    dev = [by_id[i] for i in split["dev"]]  # dev ONLY; test untouched
    assert len(dev) == 150 and len(tools) == 331, (len(dev), len(tools))
    return tasks_doc, split, dev, tools


def anthropic_doc_text(tool):
    """Documented searched fields only: name, description, argument
    names, argument descriptions. Name = full namespaced id as an MCP
    client would expose it. No alias/use-when enrichment."""
    parts = [" ".join(split_name(tool["id"])), tool["description"]]
    props = (tool["inputSchema"] or {}).get("properties") or {}
    for param, spec in sorted(props.items()):
        parts.append(" ".join(split_name(param)))
        parts.append((spec or {}).get("description") or "")
    return " ".join(p for p in parts if p)


def build_catalogue(tools):
    return Catalogue.from_tools([
        Tool(id=t["id"], name=t["name"], namespace=t["server"],
             description=t["description"],
             input_schema=t["inputSchema"],
             entrypoint_kind=(phasec.gold_type(t["id"])
                              if phasec.gold_type(t["id"])
                              in ("discovery", "search") else ""))
        for t in tools])


def cached_embedder(catalogue, dev, split, tasks_doc):
    """Qwen tool + clause vectors from the Phase D cache, mapped the
    same way scripts/run_cold_candidate.py maps them. Dev clauses
    only are required; missing dev clause = hard failure (no silent
    re-embedding / download)."""
    try:
        import numpy as np
    except ImportError as exc:  # fixture tests must not need numpy
        raise SystemExit(
            "numpy is required for the cached-vector embedding "
            "arms (see module docstring)") from exc
    if not CACHE.is_dir():
        raise SystemExit(
            f"vector cache not found at {CACHE}; set "
            f"TOOLSHORTLIST_PHASE_D_CACHE (see module docstring)")
    tool_vecs = np.load(next(CACHE.glob("qwen3-0.6b-q-tools-*.npy")))
    assert tool_vecs.shape[0] == len(catalogue.tools), tool_vecs.shape
    vec_of = {index_text(tool): tool_vecs[i]
              for i, tool in enumerate(catalogue.tools)}
    # Old Phase D clause cache is ordered dev+test (run_cold_candidate
    # convention); we only consume the dev prefix positions.
    by_id = {t["id"]: t for t in tasks_doc["tasks"]}
    ordered = [by_id[i] for i in split["dev"]]  # dev prefix only
    old_vecs = np.load(next(CACHE.glob("qwen3-0.6b-q-clauses-*.npy")))
    pos = 0
    for task in ordered:
        for query in phasec.decompose(task["prompt"]):
            vec_of[query] = old_vecs[pos]
            pos += 1
    variants = CACHE / "cold-clause-variants.npz"
    if variants.exists():
        saved = np.load(variants, allow_pickle=True)
        vec_of.update(dict(zip(saved["texts"].tolist(), saved["vecs"])))
    cfg = ColdConfig.recommended()
    needed = {q for t in dev for q in decompose_query(
        t["prompt"], max_queries=cfg.max_subqueries,
        min_clause_words=cfg.min_clause_words,
        split_commas=cfg.split_commas)}
    missing = sorted(needed - set(vec_of))
    if missing:
        raise SystemExit(f"{len(missing)} dev clause vectors missing "
                         f"from cache; refusing to embed/download")
    print(f"cache: {len(needed)} dev clause texts, all present")

    class CachedEmbedder:
        def __call__(self, texts):
            return [vec_of[t].tolist() for t in texts]

        def embed_query(self, query):
            return vec_of[query].tolist()

    return CachedEmbedder()


def metrics(ranked_ids, gold, token_of):
    gold = set(gold)
    row = {}
    for k in (5, 10, 20):
        row[f"recall@{k}"] = len(set(ranked_ids[:k]) & gold) / len(gold)
        row[f"completeness@{k}"] = float(gold <= set(ranked_ids[:k]))
        row[f"schema_tokens@{k}"] = sum(token_of[t] for t in ranked_ids[:k])
    # Equal token-budget prefix: take ranked tools while they fit.
    spent, kept = 0, []
    for tid in ranked_ids:
        if spent + token_of[tid] > TOKEN_BUDGET:
            continue
        kept.append(tid)
        spent += token_of[tid]
    row[f"recall@budget{TOKEN_BUDGET}"] = len(set(kept) & gold) / len(gold)
    row[f"completeness@budget{TOKEN_BUDGET}"] = float(gold <= set(kept))
    row[f"kept@budget{TOKEN_BUDGET}"] = len(kept)
    return row


def percentile(values, q):
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(round(q / 100 * (len(s) - 1)))))
    return s[idx]


def run_arm(name, rank_fn, dev, token_of, latency_repeats=LATENCY_REPEATS):
    """rank_fn(prompt)->ranked ids (top TOP_K). Determinism: run the
    full dev set twice, assert identical rankings; latency from
    LATENCY_REPEATS passes after one warmup pass."""
    rankings = {t["id"]: rank_fn(t["prompt"]) for t in dev}
    again = {t["id"]: rank_fn(t["prompt"]) for t in dev}
    assert rankings == again, f"{name}: non-deterministic rankings"
    for t in dev:  # warmup already done above; time repeats
        rank_fn(t["prompt"])
    # Min-of-repeats per task: this VM runs parallel lanes, and raw
    # wall-clock tails showed 30ms+ contention spikes even on the
    # sub-ms BM25 arm. Min per task estimates uncontended cost;
    # n = tasks. Tail percentiles are therefore optimistic bounds,
    # not serving-tail measurements (see results doc).
    lat_ms = []
    for t in dev:
        best = None
        for _ in range(latency_repeats):
            t0 = time.perf_counter()
            rank_fn(t["prompt"])
            dt = (time.perf_counter() - t0) * 1000
            best = dt if best is None else min(best, dt)
        lat_ms.append(best)
    rows = [metrics(rankings[t["id"]], t["gold"], token_of) for t in dev]
    agg = {m: round(statistics.mean(r[m] for r in rows), 4) for m in rows[0]}
    agg["complete_tasks@20"] = int(sum(r["completeness@20"] for r in rows))
    agg["tasks"] = len(rows)
    agg["latency_ms"] = {
        "n": len(lat_ms),
        "p50": round(percentile(lat_ms, 50), 3),
        "p99": round(percentile(lat_ms, 99), 3),
        "mean": round(statistics.mean(lat_ms), 3),
        "max": round(max(lat_ms), 3),
    }
    print(f"{name}: R@5={agg['recall@5']} R@10={agg['recall@10']} "
          f"R@20={agg['recall@20']} C@20={agg['completeness@20']} "
          f"({agg['complete_tasks@20']}/150) "
          f"tok@20={agg['schema_tokens@20']:.0f} "
          f"p50={agg['latency_ms']['p50']}ms p99={agg['latency_ms']['p99']}ms")
    return agg, rows, rankings


def paired_bootstrap(rows_a, rows_b, key):
    """Mean per-task diff (b-a) with percentile CI, paired resample."""
    diffs = [b[key] - a[key] for a, b in zip(rows_a, rows_b)]
    rng = random.Random(BOOTSTRAP_SEED)
    n = len(diffs)
    means = sorted(
        statistics.mean(diffs[rng.randrange(n)] for _ in range(n))
        for _ in range(BOOTSTRAP_N))
    return {
        "mean_diff": round(statistics.mean(diffs), 4),
        "ci95": [round(means[int(0.025 * BOOTSTRAP_N)], 4),
                 round(means[int(0.975 * BOOTSTRAP_N)], 4)],
        "tasks_b_better": sum(d > 0 for d in diffs),
        "tasks_a_better": sum(d < 0 for d in diffs),
        "tasks_tied": sum(d == 0 for d in diffs),
    }


def main():
    tasks_doc, split, dev, tools = load_corpus()
    catalogue = build_catalogue(tools)
    token_of = {t.id: t.schema_tokens for t in catalogue.tools}
    tool_ids = [t["id"] for t in tools]
    assert set(tool_ids) == set(token_of)

    anthro_index = Bm25Index([anthropic_doc_text(t) for t in tools],
                             tie_keys=tool_ids)

    def anthro(prompt, truncate=True):
        q = prompt[:500] if truncate else prompt
        return [tool_ids[i] for i, _ in anthro_index.rank(q)][:TOP_K]

    core_router = Router(catalogue, strategy="bm25")
    embedder = cached_embedder(catalogue, dev, split, tasks_doc)
    cold_router = Router(catalogue, embedder=embedder,
                         cold_config=ColdConfig.recommended())
    v2_router = Router(catalogue, embedder=embedder,
                       cold_config=ColdConfig.candidate_v2())

    arms = {}
    rows_by_arm = {}
    for name, fn, repeats in [
        ("anthropic_bm25_reimpl",
         lambda p: anthro(p, truncate=True), LATENCY_REPEATS),
        ("anthropic_bm25_reimpl_fullprompt",
         lambda p: anthro(p, truncate=False), LATENCY_REPEATS),
        ("core_bm25_aliases",
         lambda p: list(core_router.route(p, top_k=TOP_K).ids),
         LATENCY_REPEATS),
        # Pure-Python cold ranking: min-of-2 per task (n=150).
        ("cold_recommended",
         lambda p: list(cold_router.route(p, top_k=TOP_K).ids), 2),
        ("candidate_v2",
         lambda p: list(v2_router.route(p, top_k=TOP_K).ids), 2),
    ]:
        agg, rows, _ = run_arm(name, fn, dev, token_of,
                               latency_repeats=repeats)
        arms[name] = agg
        rows_by_arm[name] = rows

    base = rows_by_arm["anthropic_bm25_reimpl"]
    comparisons = {
        name: {key: paired_bootstrap(base, rows_by_arm[name], key)
               for key in ("recall@10", "completeness@20")}
        for name in rows_by_arm if name != "anthropic_bm25_reimpl"
    }

    results = {
        "benchmark": "head-to-head vs Anthropic-style BM25 tool search "
                     "(REIMPLEMENTATION, not the Anthropic API)",
        "split": "MCP-Atlas DEV only (n=150); frozen test not scored, "
                 "not used for any selection in this harness",
        "corpus": {
            "tools": len(tools),
            "servers": len({t["server"] for t in tools}),
            "source": tasks_doc["source"],
            "dataset_revision": tasks_doc["dataset_revision"],
            "gold": tasks_doc["gold"],
            "flat_schema_tokens_estimator": sum(token_of.values()),
            "token_estimator": "ceil(utf8_bytes/4) (package estimator; "
                               "tiktoken unavailable here)",
            "tasks_file": str(TASKS_FILE), "tasks_sha256": sha256(TASKS_FILE),
            "split_file": str(SPLIT_FILE), "split_sha256": sha256(SPLIT_FILE),
            "schemas_file": str(SCHEMAS_FILE),
            "schemas_sha256": sha256(SCHEMAS_FILE),
            "split_seed": split["seed"],
        },
        "protocol": {
            "top_k": TOP_K,
            "token_budget_prefix": TOKEN_BUDGET,
            "latency": "min-of-repeats per task (BM25 arms x5, embedding arms x2), n=tasks; optimistic bound under VM contention, not a serving tail",
            "bootstrap": {"seed": BOOTSTRAP_SEED, "n": BOOTSTRAP_N,
                          "paired_vs": "anthropic_bm25_reimpl"},
            "anthropic_arm": "BM25 k1=1.2 b=0.75 (assumed standard; "
                             "unpublished by Anthropic) over documented "
                             "fields name+description+argument names+"
                             "argument descriptions; query=task prompt "
                             "truncated to documented 500-char limit; "
                             "ONE search (product: model-written query, "
                             "may search repeatedly, default limit 5)",
            "embedding_arms": "cached Qwen3-Embedding-0.6B-Q vectors; "
                              "latency EXCLUDES query embedding",
        },
        "arms": arms,
        "paired_vs_anthropic_reimpl": comparisons,
        "published_dev_reference": {
            "cold_recommended": {"recall@10": 0.3785, "recall@20": 0.5176,
                                 "completeness@20": 0.12},
            "candidate_v2": {"recall@10": 0.3917, "recall@20": 0.5184,
                             "completeness@20": 0.1533},
            "note": "from ColdConfig docstrings / mcpatlas_cold_candidate"
                    ".json; harness must reproduce these on dev",
        },
    }
    out = HERE / "results.json"
    out.write_text(json.dumps(results, indent=1), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
