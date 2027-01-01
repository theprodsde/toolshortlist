# Copyright 2026 Karan Gehlod / TheProdSDE
# SPDX-License-Identifier: Apache-2.0
"""One frozen-test confirmation of the cold candidate pipeline.

Candidate was tuned on MCP-Atlas DEV only (scripts/
analyze_cold_dev.py: dev R@10 0.3785 / C@20 0.120 vs frozen
0.3457 / 0.0933). This script scores it ONCE on the frozen test
split through the actual package Router + ColdConfig.recommended,
using cached Qwen3-Embedding-0.6B-Q vectors (embedding only the
new comma-clause test texts, cached). Entrypoint kind is derived
from tool names in this harness (phasec.gold_type), as in Phase D;
the package itself takes explicit metadata. No usage history.

Refuses to re-run if data/mcpatlas_cold_candidate.json exists,
so the test number cannot be silently re-rolled.
"""
import json
import pathlib
import statistics
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))
sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src"))
import numpy as np  # noqa: E402
import phasec  # noqa: E402
from run_mcpatlas_baselines import load  # noqa: E402

from toolshortlist import Catalogue, ColdConfig, Router, Tool  # noqa
from toolshortlist.text import decompose_query, index_text  # noqa

ROOT = pathlib.Path(__file__).resolve().parents[1]
CACHE = pathlib.Path.home() / "workspace" / ".toolshortlist-phase-d-cache"
PREFIX = ("Instruct: Given a task description, retrieve "
          "the tools needed to complete it\nQuery: ")
OUT = ROOT / "data/mcpatlas_cold_candidate.json"


def main():
    if OUT.exists():
        raise SystemExit(f"{OUT.name} exists; test already "
                         "confirmed once, refusing to re-run")
    tasks, tools, _ = load()
    split = json.loads((ROOT / "data/mcpatlas_split.json").read_text(encoding="utf-8"))
    by_id = {t["id"]: t for t in tasks}
    dev = [by_id[i] for i in split["dev"]]
    test = [by_id[i] for i in split["test"]]

    catalogue = Catalogue.from_tools([
        Tool(id=t["id"], name=t["name"], namespace=t["server"],
             description=t["description"],
             input_schema=t["inputSchema"],
             entrypoint_kind=(phasec.gold_type(t["id"])
                              if phasec.gold_type(t["id"])
                              in ("discovery", "search") else ""))
        for t in tools])
    tool_vecs = np.load(next(CACHE.glob("qwen3-0.6b-q-tools-*.npy")))
    vec_of = {index_text(tool): tool_vecs[i]
              for i, tool in enumerate(catalogue.tools)}

    # Clause vectors already cached: Phase D old-split clauses
    # (dev+test order) + dev comma variants.
    old_subs = [phasec.decompose(t["prompt"]) for t in dev + test]
    old_vecs = np.load(next(CACHE.glob("qwen3-0.6b-q-clauses-*.npy")))
    pos = 0
    for subs in old_subs:
        for query in subs:
            vec_of[query] = old_vecs[pos]
            pos += 1
    variants = CACHE / "cold-clause-variants.npz"
    if variants.exists():
        saved = np.load(variants, allow_pickle=True)
        vec_of.update(dict(zip(saved["texts"].tolist(),
                               saved["vecs"])))
    test_cache = CACHE / "cold-test-clauses.npz"
    if test_cache.exists():
        saved = np.load(test_cache, allow_pickle=True)
        vec_of.update(dict(zip(saved["texts"].tolist(),
                               saved["vecs"])))

    cfg = ColdConfig.recommended()
    subqueries = [decompose_query(
        t["prompt"], max_queries=cfg.max_subqueries,
        min_clause_words=cfg.min_clause_words,
        split_commas=cfg.split_commas) for t in test]
    missing = sorted({q for subs in subqueries for q in subs
                      if q not in vec_of})
    print(f"test tasks={len(test)} clauses="
          f"{sum(len(s) for s in subqueries)} missing={len(missing)}")
    if missing:
        from fastembed import TextEmbedding
        embedder = TextEmbedding(
            "Qwen/Qwen3-Embedding-0.6B-Q", threads=2,
            cache_dir=str(pathlib.Path.home()
                          / "workspace" / ".fastembed_cache"))
        vecs = np.array(list(embedder.embed(
            [PREFIX + q for q in missing], batch_size=32)),
            dtype=np.float32)
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
        vec_of.update(dict(zip(missing, vecs)))
        np.savez(test_cache, texts=np.array(missing), vecs=vecs)

    class CachedEmbedder:
        def __call__(self, texts):
            return [vec_of[t].tolist() for t in texts]

        def embed_query(self, query):
            return vec_of[query].tolist()

    router = Router(catalogue, embedder=CachedEmbedder(),
                    cold_config=cfg)
    rows = []
    for task in test:
        result = router.route(task["prompt"], top_k=20)
        ranked = list(result.ids)
        gold = set(task["gold"])
        rows.append({
            "recall@10": len(set(ranked[:10]) & gold) / len(gold),
            "recall@20": len(set(ranked[:20]) & gold) / len(gold),
            "completeness@20": float(gold <= set(ranked[:20])),
        })
    metrics = {m: round(statistics.mean(r[m] for r in rows), 4)
               for m in rows[0]} | {"tasks": len(rows)}
    print("cold candidate test", metrics)
    OUT.write_text(json.dumps({
        "config": "ColdConfig.recommended (comma decomposition "
                  "min4 cap8, clause-max + 0.03 minmax BM25, "
                  "discovery +0.10 / search +0.05 top-40, "
                  "namespace-MMR 0.01 free1 top20)",
        "dev": {"recall@10": 0.3785, "recall@20": 0.5176,
                "completeness@20": 0.120, "tasks": 150},
        "test": metrics,
        "frozen_test_reference": {"recall@10": 0.328,
                                  "completeness@20": 0.071},
        "bar": {"recall@10": 0.35, "completeness@20": 0.15},
    }, indent=1))
    print("wrote", OUT.name)


if __name__ == "__main__":
    main()
