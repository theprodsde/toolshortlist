# Copyright 2026 Karan Gehlod / TheProdSDE
# SPDX-License-Identifier: Apache-2.0
"""Phase D: surpass-the-bar experiment (docs/mcpatlas-phase-d.md).

Frozen split: tune on dev (150), report test (350) once.
Arms, all no-LLM, prompt-only, clause-max aggregation:
- bge-base package index text
- Qwen3-Embedding-0.6B-Q package index text
- each + discovery-entrypoint boost (entrypoints derived in this
  harness from tool names; the package takes explicit metadata)
- Qwen + discovery + usage history trained on DEV episodes only
  (prior + co-occurrence), applied to test; dev number for the
  history arm is 5-fold cross-validated within dev.
History is a separate, disclosed arm: a frequency prior alone
scores above cold retrieval on this benchmark (trajectory reuse),
so it must never be blended into the cold-start headline.
Embeddings are cached under /tmp (hash-keyed); dataset schemas
stay in gitignored data/mcpatlas/.
"""
import hashlib
import json
import pathlib
import random
import statistics
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).parent))
sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src"))
import numpy as np  # noqa: E402
import phasec  # noqa: E402
from run_mcpatlas_baselines import load  # noqa: E402

from toolshortlist import Catalogue  # noqa: E402
from toolshortlist.text import index_text  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
CACHE = pathlib.Path.home() / "workspace" / ".toolshortlist-phase-d-cache"
MODELS = {
    "bge-base": ("BAAI/bge-base-en-v1.5",
                 "Represent this sentence for searching "
                 "relevant passages: "),
    "qwen3-0.6b-q": ("Qwen/Qwen3-Embedding-0.6B-Q",
                     "Instruct: Given a task description, "
                     "retrieve the tools needed to complete it\n"
                     "Query: "),
}
DISC_TOP_N, DISC_BOOST = 20, 0.10
PRIOR_W, COOC_W = 0.03, 0.03


def embed_cached(label, model, texts, prefix=""):
    CACHE.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(
        (model + prefix + "\n".join(texts)).encode()).hexdigest()[:16]
    path = CACHE / f"{label}-{key}.npy"
    if path.exists():
        return np.load(path)
    from fastembed import TextEmbedding
    embedder = TextEmbedding(
        model, threads=2,
        cache_dir=str(pathlib.Path.home() / "workspace"
                      / ".fastembed_cache"))
    vecs = np.array(list(embedder.embed(
        [prefix + t for t in texts], batch_size=32)),
        dtype=np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    np.save(path, vecs)
    return vecs


def clause_max(scores, subqueries):
    out, idx = [], 0
    for qs in subqueries:
        out.append(scores[idx:idx + len(qs)].max(axis=0))
        idx += len(qs)
    return np.array(out)


def evaluate(scores, tasks, ids):
    rows = []
    for row, task in zip(scores, tasks):
        ranked = [ids[i] for i in np.argsort(-row)]
        gold = set(task["gold"])
        rows.append({
            "recall@10": len(set(ranked[:10]) & gold) / len(gold),
            "recall@20": len(set(ranked[:20]) & gold) / len(gold),
            "completeness@20": float(gold <= set(ranked[:20])),
        })
    return {m: round(statistics.mean(r[m] for r in rows), 4)
            for m in rows[0]} | {"tasks": len(rows)}


def discovery_boost(scores, tools, ids):
    servers = np.array([t["server"] for t in tools])
    is_disc = np.array([phasec.gold_type(i) == "discovery"
                        for i in ids])
    out = []
    for row in scores:
        top_servers = set(servers[np.argsort(-row)[:DISC_TOP_N]])
        out.append(row + np.array([
            DISC_BOOST if is_disc[i] and servers[i] in top_servers
            else 0.0 for i in range(len(ids))]))
    return np.array(out)


def history_scores(base, train_tasks, ids, seed_top=10):
    """Prior + co-occurrence from train episodes only."""
    idx = {x: i for i, x in enumerate(ids)}
    freq = np.zeros(len(ids))
    cooc = np.zeros((len(ids), len(ids)))
    for task in train_tasks:
        gold = [idx[g] for g in task["gold"] if g in idx]
        for a in gold:
            freq[a] += 1
            for b in gold:
                if a != b:
                    cooc[a, b] += 1
    prior = np.log1p(freq)
    out = []
    for row in base:
        seeds = np.argsort(-(row + PRIOR_W * prior))[:seed_top]
        out.append(row + PRIOR_W * prior +
                   COOC_W * np.log1p(cooc[seeds].sum(axis=0)))
    return np.array(out)


def main():
    only = sys.argv[1] if len(sys.argv) > 1 else None
    tasks, tools, snapshot_sha = load()
    split = json.loads((ROOT / "data/mcpatlas_split.json").read_text(encoding="utf-8"))
    by_id = {t["id"]: t for t in tasks}
    dev = [by_id[i] for i in split["dev"]]
    test = [by_id[i] for i in split["test"]]
    ids = [t["id"] for t in tools]
    catalogue = Catalogue.from_mcp({
        server: [{"name": t["name"],
                  "description": t["description"],
                  "inputSchema": t["inputSchema"]}
                 for t in tools if t["server"] == server]
        for server in sorted({t["server"] for t in tools})})
    by_key = {(t.namespace, t.name): t for t in catalogue.tools}
    index_texts = [index_text(by_key[(t["server"], t["name"])])
                   for t in tools]
    all_tasks = dev + test
    subqueries = [phasec.decompose(t["prompt"]) for t in all_tasks]
    flat = [q for qs in subqueries for q in qs]
    results = {"bar": {"recall@10": 0.35, "completeness@20": 0.15},
               "pool_tools": len(tools), "arms": {}}
    for label, (model, prefix) in MODELS.items():
        if only and label != only:
            continue
        started = time.time()
        tool_vecs = embed_cached(f"{label}-tools", model,
                                 index_texts)
        query_vecs = embed_cached(f"{label}-clauses", model,
                                  flat, prefix)
        scores = clause_max(query_vecs @ tool_vecs.T, subqueries)
        dev_scores, test_scores = scores[:len(dev)], scores[len(dev):]
        arms = {
            label: (dev_scores, test_scores),
            f"{label}+discovery": (
                discovery_boost(dev_scores, tools, ids),
                discovery_boost(test_scores, tools, ids)),
        }
        if label == "qwen3-0.6b-q":
            # History arm: dev = 5-fold CV within dev,
            # test = trained on all dev episodes.
            base_dev = arms[f"{label}+discovery"][0]
            rng = random.Random(0)
            order = list(range(len(dev)))
            rng.shuffle(order)
            folds = [order[i::5] for i in range(5)]
            cv = np.zeros_like(base_dev)
            for fold in folds:
                fold_set = set(fold)
                train = [dev[i] for i in range(len(dev))
                         if i not in fold_set]
                cv[fold] = history_scores(base_dev[fold], train, ids)
            arms[f"{label}+discovery+history"] = (
                cv,
                history_scores(arms[f"{label}+discovery"][1],
                               dev, ids))
        for name, (d_scores, t_scores) in arms.items():
            entry = {"dev": evaluate(d_scores, dev, ids),
                     "test": evaluate(t_scores, test, ids)}
            results["arms"][name] = entry
            print(name, "dev", entry["dev"], "test", entry["test"],
                  flush=True)
        print(label, f"{time.time() - started:.0f}s", flush=True)
    out = ROOT / "data" / "mcpatlas_phase_d.json"
    if out.exists():
        prior = json.loads(out.read_text(encoding="utf-8"))
        prior["arms"].update(results["arms"])
        results = prior
    out.write_text(json.dumps(results, indent=1))
    print("wrote", out.name)


if __name__ == "__main__":
    main()
