# Copyright 2026 Karan Gehlod / TheProdSDE
# SPDX-License-Identifier: Apache-2.0
"""Cold-lane failure analysis on MCP-Atlas DEV only (Phase D follow-up).

Frozen test is never scored here: dev clause embeddings are the
prefix of the Phase D cache (run_phase_d embeds dev+test in that
order), and only that prefix is read. No usage history anywhere.

Reproduces the frozen cold config (Qwen clause-max + discovery
boost 0.10/top-20), breaks failures down by gold type / namespace /
multi-gold completeness / clause decomposition, sweeps principled
variants (discovery boost & quota, score normalisation, BM25
hybrid weights, per-clause quota vs clause-max, namespace MMR),
and bootstrap-checks the recommended candidate against frozen.

Recommended frozen candidate (dev-tuned, to be confirmed once on
test): decompose on sentence / semicolon / comma boundaries
(min 4 words, cap 8 incl. full prompt), clause-max Qwen
+ 0.03 * minmax(BM25 full prompt), then entrypoint boost
+0.10 discovery / +0.05 search for namespaces present in the
base top-40, then greedy namespace-MMR re-ranking of the top-20
with penalty 0.01 * max(same-namespace already selected - 1, 0).
Dev: R@10 0.379 / R@20 0.518 / C@20 0.120 vs frozen
0.346 / 0.434 / 0.093. Entrypoint-ness here is derived from tool
names via phasec.gold_type, as in run_phase_d; the package takes
explicit metadata instead.

Usage: python3 scripts/analyze_cold_dev.py [--clause-variants]
--clause-variants additionally embeds the new dev clause texts
(fastembed, cached as npz next to the Phase D cache; ~4 min on
this VM) and evaluates split variants + the recommended
candidate. Without it, only cached-embedding results print.
Needs the Phase D embedding cache in
~/workspace/.toolshortlist-phase-d-cache (see run_phase_d.py).
"""
import collections
import json
import pathlib
import random
import re
import statistics
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))
sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src"))
import numpy as np  # noqa: E402
import phasec  # noqa: E402
from run_mcpatlas_baselines import load  # noqa: E402

from toolshortlist import Catalogue  # noqa: E402
from toolshortlist.bm25 import Bm25Index  # noqa: E402
from toolshortlist.text import index_text  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
CACHE = pathlib.Path.home() / "workspace" / ".toolshortlist-phase-d-cache"


class DevData:
    """Dev tasks, pool metadata, and per-clause score matrices."""

    def __init__(self):
        tasks, self.tools, _ = load()
        split = json.loads((ROOT / "data/mcpatlas_split.json").read_text(encoding="utf-8"))
        by_id = {t["id"]: t for t in tasks}
        self.dev = [by_id[i] for i in split["dev"]]  # dev only
        self.ids = [t["id"] for t in self.tools]
        self.idx = {x: i for i, x in enumerate(self.ids)}
        self.servers = np.array([t["server"] for t in self.tools])
        self.types = np.array([phasec.gold_type(i) for i in self.ids])
        self.subs = [phasec.decompose(t["prompt"]) for t in self.dev]
        self.gold = [np.array([self.idx[g] for g in t["gold"]])
                     for t in self.dev]
        self.qwen = self._clause_sims("qwen3-0.6b-q")
        self.qwen_tool_vecs = np.load(
            next(CACHE.glob("qwen3-0.6b-q-tools-*.npy")))
        n_dev = sum(len(s) for s in self.subs)
        self.qwen_clause_vecs = np.load(
            next(CACHE.glob("qwen3-0.6b-q-clauses-*.npy")))[:n_dev]
        self.bge = self._clause_sims("bge-base")
        self.bm25 = self._bm25_clause_scores()

    def _clause_sims(self, label):
        tool_vecs = np.load(next(CACHE.glob(f"{label}-tools-*.npy")))
        n_dev = sum(len(s) for s in self.subs)
        clause_vecs = np.load(
            next(CACHE.glob(f"{label}-clauses-*.npy")))[:n_dev]
        sims = clause_vecs @ tool_vecs.T
        out, pos = [], 0
        for subs in self.subs:
            out.append(sims[pos:pos + len(subs)])
            pos += len(subs)
        return out

    def _bm25_clause_scores(self):
        catalogue = Catalogue.from_mcp({
            server: [{"name": t["name"],
                      "description": t["description"],
                      "inputSchema": t["inputSchema"]}
                     for t in self.tools if t["server"] == server]
            for server in sorted({t["server"] for t in self.tools})})
        by_key = {(t.namespace, t.name): t for t in catalogue.tools}
        texts = [index_text(by_key[(t["server"], t["name"])])
                 for t in self.tools]
        index = Bm25Index(texts, tie_keys=self.ids)
        out = []
        for subs in self.subs:
            rows = []
            for query in subs:
                row = np.zeros(len(self.ids))
                for i, value in index.scores(query).items():
                    row[i] = value
                rows.append(row)
            out.append(np.array(rows))
        return out


def clause_max(per_task):
    return np.array([m.max(axis=0) for m in per_task])


def orders_of(scores):
    return np.argsort(-scores, axis=1, kind="stable")


def metrics(data, scores=None, orders=None):
    if orders is None:
        orders = orders_of(scores)
    r10, r20, c20 = [], [], []
    for order, gold in zip(orders, data.gold):
        gold_set = set(gold.tolist())
        r10.append(len(gold_set & set(order[:10].tolist())) / len(gold))
        r20.append(len(gold_set & set(order[:20].tolist())) / len(gold))
        c20.append(float(gold_set <= set(order[:20].tolist())))
    return (statistics.mean(r10), statistics.mean(r20),
            statistics.mean(c20))


def show(data, label, scores=None, orders=None):
    r10, r20, c20 = metrics(data, scores, orders)
    print(f"{label:52s} R@10={r10:.4f} R@20={r20:.4f} C@20={c20:.4f}")
    return r10, r20, c20


def entrypoint_boost(data, base, boost_disc, boost_search=0.0, top_n=20):
    """Boost entrypoint tools of namespaces present in base top-N."""
    out = []
    for row in base:
        top_servers = set(data.servers[orders_of(row[None])[0][:top_n]])
        add = np.zeros(len(data.ids))
        for i in range(len(data.ids)):
            if data.servers[i] in top_servers:
                if data.types[i] == "discovery":
                    add[i] = boost_disc
                elif data.types[i] == "search":
                    add[i] = boost_search
        out.append(row + add)
    return np.array(out)


def namespace_mmr(data, scores, lam, free_per_namespace=1, k=20):
    """Greedy top-k: penalty lam per already-selected same-namespace
    tool beyond `free_per_namespace` (0 = plain MMR penalty)."""
    namespaces = sorted(set(data.servers))
    ns_of = np.array([namespaces.index(s) for s in data.servers])
    orders = []
    for row in scores:
        chosen, counts = [], np.zeros(len(namespaces))
        available = np.ones(len(data.ids), bool)
        for _ in range(k):
            penalty = lam * np.maximum(counts[ns_of] - free_per_namespace, 0)
            adjusted = np.where(available, row - penalty, -1e9)
            pick = int(np.argmax(adjusted))
            chosen.append(pick)
            available[pick] = False
            counts[ns_of[pick]] += 1
        rest = [x for x in orders_of(row[None])[0]
                if x not in set(chosen)]
        orders.append(np.array(chosen + rest))
    return np.array(orders)


def minmax_rows(scores):
    lo = scores.min(axis=1, keepdims=True)
    hi = scores.max(axis=1, keepdims=True)
    return (scores - lo) / (hi - lo)


def failure_analysis(data, base, frozen):
    def ranks(scores):
        order = orders_of(scores)
        rank = np.empty_like(order)
        for i in range(len(order)):
            rank[i, order[i]] = np.arange(1, len(data.ids) + 1)
        return rank, order

    rank_f, order_f = ranks(frozen)
    rank_b, order_b = ranks(base)
    gold_ranks = np.concatenate(
        [rank_f[i, g] for i, g in enumerate(data.gold)])
    print(f"\n-- failures: {len(gold_ranks)} dev gold, median frozen "
          f"rank {np.median(gold_ranks):.0f}, "
          f"cum@10/20/50 = "
          f"{[round(float((gold_ranks <= k).mean()), 3) for k in (10, 20, 50)]}")
    for kind in ("discovery", "search", "action"):
        sel = [rank_f[i, g[data.types[g] == kind]]
               for i, g in enumerate(data.gold)
               if (data.types[g] == kind).any()]
        sel_b = [rank_b[i, g[data.types[g] == kind]]
                 for i, g in enumerate(data.gold)
                 if (data.types[g] == kind).any()]
        flat, flat_b = np.concatenate(sel), np.concatenate(sel_b)
        print(f"   {kind:9s} gold={len(flat):3d} microR@10 frozen="
              f"{np.mean(flat <= 10):.3f} base={np.mean(flat_b <= 10):.3f} "
              f"@20 frozen={np.mean(flat <= 20):.3f} "
              f"miss@20={int((flat > 20).sum())}")
    eligible = ineligible = eligible_hits = 0
    boosted_gold = boosted_other = pushed_out = 0
    for i, gold in enumerate(data.gold):
        top_servers = set(data.servers[order_b[i, :20]])
        for x in gold:
            if data.types[x] == "discovery":
                if data.servers[x] in top_servers:
                    eligible += 1
                    eligible_hits += rank_f[i, x] <= 10
                else:
                    ineligible += 1
        gold_set = set(gold.tolist())
        for x in order_f[i, :10]:
            if (data.types[x] == "discovery"
                    and data.servers[x] in top_servers
                    and rank_b[i, x] > 10):
                if x in gold_set:
                    boosted_gold += 1
                else:
                    boosted_other += 1
        pushed_out += sum(1 for x in gold
                          if rank_b[i, x] <= 10 < rank_f[i, x])
    print(f"   discovery gold eligible (server in base top-20): "
          f"{eligible}, hit@10 {eligible_hits}; ineligible: {ineligible}")
    print(f"   boosted into top-10: gold={boosted_gold} "
          f"non-gold={boosted_other}; gold pushed out={pushed_out}")
    print("   top-10 slots by type:",
          dict(collections.Counter(
              data.types[x] for i in range(len(data.dev))
              for x in order_f[i, :10])))
    missing = collections.Counter(
        int((rank_f[i, g] > 20).sum()) for i, g in enumerate(data.gold))
    worst = [int(rank_f[i, g].max()) for i, g in enumerate(data.gold)]
    print(f"   gold missing@20 per task: {dict(sorted(missing.items()))}; "
          f"worst-gold rank median {np.median(worst):.0f}")
    for n_servers in sorted({len(set(data.servers[g]))
                             for g in data.gold}):
        idx = [i for i, g in enumerate(data.gold)
               if len(set(data.servers[g])) == n_servers]
        c20 = statistics.mean(
            set(data.gold[i].tolist()) <= set(order_f[i, :20].tolist())
            for i in idx)
        print(f"   gold namespaces={n_servers}: tasks={len(idx)} "
              f"C@20={c20:.3f}")
    server_gold = collections.Counter()
    server_hits = collections.Counter()
    for i, gold in enumerate(data.gold):
        for x in gold:
            server_gold[data.servers[x]] += 1
            server_hits[data.servers[x]] += rank_f[i, x] <= 10
    worst_servers = sorted(server_gold,
                           key=lambda s: server_hits[s] / server_gold[s])
    print("   lowest-recall gold namespaces (gold>=10):",
          [(s, server_gold[s],
            round(server_hits[s] / server_gold[s], 2))
           for s in worst_servers if server_gold[s] >= 10][:8])
    n_clauses = [len(s) for s in data.subs]
    print(f"   clauses/task {dict(sorted(collections.Counter(n_clauses).items()))}; "
          f"single-query tasks={sum(n == 1 for n in n_clauses)}, "
          f"at cap 6={sum(n == 6 for n in n_clauses)}")


def sweeps(data, base, frozen, bm25_minmax):
    print("\n-- discovery boost x eligibility top-N (R@10/C@20)")
    for top_n in (10, 20, 30, 40):
        cells = []
        for boost in (0.04, 0.07, 0.10, 0.13):
            r10, _, c20 = metrics(
                data, entrypoint_boost(data, base, boost, 0.0, top_n))
            cells.append(f"b{boost}: {r10:.3f}/{c20:.3f}")
        print(f"   topN={top_n:2d} " + "  ".join(cells))
    print("\n-- aggregation / normalisation (+disc 0.10/20)")
    show(data, "full prompt only",
         entrypoint_boost(data, np.array([m[0] for m in data.qwen]), 0.10))
    show(data, "clauses only (no full)",
         entrypoint_boost(data, clause_max(
             [m[1:] if len(m) > 1 else m for m in data.qwen]), 0.10))
    show(data, "clause mean",
         entrypoint_boost(data, np.array(
             [m.mean(axis=0) for m in data.qwen]), 0.10))
    zmax = np.array([((m - m.mean(1, keepdims=True))
                      / m.std(1, keepdims=True)).max(axis=0)
                     for m in data.qwen])
    show(data, "per-clause z-score max (disc boost 1.3 in z units)",
         entrypoint_boost(data, zmax, 1.3))
    logsumexp = np.array([
        m.max(axis=0) + 0.01 * np.log(
            np.exp((m - m.max(axis=0)) / 0.01).sum(axis=0))
        for m in data.qwen])
    show(data, "logsumexp T=0.01", entrypoint_boost(data, logsumexp, 0.10))
    print("\n-- BM25 hybrid: base + lam*minmax(BM25), +disc 0.10/20")
    for lam in (0.0, 0.015, 0.03, 0.05, 0.08):
        show(data, f"lam={lam}",
             entrypoint_boost(data, base + lam * bm25_minmax, 0.10))
    print("\n-- per-clause quota vs clause-max")
    rr_orders = []
    for m in data.qwen:
        rankings = [[data.ids[i] for i in orders_of(row[None])[0]]
                    for row in m]
        merged = phasec.merge_multiquery(rankings, 20)
        rest = [x for x in orders_of(m.max(axis=0)[None])[0]
                if data.ids[x] not in set(merged)]
        rr_orders.append(np.array([data.idx[x] for x in merged] + rest))
    show(data, "round-robin quota (raw clauses)", orders=np.array(rr_orders))
    print("\n-- entrypoint symmetry + namespace MMR (bm lam=0.03)")
    hybrid = base + 0.03 * bm25_minmax
    for top_n in (20, 40):
        entry = entrypoint_boost(data, hybrid, 0.10, 0.05, top_n)
        show(data, f"entry disc.10/search.05 top{top_n}", entry)
        show(data, "  + MMR lam.015 (free=0)",
             orders=namespace_mmr(data, entry, 0.015, free_per_namespace=0))
        show(data, "  + MMR lam.01 (free=1)",
             orders=namespace_mmr(data, entry, 0.01, free_per_namespace=1))


def candidate_check(data, frozen, candidate_orders):
    """Paired bootstrap + 5-fold consistency, candidate vs frozen."""
    def per_task(orders):
        r10 = np.array([len(set(data.gold[i].tolist())
                            & set(orders[i, :10].tolist()))
                        / len(data.gold[i]) for i in range(len(data.dev))])
        c20 = np.array([float(set(data.gold[i].tolist())
                              <= set(orders[i, :20].tolist()))
                        for i in range(len(data.dev))])
        return r10, c20

    base_r10, base_c20 = per_task(orders_of(frozen))
    cand_r10, cand_c20 = per_task(candidate_orders)
    rng = np.random.RandomState(0)
    boot = rng.randint(0, len(data.dev), size=(10000, len(data.dev)))
    for label, diff in (("R@10", cand_r10 - base_r10),
                        ("C@20", cand_c20 - base_c20)):
        samples = diff[boot].mean(axis=1)
        print(f"   candidate-frozen {label}: {diff.mean():+.4f} "
              f"95% CI [{np.percentile(samples, 2.5):+.3f}, "
              f"{np.percentile(samples, 97.5):+.3f}] "
              f"P(>0)={np.mean(samples > 0):.3f}")
    order = list(range(len(data.dev)))
    random.Random(0).shuffle(order)
    folds = [order[i::5] for i in range(5)]
    print("   fold dR@10:",
          [round(float((cand_r10 - base_r10)[f].mean()), 3) for f in folds],
          "fold dC@20:",
          [round(float((cand_c20 - base_c20)[f].mean()), 3) for f in folds])


CLAUSE_VARIANTS = {
    "current (sentence/then, cap6)": (
        r"(?<=[.!?])\s+|;\s+|,\s+(?:and\s+)?then\s+"
        r"|\s+then\s+|,\s+and\s+", 4, 6),
    "sentence-only cap8": (r"(?<=[.!?])\s+|;\s+", 4, 8),
    "comma cap8 (recommended split)": (
        r"(?<=[.!?])\s+|;\s+|,\s+", 4, 8),
    "comma+and cap8 min3": (
        r"(?<=[.!?])\s+|;\s+|,\s+|\s+and\s+", 3, 8),
}


def decompose_variant(prompt, pattern, min_words, cap):
    text = " ".join(prompt.split())
    clauses = [p.strip(" .") for p in re.split(pattern, text)
               if len(p.split()) >= min_words]
    queries = [text]
    for clause in clauses:
        if clause.lower() != text.lower() and clause not in queries:
            queries.append(clause)
    return queries[:cap]


def clause_variant_bases(data):
    """Clause-max base scores per split variant. Embeds only dev
    clause texts missing from the Phase D cache (fastembed)."""
    variants = {
        name: [decompose_variant(t["prompt"], pattern, min_words, cap)
               for t in data.dev]
        for name, (pattern, min_words, cap) in CLAUSE_VARIANTS.items()}
    vec_of, pos = {}, 0
    for subs in data.subs:
        for query in subs:
            vec_of[query] = data.qwen_clause_vecs[pos]
            pos += 1
    cache_file = CACHE / "cold-clause-variants.npz"
    if cache_file.exists():
        saved = np.load(cache_file, allow_pickle=True)
        vec_of.update(dict(zip(saved["texts"].tolist(), saved["vecs"])))
    missing = sorted({q for subs_list in variants.values()
                      for subs in subs_list for q in subs
                      if q not in vec_of})
    if missing:
        from fastembed import TextEmbedding
        prefix = ("Instruct: Given a task description, retrieve "
                  "the tools needed to complete it\nQuery: ")
        embedder = TextEmbedding(
            "Qwen/Qwen3-Embedding-0.6B-Q", threads=2,
            cache_dir=str(pathlib.Path.home()
                          / "workspace" / ".fastembed_cache"))
        vecs = np.array(list(embedder.embed(
            [prefix + q for q in missing], batch_size=32)),
            dtype=np.float32)
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
        vec_of.update(dict(zip(missing, vecs)))
        np.savez(cache_file, texts=np.array(list(vec_of.keys())),
                 vecs=np.array(list(vec_of.values())))
    return {name: clause_max([
        np.array([vec_of[q] for q in subs]) @ data.qwen_tool_vecs.T
        for subs in subs_list])
        for name, subs_list in variants.items()}


def candidate_orders(data, base, bm25_minmax):
    """Recommended pipeline on a clause-max base (see module doc)."""
    return namespace_mmr(
        data,
        entrypoint_boost(data, base + 0.03 * bm25_minmax,
                         0.10, 0.05, top_n=40),
        lam=0.01, free_per_namespace=1)


def main():
    data = DevData()
    base = clause_max(data.qwen)
    frozen = entrypoint_boost(data, base, 0.10, 0.0, 20)
    bm25_minmax = minmax_rows(np.array([m[0] for m in data.bm25]))
    print(f"dev tasks={len(data.dev)} pool={len(data.ids)} "
          f"gold={sum(len(g) for g in data.gold)}")
    show(data, "Qwen clause-max (no boost)", base)
    show(data, "FROZEN Qwen+discovery 0.10/top20", frozen)
    failure_analysis(data, base, frozen)
    sweeps(data, base, frozen, bm25_minmax)
    print("\n-- candidate pipeline, current split (cached embeddings)")
    candidate = candidate_orders(data, base, bm25_minmax)
    show(data, "bm.03 + entry.10/.05 top40 + MMR.01 free1",
         orders=candidate)
    candidate_check(data, frozen, candidate)
    if "--clause-variants" in sys.argv:
        print("\n-- clause split variants (dev embeddings)")
        for name, variant_base in clause_variant_bases(data).items():
            show(data, f"{name} base", variant_base)
            show(data, f"{name} +disc.10/20",
                 entrypoint_boost(data, variant_base, 0.10))
            orders = candidate_orders(data, variant_base, bm25_minmax)
            show(data, f"{name} CANDIDATE pipeline", orders=orders)
            if "recommended" in name:
                candidate_check(data, frozen, orders)


if __name__ == "__main__":
    main()
