# Copyright 2026 Karan Gehlod / TheProdSDE
# SPDX-License-Identifier: Apache-2.0
"""Phase 2 baselines (docs/hard-slice.md protocol).

Strategies over the combined 598-tool catalogue, evaluated on
queries_dev + queries_hard_dev ONLY (held-out sets are never read
here): flat, BM25 top-k, namespace tag-overlap top-1/2/3 namespaces
(stage-wise), TF-IDF+SVD (LSA) embedding top-k, random top-10
negative control. Writes data/baselines_dev.json (aggregates + raw
per-query rankings) and the tables in docs/phase2-baselines.md,
preserving any human interpretation between the markers.

LSA is a corpus-only embedding: words absent from catalogue text
have no representation. It is not a pretrained neural embedding.
"""
import collections
import hashlib
import json
import logging
import math
import pathlib
import random
import re
import statistics
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
log = logging.getLogger(__name__)
SEED = 20261221


def tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def tool_text(tool):
    return " ".join([tool["name"].replace("_", " "),
                     tool["namespace_path"].replace("/", " "),
                     tool["description"], " ".join(tool["tags"])])


def recall_at(ranked_indices, expected_indices):
    if not expected_indices:
        return 0.0
    return len(set(ranked_indices) & expected_indices) / len(expected_indices)


def _percentile(values, pct):
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = min(len(ordered) - 1, math.ceil(pct / 100 * len(ordered)) - 1)
    return ordered[max(0, rank)]


class Bm25Index:
    """BM25 (k1=1.2, b=0.75) over tool text, deterministic ties."""

    def __init__(self, tools):
        self.tools = tools
        self.docs = [tokens(tool_text(t)) for t in tools]
        self.doc_tf = [collections.Counter(d) for d in self.docs]
        self.avg_len = statistics.mean(len(d) for d in self.docs)
        df = collections.Counter()
        for doc in self.docs:
            df.update(set(doc))
        n = len(self.docs)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5))
                    for w, c in df.items()}

    def scores(self, query):
        query_terms = set(tokens(query))
        out = []
        for tf, doc in zip(self.doc_tf, self.docs):
            score = 0.0
            for term in query_terms:
                freq = tf.get(term, 0)
                if freq:
                    score += self.idf.get(term, 0.0) * freq * 2.2 / (
                        freq + 1.2 * (0.25 + 0.75 * len(doc) / self.avg_len))
            out.append(score)
        return out

    def rank(self, query):
        scores = self.scores(query)
        return sorted(range(len(self.tools)),
                      key=lambda i: (-scores[i], self.tools[i]["id"]))


class NamespaceRouter:
    """Rank namespace paths by tag/name token overlap; load all tools
    in the top namespaces (the Phase 1 probe's strategy, kept as the
    honest namespace baseline)."""

    def __init__(self, tools):
        self.tools = tools
        self.by_namespace = collections.defaultdict(list)
        for i, tool in enumerate(tools):
            self.by_namespace[tool["namespace_path"]].append(i)
        self.profile = {}
        for ns, indices in self.by_namespace.items():
            words = set(tokens(ns.replace("/", " ")))
            for i in indices:
                words.update(tokens(" ".join(tools[i]["tags"])))
            self.profile[ns] = words

    def rank_namespaces(self, query):
        query_terms = set(tokens(query))
        return sorted(self.by_namespace,
                      key=lambda ns: (-len(query_terms & self.profile[ns]),
                                      ns))

    def route(self, query, top_namespaces):
        chosen = self.rank_namespaces(query)[:top_namespaces]
        loaded = [i for ns in chosen for i in self.by_namespace[ns]]
        return chosen, loaded

    def index_tokens_estimate(self):
        """Capability-index size: namespace names + profile tags,
        same ceil(bytes/4) estimator as schema tokens."""
        payload = json.dumps(
            {ns: sorted(words) for ns, words in sorted(self.profile.items())},
            sort_keys=True)
        return math.ceil(len(payload.encode()) / 4)

    def top_level_index_tokens_estimate(self):
        """Same estimate for a top-level-only index (26 roots)."""
        profile = collections.defaultdict(set)
        for tool in self.tools:
            top = tool["namespace_path"].split("/")[0]
            profile[top].add(top)
            profile[top].update(tool["tags"])
        payload = json.dumps(
            {ns: sorted(words) for ns, words in sorted(profile.items())},
            sort_keys=True)
        return math.ceil(len(payload.encode()) / 4)


class LsaIndex:
    """TF-IDF + truncated SVD cosine retrieval (corpus-only)."""

    def __init__(self, tools, dims=64):
        import numpy as np  # optional dependency, loud if missing
        self._np = np
        self.tools = tools
        docs = [tokens(tool_text(t)) for t in tools]
        vocab = sorted({w for doc in docs for w in doc})
        self.vocab_index = {w: i for i, w in enumerate(vocab)}
        df = collections.Counter()
        for doc in docs:
            df.update(set(doc))
        n = len(docs)
        self.idf = np.array([math.log(1 + n / (1 + df[w])) for w in vocab])
        matrix = np.zeros((n, len(vocab)))
        for row, doc in enumerate(docs):
            for word, count in collections.Counter(doc).items():
                matrix[row, self.vocab_index[word]] = (
                    (1 + math.log(count)) * self.idf[self.vocab_index[word]])
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        matrix = matrix / np.where(norms == 0, 1, norms)
        # Deterministic SVD; sign convention fixed by numpy LAPACK.
        u, s, vt = np.linalg.svd(matrix, full_matrices=False)
        dims = min(dims, len(s))
        self.doc_vectors = u[:, :dims] * s[:dims]
        self.term_vectors = vt[:dims].T  # vocab x dims
        doc_norms = np.linalg.norm(self.doc_vectors, axis=1, keepdims=True)
        self.doc_vectors = self.doc_vectors / np.where(doc_norms == 0, 1,
                                                        doc_norms)

    def scores(self, query):
        np = self._np
        vector = np.zeros(self.term_vectors.shape[0])
        for word in set(tokens(query)):
            idx = self.vocab_index.get(word)
            if idx is not None:
                vector[idx] = self.idf[idx]
        projected = vector @ self.term_vectors
        norm = np.linalg.norm(projected)
        if norm == 0:
            return [0.0] * len(self.tools)
        return (self.doc_vectors @ (projected / norm)).tolist()

    def rank(self, query):
        scores = self.scores(query)
        return sorted(range(len(self.tools)),
                      key=lambda i: (-scores[i], self.tools[i]["id"]))


def _summarise(records, flat_tokens):
    """records: per-query dicts with recall/top1/tokens/latency_ms."""
    if not records:
        return {"queries": 0}
    mean_tokens = statistics.mean(r["tokens"] for r in records)
    return {
        "queries": len(records),
        "recall": round(statistics.mean(r["recall"] for r in records), 4),
        "top1_hit_rate": round(
            statistics.mean(r["top1"] for r in records), 4),
        "mean_tokens": round(mean_tokens, 1),
        "p95_tokens": _percentile([r["tokens"] for r in records], 95),
        "token_cut_vs_flat": round(1 - mean_tokens / flat_tokens, 4),
        "mean_latency_ms": round(
            statistics.mean(r["latency_ms"] for r in records), 3),
        "p95_latency_ms": round(
            _percentile([r["latency_ms"] for r in records], 95), 3),
    }


def evaluate_flat(tools, queries):
    total = sum(t["schema_tokens"] for t in tools)
    return {"queries": len(queries), "recall": 1.0,
            "mean_tokens": total, "p95_tokens": total,
            "token_cut_vs_flat": 0.0,
            "note": "recall 1.0 by construction; selection accuracy "
                    "not measured (no model in loop)"}


def evaluate_random(tools, queries, k=10, seed=SEED):
    rng = random.Random(seed)
    id_to_index = {t["id"]: i for i, t in enumerate(tools)}
    recalls = []
    for q in queries:
        if not q["expected_tools"]:
            continue
        ranked = rng.sample(range(len(tools)), k)
        expected = {id_to_index[t] for t in q["expected_tools"]}
        recalls.append(recall_at(ranked, expected))
    return {"queries": len(recalls),
            "recall": round(statistics.mean(recalls), 4) if recalls else 0.0,
            "chance_recall": round(k / len(tools), 4)}


def run_evaluation(tools, query_sets, raw_sets=None):
    """query_sets: {set_name: [queries]}. Returns full results dict."""
    flat_tokens = sum(t["schema_tokens"] for t in tools)
    id_to_index = {t["id"]: i for i, t in enumerate(tools)}
    build_start = time.perf_counter()
    bm25 = Bm25Index(tools)
    namespace = NamespaceRouter(tools)
    try:
        lsa = LsaIndex(tools)
        lsa_error = None
    except ImportError as exc:  # loud, recorded, never silent
        lsa, lsa_error = None, f"numpy unavailable: {exc}"
        log.warning("LSA baseline skipped: %s", lsa_error)
    build_ms = (time.perf_counter() - build_start) * 1000

    results = {
        "catalogue_tools": len(tools),
        "flat_schema_tokens": flat_tokens,
        "capability_index_tokens_estimate":
            namespace.index_tokens_estimate(),
        "top_level_index_tokens_estimate":
            namespace.top_level_index_tokens_estimate(),
        "index_build_ms": round(build_ms, 1),
        "lsa_error": lsa_error,
        "sets": {},
        "raw": {},
    }
    for set_name, queries in query_sets.items():
        answerable = [q for q in queries if q["expected_tools"]]
        abstain = [q for q in queries if not q["expected_tools"]]
        strategies = {"flat": evaluate_flat(tools, answerable)}
        raw = {}

        def timed_rank(rank_fn, query_text):
            start = time.perf_counter()
            ranked = rank_fn(query_text)
            return ranked, (time.perf_counter() - start) * 1000

        for label, index in (("bm25", bm25), ("lsa", lsa)):
            if index is None:
                strategies[label] = {"skipped": lsa_error}
                continue
            per_k = {k: [] for k in (1, 5, 10, 20)}
            for q in answerable:
                ranked, latency = timed_rank(index.rank, q["text"])
                expected = {id_to_index[t] for t in q["expected_tools"]}
                raw.setdefault(q["id"], {})[label + "_top10"] = [
                    tools[i]["id"] for i in ranked[:10]]
                for k, records in per_k.items():
                    top = ranked[:k]
                    records.append({
                        "recall": recall_at(top, expected),
                        "top1": 1.0 if ranked and ranked[0] in expected
                                else 0.0,
                        "tokens": sum(tools[i]["schema_tokens"] for i in top),
                        "latency_ms": latency,
                        "kind": q["kind"],
                    })
            strategies[label] = {f"top{k}": _summarise(records, flat_tokens)
                                 for k, records in per_k.items()}
            strategies[label]["by_kind_top10"] = {
                kind: _summarise(
                    [r for r in per_k[10] if r["kind"] == kind], flat_tokens)
                for kind in sorted({q["kind"] for q in answerable})}

        namespace_results = {}
        for top_ns in (1, 2, 3):
            records, ns_hits = [], []
            for q in answerable:
                start = time.perf_counter()
                chosen, loaded = namespace.route(q["text"], top_ns)
                latency = (time.perf_counter() - start) * 1000
                if top_ns == 2:
                    raw.setdefault(q["id"], {})["namespace_top2"] = chosen
                expected = {id_to_index[t] for t in q["expected_tools"]}
                expected_ns = set(q["expected_namespace_paths"])
                ns_hits.append(
                    len(expected_ns & set(chosen)) / len(expected_ns)
                    if expected_ns else 0.0)
                records.append({
                    "recall": recall_at(loaded, expected),
                    "top1": 0.0,  # namespace loading has no top-1 tool
                    "tokens": sum(tools[i]["schema_tokens"] for i in loaded),
                    "latency_ms": latency,
                    "kind": q["kind"],
                    "loaded_tools": len(loaded),
                })
            summary = _summarise(records, flat_tokens)
            summary.pop("top1_hit_rate")
            summary["namespace_recall_stage1"] = round(
                statistics.mean(ns_hits), 4)
            summary["mean_loaded_tools"] = round(
                statistics.mean(r["loaded_tools"] for r in records), 1)
            summary["by_kind"] = {
                kind: _summarise(
                    [r for r in records if r["kind"] == kind], flat_tokens)
                for kind in sorted({q["kind"] for q in answerable})}
            namespace_results[f"top{top_ns}_namespaces"] = summary
        strategies["namespace_tag_overlap"] = namespace_results
        strategies["random_top10"] = evaluate_random(tools, answerable)

        # Abstention diagnostic: signal available, no tuned threshold.
        margins, zero_overlap = [], 0
        for q in abstain:
            scores = sorted(bm25.scores(q["text"]), reverse=True)
            if not scores or scores[0] == 0.0:
                zero_overlap += 1
            margins.append(scores[0] - scores[1] if len(scores) > 1 else 0.0)
        strategies["abstention_diagnostic"] = {
            "queries": len(abstain),
            "bm25_zero_overlap_rate": round(
                zero_overlap / len(abstain), 4) if abstain else None,
            "bm25_mean_top1_top2_margin": round(
                statistics.mean(margins), 4) if margins else None,
            "note": "diagnostic only; no threshold tuned, no "
                    "abstention accuracy claimed",
        }
        results["sets"][set_name] = strategies
        if raw_sets is None or set_name in raw_sets:
            results["raw"][set_name] = raw
    return results


def _fmt_row(label, summary):
    if "skipped" in summary:
        return f"| {label} | skipped: {summary['skipped']} | | | | |"
    return (f"| {label} | {summary['recall']:.3f} | "
            f"{summary.get('top1_hit_rate', float('nan')):.3f} | "
            f"{summary['mean_tokens']:,.0f} | "
            f"{summary['token_cut_vs_flat']:.1%} | "
            f"{summary['mean_latency_ms']:.2f} |")


def render_markdown(results):
    lines = [
        "# Phase 2 baselines — dev + hard-dev (2026-12-21)",
        "",
        "Generated by `scripts/run_baselines.py`; protocol and caveats",
        "in [hard-slice.md](hard-slice.md). Held-out sets were not read.",
        f"Catalogue: {results['catalogue_tools']} tools, flat cost "
        f"{results['flat_schema_tokens']:,} estimated schema tokens. "
        f"Capability-index estimate (namespace names + tags): "
        f"{results['capability_index_tokens_estimate']:,} tokens/turn "
        f"(top-level-only index: "
        f"{results['top_level_index_tokens_estimate']:,}), "
        "excluded from loaded-token counts below. "
        f"Index build: {results['index_build_ms']:.0f} ms.",
        "",
    ]
    for set_name, strategies in results["sets"].items():
        lines += [f"## {set_name}", "",
                  "| Strategy | Recall | Top-1 hit | Mean loaded tokens "
                  "| Cut vs flat | Mean latency ms |",
                  "|---|---|---|---|---|---|"]
        flat = strategies["flat"]
        lines.append(f"| Flat (all schemas) | 1.000* | — | "
                     f"{flat['mean_tokens']:,} | 0% | — |")
        for label in ("bm25", "lsa"):
            entry = strategies[label]
            if "skipped" in entry:
                lines.append(_fmt_row(label.upper(), entry))
                continue
            name = "BM25" if label == "bm25" else "Embedding (LSA)"
            for k in (1, 5, 10, 20):
                lines.append(_fmt_row(f"{name} top-{k}", entry[f"top{k}"]))
        for top_ns in (1, 2, 3):
            summary = strategies["namespace_tag_overlap"][
                f"top{top_ns}_namespaces"]
            lines.append(
                f"| Namespace tag-overlap top-{top_ns} "
                f"(stage-1 ns recall {summary['namespace_recall_stage1']:.3f}, "
                f"~{summary['mean_loaded_tools']:.0f} tools) | "
                f"{summary['recall']:.3f} | — | "
                f"{summary['mean_tokens']:,.0f} | "
                f"{summary['token_cut_vs_flat']:.1%} | "
                f"{summary['mean_latency_ms']:.2f} |")
        random_result = strategies["random_top10"]
        lines.append(f"| Random top-10 (control) | "
                     f"{random_result['recall']:.3f} "
                     f"(chance {random_result['chance_recall']:.3f}) "
                     "| — | — | — | — |")
        diag = strategies["abstention_diagnostic"]
        lines += ["",
                  f"Abstention diagnostic ({diag['queries']} no-tool/"
                  f"ambiguous queries): BM25 zero-overlap rate "
                  f"{diag['bm25_zero_overlap_rate']}, mean top-1/top-2 "
                  f"margin {diag['bm25_mean_top1_top2_margin']}. "
                  "No threshold tuned; no abstention accuracy claimed.",
                  ""]
        hard = strategies.get("bm25", {}).get("by_kind_top10")
        if hard and len(hard) > 1:
            lines += ["### Recall@10 / namespace-top2 recall by kind", "",
                      "| Kind | Queries | BM25@10 | LSA@10 | "
                      "Namespace top-2 |", "|---|---|---|---|---|"]
            lsa_kinds = strategies.get("lsa", {}).get("by_kind_top10", {})
            ns_kinds = strategies["namespace_tag_overlap"][
                "top2_namespaces"]["by_kind"]
            for kind, summary in hard.items():
                lsa_recall = lsa_kinds.get(kind, {}).get("recall")
                lines.append(
                    f"| {kind} | {summary['queries']} | "
                    f"{summary['recall']:.3f} | "
                    f"{lsa_recall:.3f} | {ns_kinds[kind]['recall']:.3f} |"
                    if lsa_recall is not None else
                    f"| {kind} | {summary['queries']} | "
                    f"{summary['recall']:.3f} | — | "
                    f"{ns_kinds[kind]['recall']:.3f} |")
            lines.append("")
    lines += ["\\* Flat recall is 1.0 by construction; selection "
              "accuracy under flat was not measured (no model in loop). "
              "Top-1 hit rate is a proxy, not selection accuracy. "
              "LSA is a corpus-only embedding, not a pretrained neural "
              "embedding. Latency is single-machine Python, "
              "order-of-magnitude only.", "",
              "<!-- INTERPRETATION:START -->",
              "<!-- INTERPRETATION:END -->", ""]
    return "\n".join(lines)


def merge_interpretation(generated, existing):
    start, end = "<!-- INTERPRETATION:START -->", "<!-- INTERPRETATION:END -->"
    if start in existing and end in existing:
        human = existing.split(start, 1)[1].split(end, 1)[0]
        if human.strip():
            if f"{start}\n{end}" in generated:
                return generated.replace(
                    f"{start}\n{end}", f"{start}{human}{end}")
            return generated.rstrip() + f"\n\n{start}{human}{end}\n"
    return generated


def main():
    logging.basicConfig(level=logging.INFO,
                        format="%(levelname)s %(message)s")
    tools = []
    for name in ("synthetic_catalogue.json", "github_mcp_catalogue.json"):
        tools += json.loads((ROOT / "data" / name).read_text(encoding="utf-8"))["tools"]
    query_sets = {}
    for set_name, fname in (("dev", "queries_dev.json"),
                            ("hard_dev", "queries_hard_dev.json")):
        query_sets[set_name] = json.loads(
            (ROOT / "data" / fname).read_text(encoding="utf-8"))["queries"]
    combined = query_sets["dev"] + query_sets["hard_dev"]
    query_sets["dev_plus_hard_dev"] = combined
    results = run_evaluation(tools, query_sets,
                             raw_sets={"dev", "hard_dev"})
    digest = hashlib.sha256(json.dumps(
        [q["id"] + q["text"] for q in combined],
        sort_keys=True).encode()).hexdigest()
    results["evaluated_query_set_sha256"] = digest
    (ROOT / "data" / "baselines_dev.json").write_text(
        json.dumps(results, indent=1, sort_keys=True) + "\n")
    report_path = ROOT / "docs" / "phase2-baselines.md"
    existing = report_path.read_text(encoding="utf-8") if report_path.exists() else ""
    report_path.write_text(
        merge_interpretation(render_markdown(results), existing))
    for set_name, strategies in results["sets"].items():
        log.info("%s: bm25@10=%s ns_top2=%s random=%s", set_name,
                 strategies["bm25"]["top10"]["recall"],
                 strategies["namespace_tag_overlap"]
                 ["top2_namespaces"]["recall"],
                 strategies["random_top10"]["recall"])
    print("wrote data/baselines_dev.json and docs/phase2-baselines.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
