# Copyright 2026 Karan Gehlod / TheProdSDE
# SPDX-License-Identifier: Apache-2.0
"""ToolRet adapter + metrics (Phase A, docs/toolret-phase-a.md).

ToolRet (ACL 2025) tools are id+documentation blobs: no namespace,
server, or schema fields, so namespace routing is NOT testable here;
this track measures retrieval only. Data has no declared licence:
downloaded locally, never vendored (scripts/download_toolret.py).
"""
import ast
import collections
import hashlib
import json
import math
import re

SEED = 20261221
DEV_FRACTION = 0.2


def parse_labels(raw):
    """Gold tool ids; fail loud on anything unparseable (a silently
    dropped label would inflate every metric)."""
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"empty labels: {raw!r}")
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        try:
            value = ast.literal_eval(raw)
        except (ValueError, SyntaxError) as exc:
            raise ValueError(f"unparseable labels: {raw[:80]!r}") from exc
    if not isinstance(value, list) or not value:
        raise ValueError(f"labels not a non-empty list: {raw[:80]!r}")
    ids = []
    for v in value:  # ToolRet labels: [{"id": ..., "doc": ..., ...}]
        vid = v.get("id") if isinstance(v, dict) else v
        if not isinstance(vid, str) or not vid:
            raise ValueError(f"label without string id: {raw[:80]!r}")
        ids.append(vid)
    return ids


def frozen_split(queries, dev_fraction=DEV_FRACTION, seed=SEED):
    """Deterministic dev/test split stratified by source config.
    Returns (dev_ids, test_ids), both sorted. Split ids are published;
    the data is not."""
    by_config = collections.defaultdict(list)
    for q in queries:
        by_config[q["config"]].append(q["id"])
    dev, test = [], []
    for config, ids in sorted(by_config.items()):
        ordered = sorted(ids, key=lambda i: hashlib.sha256(
            f"{seed}:{config}:{i}".encode()).hexdigest())
        cut = round(len(ordered) * dev_fraction)
        dev.extend(ordered[:cut])
        test.extend(ordered[cut:])
    return sorted(dev), sorted(test)


def recall_at(ranked_ids, gold, k):
    return len(set(ranked_ids[:k]) & gold) / len(gold)


def completeness_at(ranked_ids, gold, k):
    return 1.0 if gold <= set(ranked_ids[:k]) else 0.0


def ndcg_at(ranked_ids, gold, k):
    dcg = sum(1.0 / math.log2(i + 2)
              for i, rid in enumerate(ranked_ids[:k]) if rid in gold)
    ideal = sum(1.0 / math.log2(i + 2)
                for i in range(min(len(gold), k)))
    return dcg / ideal if ideal else 0.0


def tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())


class Bm25:
    """BM25 (k1=1.2, b=0.75) with inverted index; deterministic ties
    by document index. Scores only documents sharing a query term."""

    def __init__(self, docs):
        self.n = len(docs)
        self.doc_len = []
        self.postings = collections.defaultdict(list)
        df = collections.Counter()
        for i, doc in enumerate(docs):
            toks = tokens(doc)
            self.doc_len.append(len(toks))
            tf = collections.Counter(toks)
            df.update(tf.keys())
            for term, freq in tf.items():
                self.postings[term].append((i, freq))
        self.avg_len = sum(self.doc_len) / max(1, self.n)
        self.idf = {w: math.log(1 + (self.n - c + 0.5) / (c + 0.5))
                    for w, c in df.items()}

    def rank(self, query, k):
        scores = collections.defaultdict(float)
        for term in set(tokens(query)):
            idf = self.idf.get(term)
            if idf is None:
                continue
            for i, freq in self.postings[term]:
                norm = 1.2 * (0.25 + 0.75 * self.doc_len[i] / self.avg_len)
                scores[i] += idf * freq * 2.2 / (freq + norm)
        ranked = sorted(scores, key=lambda i: (-scores[i], i))
        if len(ranked) < k:  # zero-score fill, index order
            seen = set(ranked)
            ranked.extend(i for i in range(self.n) if i not in seen)
        return ranked[:k]
