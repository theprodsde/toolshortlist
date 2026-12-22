# Copyright 2026 Karan Gehlod / TheProdSDE
# SPDX-License-Identifier: Apache-2.0
"""Namespace tree/graph traversal (Phase C, Karan's design direction).

Data structure: a two-level tree root -> server namespace -> tool,
plus graph cross-links between tools sharing a tag. Each node
carries a tag set (mechanical, schema-only: server/name tokens,
description keywords, parameter names). Routing is a sequence of
binary decisions per level: score every child node by tag overlap
with the query (idf-weighted), descend into the top-m namespaces,
then rank tools inside by the same tag score. No embeddings, no
model calls: pure set arithmetic, millisecond latency by design.

Graph expansion: after ranking, tools cross-linked by a rare shared
tag to a top tool get a small boost (one hop), which is how a tool
in a neighbouring namespace can surface without loading it.
"""
import collections
import math
import re

_STOP = set("the a an and or of to for in on with by from is are be "
            "this that it as at".split())


def tags_of(text):
    return {w for w in re.findall(r"[a-z0-9]+", text.lower())
            if len(w) > 2 and w not in _STOP}


class NamespaceTree:
    def __init__(self, tools):
        self.tools = tools
        self.by_server = collections.defaultdict(list)
        for t in tools:
            self.by_server[t["server"]].append(t)
        self.servers = sorted(self.by_server)
        self.tool_tags = {}
        for t in tools:
            params = " ".join(
                (t.get("inputSchema") or {}).get("properties") or {})
            self.tool_tags[t["id"]] = tags_of(
                f"{t['server']} {t['name'].replace('_', ' ')} "
                f"{t.get('description') or ''} {params}")
        self.server_tags = {}
        for s in self.servers:
            tags = tags_of(s.replace("-", " "))
            for t in self.by_server[s]:
                tags |= self.tool_tags[t["id"]]
            self.server_tags[s] = tags
        df = collections.Counter()
        for tags in self.tool_tags.values():
            df.update(tags)
        n = len(tools)
        self.idf = {w: math.log(1 + n / c) for w, c in df.items()}
        # Graph cross-links: rare shared tag (df<=8) -> neighbours.
        by_tag = collections.defaultdict(list)
        for tid, tags in self.tool_tags.items():
            for w in tags:
                if df[w] <= 8:
                    by_tag[w].append(tid)
        self.neighbours = collections.defaultdict(set)
        for tids in by_tag.values():
            for tid in tids:
                self.neighbours[tid].update(tids)
        for tid in self.neighbours:
            self.neighbours[tid].discard(tid)

    def _score(self, query_tags, node_tags):
        return sum(self.idf.get(w, 0.0)
                   for w in query_tags & node_tags)

    def route(self, prompt, top_servers=3, k=100, graph_boost=0.0):
        """Binary-decision descent: pick top-m namespaces by tag
        score, rank their tools by tag score, optional 1-hop graph
        boost. Returns ranked tool ids."""
        q = tags_of(prompt)
        chosen = sorted(self.servers,
                        key=lambda s: -self._score(
                            q, self.server_tags[s]))[:top_servers]
        scored = {}
        for s in chosen:
            for t in self.by_server[s]:
                scored[t["id"]] = self._score(q, self.tool_tags[t["id"]])
        if graph_boost:
            top = sorted(scored, key=lambda i: -scored[i])[:10]
            for tid in top:
                for nb in self.neighbours.get(tid, ()):
                    if nb not in scored:
                        scored[nb] = graph_boost * scored[tid]
        return [tid for tid, _ in sorted(
            scored.items(), key=lambda kv: -kv[1])[:k]]
