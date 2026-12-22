# Copyright 2026 Karan Gehlod / TheProdSDE
# SPDX-License-Identifier: Apache-2.0
"""Phase C improvement levers (docs/mcpatlas-phase-c.md).

Pure, prompt-only / schema-only transforms so each lever can be
ablated separately. Decomposition is heuristic (zero LLM tokens,
charged as such); aliases derive from the tool schema only, never
from task prompts or gold labels.
"""
import re

_SYNONYMS = {
    "list": "show enumerate browse",
    "get": "fetch retrieve read",
    "search": "find look up query",
    "create": "add make new",
    "delete": "remove erase",
    "update": "edit modify change",
    "read": "open view load",
    "write": "save store",
    "send": "post message",
    "calculate": "compute",
}

_SEARCH_SERVERS = ("exa", "brave", "ddg", "oxylabs", "tavily",
                   "serper", "google-search")
_DISCOVERY_VERBS = ("list", "search", "get_all", "find", "browse",
                    "describe", "show")


def decompose(prompt, max_queries=6):
    """Full prompt first, then clause subqueries. Heuristic split on
    sentence boundaries and sequencing conjunctions; clauses under
    4 words are dropped as too vague to retrieve with."""
    text = " ".join(prompt.split())
    parts = re.split(r"(?<=[.!?])\s+|;\s+|,\s+(?:and\s+)?then\s+"
                     r"|\s+then\s+|,\s+and\s+", text)
    clauses = [p.strip(" .") for p in parts
               if len(p.split()) >= 4]
    queries = [text]
    for c in clauses:
        if c.lower() != text.lower() and c not in queries:
            queries.append(c)
    return queries[:max_queries]


def _schema_params(tool):
    props = (tool.get("inputSchema") or {}).get("properties") or {}
    out = []
    for name, spec in sorted(props.items()):
        desc = (spec or {}).get("description") or ""
        out.append(f"{name.replace('_', ' ')} {desc}".strip())
    return out


def full_tool_text(tool):
    """Name + server + description + schema parameter text, no
    truncation (Phase B embedded 384 chars of name+description)."""
    parts = [tool["server"].replace("-", " "),
             tool["name"].replace("_", " "),
             tool.get("description") or ""]
    parts.extend(_schema_params(tool))
    return " ".join(p for p in parts if p)


def alias_text(tool):
    """Schema-only enrichment: verb synonyms + use-when template
    from the description's first sentence + parameter names."""
    name_words = tool["name"].replace("-", "_").split("_")
    syn = " ".join(_SYNONYMS[w] for w in name_words if w in _SYNONYMS)
    desc = (tool.get("description") or "").split(".")[0]
    params = " ".join(_schema_params(tool))
    return f"use when you need to {' '.join(name_words)} {syn} " \
           f"{desc} {params}".strip()


def merge_multiquery(rankings, k):
    """Round-robin quota merge: each subquery contributes its next
    unseen tool in turn, so no single intent fills the shortlist."""
    merged, seen = [], set()
    pointers = [0] * len(rankings)
    while len(merged) < k:
        progressed = False
        for i, ranking in enumerate(rankings):
            while pointers[i] < len(ranking) \
                    and ranking[pointers[i]] in seen:
                pointers[i] += 1
            if pointers[i] < len(ranking):
                progressed = True
                tid = ranking[pointers[i]]
                pointers[i] += 1
                seen.add(tid)
                merged.append(tid)
                if len(merged) == k:
                    return merged
        if not progressed:
            break
    return merged


def apply_namespace_boost(scored, servers_of, server_scores, alpha):
    """Namespace-as-feature: score *= (1 + alpha * server_score),
    server_score in [0,1]. Returns ranked ids."""
    boosted = [(tid, s * (1 + alpha * server_scores.get(
        servers_of.get(tid), 0.0))) for tid, s in scored]
    return [tid for tid, _ in sorted(boosted, key=lambda kv: -kv[1])]


def gold_type(tool_id):
    """Mechanical per-gold-type bucket for diagnostics."""
    lower = tool_id.lower()
    if any(lower.startswith(s + "_") or s in lower.split("_")[0]
           for s in _SEARCH_SERVERS) or "web_search" in lower \
            or "search" in lower and "memory" not in lower:
        return "search"
    name = lower.split("_", 1)[-1]
    if any(name.startswith(v) for v in _DISCOVERY_VERBS):
        return "discovery"
    return "action"
