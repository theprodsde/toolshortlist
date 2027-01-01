# Copyright 2026 Karan Gehlod / TheProdSDE
# SPDX-License-Identifier: Apache-2.0
"""Mechanical text transforms: index text, aliases, decomposition.

Everything here derives from the tool schema or the query itself.
There is deliberately no hand-maintained synonym/stop-word list:
Phase C's synonym aliases are not carried into the package, because
a static word list is dataset-specific knowledge that does not
generalise. Caller-supplied ``aliases``/``tags`` are indexed as-is.
"""
from __future__ import annotations

import re
from collections.abc import Sequence

from .models import Tool

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_CAMEL_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_CLAUSE_RE = re.compile(
    r"(?<=[.!?])\s+|;\s+|,\s+(?:and\s+)?then\s+|\s+then\s+|,\s+and\s+")
_COMMA_CLAUSE_RE = re.compile(r"(?<=[.!?])\s+|;\s+|,\s+")


def tokenize(text: str) -> list[str]:
    # Single characters carry no retrieval signal ("a", "I") and
    # only create spurious matches in small catalogues; dropping
    # them is mechanical, not a stop-word list.
    return [t for t in _TOKEN_RE.findall(text.lower()) if len(t) > 1]


def split_name(name: str) -> list[str]:
    """``listPullRequests`` / ``list_pull_requests`` -> word list."""
    spaced = _CAMEL_RE.sub(" ", name.replace("_", " ").replace("-", " "))
    return tokenize(spaced)


def _schema_param_text(tool: Tool) -> list[str]:
    props = (tool.input_schema or {}).get("properties") or {}
    out = []
    for param, spec in sorted(props.items()):
        desc = (spec or {}).get("description") or ""
        out.append(f"{' '.join(split_name(param))} {desc}".strip())
    return out


def full_tool_text(tool: Tool) -> str:
    """Namespace + name + description + schema parameter text.

    Phase C found full schema text (not truncated name+description)
    was the single biggest embedding lever, so the index uses it.
    """
    parts = [" ".join(split_name(tool.namespace)),
             " ".join(split_name(tool.name)),
             tool.description]
    parts.extend(_schema_param_text(tool))
    return " ".join(p for p in parts if p)


def alias_text(tool: Tool) -> str:
    """Schema-only enrichment: a use-when phrasing built from the
    tool name, the description's first sentence, parameter names,
    and any caller-supplied aliases/tags. No external vocabulary."""
    first_sentence = (tool.description or "").split(".")[0]
    parts = [f"use when you need to {' '.join(split_name(tool.name))}",
             first_sentence,
             " ".join(_schema_param_text(tool)),
             " ".join(tool.aliases),
             " ".join(tool.tags)]
    return " ".join(p for p in parts if p).strip()


def field_text(tool: Tool, field: str) -> str:
    """One embedding field. Multi-field scoring (mean cosine over
    name and description separately) measured above a single
    concatenated vector on MCP-Atlas dev (Phase D): name and
    description match different query phrasings, and averaging
    cosines keeps either from being diluted by the other."""
    if field == "name":
        return (f"{' '.join(split_name(tool.namespace))} "
                f"{' '.join(split_name(tool.name))}").strip()
    if field == "description":
        return tool.description or " ".join(split_name(tool.name))
    if field == "params":
        # Parameter names + descriptions only: the field that
        # matches a clause naming the data it has ("with a
        # repository and issue number") even when the tool
        # description never says it that way. Tools without
        # parameters fall back to their name so the vector is
        # never empty text.
        return (" ".join(_schema_param_text(tool))
                or " ".join(split_name(tool.name)))
    if field == "index":
        return index_text(tool)
    raise ValueError(f"unknown embedding field {field!r}")


def index_text(tool: Tool) -> str:
    """Text actually indexed for retrieval (full text + aliases)."""
    return f"{full_tool_text(tool)} {alias_text(tool)}".strip()


def decompose_query(prompt: str, max_queries: int = 6,
                    min_clause_words: int = 4,
                    split_commas: bool = False) -> list[str]:
    """Heuristic clause decomposition (zero LLM tokens).

    Full prompt first, then clause subqueries split on sentence
    boundaries and sequencing conjunctions; clauses under 4 words
    are dropped as too vague to retrieve with. Reused from the
    Phase C experiment, where decomposition added ~2 R@10 points.
    """
    text = " ".join(prompt.split())
    pattern = _COMMA_CLAUSE_RE if split_commas else _CLAUSE_RE
    clauses = [p.strip(" .") for p in pattern.split(text)
               if len(p.split()) >= min_clause_words]
    queries = [text]
    for clause in clauses:
        if clause.lower() != text.lower() and clause not in queries:
            queries.append(clause)
    return queries[:max_queries]


def merge_multiquery(rankings: Sequence[Sequence[str]],
                     k: int) -> list[str]:
    """Round-robin quota merge: each subquery contributes its next
    unseen tool in turn, so no single intent fills the shortlist.
    Reused from Phase C."""
    merged: list[str] = []
    seen = set()
    pointers = [0] * len(rankings)
    while len(merged) < k:
        progressed = False
        for i, ranking in enumerate(rankings):
            while (pointers[i] < len(ranking)
                   and ranking[pointers[i]] in seen):
                pointers[i] += 1
            if pointers[i] < len(ranking):
                progressed = True
                tool_id = ranking[pointers[i]]
                pointers[i] += 1
                seen.add(tool_id)
                merged.append(tool_id)
                if len(merged) == k:
                    return merged
        if not progressed:
            break
    return merged
