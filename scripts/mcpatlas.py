# Copyright 2026 Karan Gehlod / TheProdSDE
# SPDX-License-Identifier: Apache-2.0
"""MCP-Atlas adapter + namespace routing (Phase B,
docs/mcpatlas-phase-b.md).

500 human-written tasks (ScaleAI/MCP-Atlas, CC BY 4.0) over the real
MCP catalogue harvested from 36 pinned servers. Gold = distinct tools
called in the reference trajectory (one reference path, so recall is
a lower bound). Headline input is the prompt only; ENABLED_TOOLS is a
gold-aware shortlist and is used solely as a labelled upper bound.
"""
import collections
import hashlib
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import toolret  # noqa: E402  (Bm25, recall/completeness/ndcg metrics)

SEED = 20261222
DEV_SIZE = 150
TOKENIZER = "tiktoken cl100k_base"


def gold_tools(trajectory_raw):
    """Distinct trajectory tool ids, sorted. Fail loud on no calls:
    a task without gold would silently inflate every metric."""
    traj = json.loads(trajectory_raw)
    msgs = traj if isinstance(traj, list) else traj.get("messages", [])
    gold = set()
    for m in msgs:
        if not isinstance(m, dict):
            continue
        for tc in m.get("tool_calls") or []:
            name = (tc.get("function") or {}).get("name")
            if not isinstance(name, str) or not name:
                raise ValueError(f"tool call without name: {tc!r:.120}")
            gold.add(name)
    if not gold:
        raise ValueError("trajectory has no tool calls")
    return sorted(gold)


def enabled_tools(raw):
    """Enabled ids; 5 tasks use {name, requiredParams, ...} dicts."""
    value = json.loads(raw)
    if not isinstance(value, list) or not value:
        raise ValueError(f"enabled tools not a non-empty list: {raw[:80]!r}")
    ids = []
    for v in value:
        vid = v.get("name") if isinstance(v, dict) else v
        if not isinstance(vid, str) or not vid:
            raise ValueError(f"enabled entry without name: {v!r:.120}")
        ids.append(vid)
    return ids


def server_of(tool_id, servers):
    """Longest-prefix server match; naive split breaks on hyphenated
    server names (weather-data vs weather). None = orphan prefix."""
    cand = [s for s in servers if tool_id.startswith(s + "_")]
    return max(cand, key=len) if cand else None


def frozen_split(tasks, dev_size=DEV_SIZE, seed=SEED):
    """Deterministic dev/test split stratified by gold-server count.
    Returns (dev_ids, test_ids), both sorted; ids are published."""
    by_bucket = collections.defaultdict(list)
    for t in tasks:
        by_bucket[t["gold_servers"]].append(t["id"])
    dev, test = [], []
    total = len(tasks)
    for bucket, ids in sorted(by_bucket.items()):
        ordered = sorted(ids, key=lambda i: hashlib.sha256(
            f"{seed}:{bucket}:{i}".encode()).hexdigest())
        cut = round(len(ordered) * dev_size / total)
        dev.extend(ordered[:cut])
        test.extend(ordered[cut:])
    # Rounding can drift off dev_size; move hash-ordered ids across
    # the boundary deterministically until exact.
    pool = sorted(dev + test, key=lambda i: hashlib.sha256(
        f"{seed}:fill:{i}".encode()).hexdigest())
    while len(dev) > dev_size:
        move = next(i for i in pool if i in set(dev))
        dev.remove(move)
        test.append(move)
    while len(dev) < dev_size:
        move = next(i for i in pool if i in set(test))
        test.remove(move)
        dev.append(move)
    return sorted(dev), sorted(test)


def tool_text(tool):
    return f"{tool['server']} {tool['name'].replace('_', ' ')} " \
           f"{tool.get('description') or ''}"


def namespace_text(server, tools):
    """Mechanical namespace document: server name + its tools' names
    and descriptions. No hand-written summaries."""
    parts = [server.replace("-", " ")]
    for t in tools:
        parts.append(t["name"].replace("_", " "))
        parts.append(t.get("description") or "")
    return " ".join(parts)


def index_text(tools):
    """Compact capability index charged to namespace routing: one
    line per server, tool names only, no descriptions."""
    by_server = collections.defaultdict(list)
    for t in tools:
        by_server[t["server"]].append(t["name"])
    return "\n".join(f"{s}: {', '.join(sorted(names))}"
                     for s, names in sorted(by_server.items()))


_ns_cache = {}


def namespace_rank(prompt, tools, top_servers, k, index="full"):
    """Score servers by BM25 over mechanical namespace text, load the
    top-m servers' tools, rank loaded tools by tool-level BM25.
    index="full": server + tool names + descriptions.
    index="names": server + tool names only (the compact index).
    Returns (ranked_ids[:k], loaded_ids)."""
    cache_key = (id(tools), index)
    if cache_key not in _ns_cache:
        by_server = collections.defaultdict(list)
        for t in tools:
            by_server[t["server"]].append(t)
        servers = sorted(by_server)
        if index == "names":
            docs = [s + " " + " ".join(
                t["name"].replace("_", " ") for t in by_server[s])
                for s in servers]
        else:
            docs = [namespace_text(s, by_server[s]) for s in servers]
        _ns_cache[cache_key] = (
            by_server, servers, toolret.Bm25(docs),
            toolret.Bm25([tool_text(t) for t in tools]))
    by_server, servers, ns_bm25, tool_bm25 = _ns_cache[cache_key]
    chosen = [servers[i] for i in ns_bm25.rank(prompt, top_servers)]
    loaded_ids = [t["id"] for s in chosen for t in by_server[s]]
    ranked_all = [tools[i]["id"] for i in tool_bm25.rank(prompt,
                                                         len(tools))]
    loaded_set = set(loaded_ids)
    ranked = [tid for tid in ranked_all if tid in loaded_set]
    return ranked[:k], loaded_ids


_encoder = None


def count_tokens(text):
    """Named tokenizer: tiktoken cl100k_base (optional dependency).
    Falls back to the Phase 1 ceil(bytes/4) estimator, labelled by
    the caller via TOKENIZER only when tiktoken is present."""
    global _encoder
    try:
        import tiktoken
    except ImportError:
        import math
        return math.ceil(len(text.encode()) / 4)
    if _encoder is None:
        _encoder = tiktoken.get_encoding("cl100k_base")
    return len(_encoder.encode(text))


def schema_text(tool):
    """Tool serialized as a model would receive it."""
    return json.dumps({
        "name": tool.get("id") or tool["name"],
        "description": tool.get("description") or "",
        "inputSchema": tool.get("inputSchema") or {},
    }, sort_keys=True)


def schema_tokens(tool):
    return count_tokens(schema_text(tool))
