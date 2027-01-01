# Copyright 2026 Karan Gehlod / TheProdSDE
# SPDX-License-Identifier: Apache-2.0
"""Catalogue construction from MCP tool lists, JSON, or dicts.

Accepted shapes (all validated at this boundary; bad input fails
loudly instead of silently dropping tools):

- ``Catalogue.from_mcp([{name, description, inputSchema, server?}])``
- ``Catalogue.from_mcp({"filesystem": [...tools...], ...})``
- ``Catalogue.from_mcp({"tools": [...]})`` (tools/list response)
- ``Catalogue.from_json(path)`` — any of the above in a file, or
  this repo's catalogue format (``{"tools": [{id, namespace_path,
  input_schema, schema_tokens, tags, ...}]}``)
- ``Catalogue.from_tools([Tool(...), {...}, ...])``
"""
from __future__ import annotations

import json
import pathlib
from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import Any

from .models import Tool

_SCHEMA_KEYS = ("inputSchema", "input_schema", "parameters", "schema")
_NAMESPACE_KEYS = ("server", "namespace", "namespace_path")


def _as_tuple(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        return (value,)
    return tuple(str(v) for v in value)


def tool_from_dict(raw: Mapping[str, Any],
                   default_namespace: str = "") -> Tool:
    if not isinstance(raw, Mapping):
        raise ValueError(f"tool entry is not an object: {raw!r}")
    name = raw.get("name")
    if not name or not isinstance(name, str):
        raise ValueError(f"tool entry without a string name: {raw!r}")
    namespace = next((str(raw[k]) for k in _NAMESPACE_KEYS
                      if raw.get(k)), default_namespace)
    schema: Mapping = next((raw[k] for k in _SCHEMA_KEYS
                   if isinstance(raw.get(k), Mapping)), {})
    tool_id = raw.get("id") or (
        f"{namespace}/{name}" if namespace else name)
    return Tool(
        id=str(tool_id), name=name,
        description=str(raw.get("description") or ""),
        namespace=namespace, input_schema=dict(schema),
        tags=_as_tuple(raw.get("tags")),
        aliases=_as_tuple(raw.get("aliases")),
        schema_tokens=int(raw.get("schema_tokens") or 0),
        entrypoint=bool(raw.get("entrypoint") or False),
        entrypoint_kind=str(raw.get("entrypoint_kind") or ""))


class Catalogue:
    """An immutable, id-indexed set of tools."""

    def __init__(self, tools: Sequence[Tool]) -> None:
        if not tools:
            raise ValueError("catalogue must contain at least one tool")
        seen = set()
        for tool in tools:
            if tool.id in seen:
                raise ValueError(f"duplicate tool id: {tool.id!r}")
            seen.add(tool.id)
        self._tools = tuple(tools)
        self._by_id = {t.id: t for t in self._tools}

    # -- constructors -------------------------------------------------
    @classmethod
    def from_tools(cls, tools: Iterable[Tool | Mapping]) -> Catalogue:
        return cls([t if isinstance(t, Tool) else tool_from_dict(t)
                    for t in tools])

    @classmethod
    def from_mcp(cls, source: Any, server: str = "") -> Catalogue:
        """MCP tools/list shape: a list, ``{"tools": [...]}``, or a
        ``{server_name: [tools]}`` mapping of several servers."""
        if isinstance(source, Mapping) and "tools" in source:
            source = source["tools"]
        if isinstance(source, Mapping):
            tools = [tool_from_dict(raw, default_namespace=str(ns))
                     for ns, entries in source.items()
                     for raw in entries]
            return cls(tools)
        if isinstance(source, (list, tuple)):
            return cls([tool_from_dict(raw, default_namespace=server)
                        for raw in source])
        raise ValueError(
            "from_mcp expects a tool list, {'tools': [...]}, or "
            f"{{server: [tools]}}; got {type(source).__name__}")

    @classmethod
    def from_json(cls, source: str | pathlib.Path | Any) -> Catalogue:
        """Load from a JSON file path, or an already-parsed object
        in any shape ``from_mcp`` accepts."""
        if isinstance(source, (str, pathlib.Path)):
            data = json.loads(pathlib.Path(source).read_text(
                encoding="utf-8"))
        else:
            data = source
        return cls.from_mcp(data)

    # -- accessors ----------------------------------------------------
    @property
    def tools(self) -> tuple[Tool, ...]:
        return self._tools

    @property
    def ids(self) -> tuple[str, ...]:
        return tuple(t.id for t in self._tools)

    @property
    def flat_tokens(self) -> int:
        """Estimated schema tokens if every tool were loaded."""
        return sum(t.schema_tokens for t in self._tools)

    def get(self, tool_id: str) -> Tool:
        try:
            return self._by_id[tool_id]
        except KeyError:
            raise KeyError(f"unknown tool id: {tool_id!r}") from None

    def __len__(self) -> int:
        return len(self._tools)

    def __iter__(self) -> Iterator[Tool]:
        return iter(self._tools)

    def __contains__(self, tool_id: object) -> bool:
        return tool_id in self._by_id
