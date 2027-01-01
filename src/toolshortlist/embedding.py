# Copyright 2026 Karan Gehlod / TheProdSDE
# SPDX-License-Identifier: Apache-2.0
"""Optional embedding seam.

The core package has no dependencies and never calls an LLM. An
embedder is any callable ``texts -> vectors`` (one vector per text,
all the same dimension); inject your own (fastembed, an API client,
a hashing vectorizer) or install the extra::

    pip install "toolshortlist[embedding]"

and use :class:`SentenceTransformerEmbedder`. Phase C's best
config used bge-base over full schema text; that is the default
model here, with its query instruction prefix.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Protocol, runtime_checkable

BGE_BASE = "BAAI/bge-base-en-v1.5"
BGE_QUERY_PREFIX = ("Represent this sentence for searching "
                    "relevant passages: ")


@runtime_checkable
class Embedder(Protocol):
    """Callable mapping texts to equal-length numeric vectors."""

    def __call__(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        ...


class SentenceTransformerEmbedder:
    """sentence-transformers backed embedder (optional extra).

    ``query_prefix`` is prepended only via :meth:`embed_query`;
    document texts go through ``__call__`` unprefixed, matching how
    bge models are trained. The Router uses ``embed_query`` when
    the embedder provides it.
    """

    def __init__(self, model_name: str = BGE_BASE,
                 query_prefix: str = BGE_QUERY_PREFIX) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "SentenceTransformerEmbedder needs the embedding "
                "extra: pip install \"toolshortlist[embedding]\" "
                "(or inject any callable embedder instead)") from exc
        self._model = SentenceTransformer(model_name)
        self.query_prefix = query_prefix

    def __call__(self, texts: Sequence[str]) -> list[list[float]]:
        vectors = self._model.encode(list(texts),
                                     normalize_embeddings=True)
        return [list(map(float, v)) for v in vectors]

    def embed_query(self, query: str) -> list[float]:
        return self([self.query_prefix + query])[0]


def normalize(vector: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vector))
    if norm == 0:
        return [0.0] * len(vector)
    return [v / norm for v in vector]


def validate_vectors(vectors: Sequence[Sequence[float]],
                     expected: int, what: str) -> list[list[float]]:
    """Fail loud on a misbehaving embedder instead of ranking junk."""
    rows = [[float(v) for v in row] for row in vectors]
    if len(rows) != expected:
        raise ValueError(
            f"embedder returned {len(rows)} vectors for {expected} "
            f"{what} texts")
    dims = {len(row) for row in rows}
    if len(dims) > 1 or dims == {0}:
        raise ValueError(
            f"embedder returned inconsistent dimensions: {sorted(dims)}")
    return rows
