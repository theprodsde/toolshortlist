# Copyright 2026 Karan Gehlod / TheProdSDE
# SPDX-License-Identifier: Apache-2.0
"""toolshortlist — route a query to a budgeted subset of tools.

No LLM in the decision path. BM25+aliases fast path by default;
inject an embedder callable (or install ``toolshortlist[embedding]``)
for embedding/hybrid ranking. Iterative expansion and abstention
are first-class, because one-shot shortlisting does not deliver
multi-tool completeness (see README for the measured numbers).
"""
from .catalogue import Catalogue
from .embedding import Embedder, SentenceTransformerEmbedder
from .models import (
                     ColdConfig,
                     PriorConfig,
                     RouteResult,
                     RouteTrace,
                     ScoredTool,
                     Tool,
                     UsageHistory,
                     estimate_tokens,
)
from .router import Router
from .text import decompose_query

__version__ = "0.1.0"

__all__ = [
    "Catalogue",
    "ColdConfig",
    "PriorConfig",
    "UsageHistory",
    "Embedder",
    "RouteResult",
    "RouteTrace",
    "Router",
    "ScoredTool",
    "SentenceTransformerEmbedder",
    "Tool",
    "decompose_query",
    "estimate_tokens",
    "__version__",
]
