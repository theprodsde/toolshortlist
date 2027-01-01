# Copyright 2026 Karan Gehlod / TheProdSDE
# SPDX-License-Identifier: Apache-2.0
"""toolshortlist — route a query to a budgeted subset of tools.

No LLM in the decision path. BM25+aliases fast path by default;
inject an embedder callable (or install ``toolshortlist[embedding]``)
for embedding/hybrid ranking. Iterative expansion and abstention
are first-class, because one-shot shortlisting does not deliver
multi-tool completeness (see README for the measured numbers).

Serving hooks: pass ``policy=PolicyEngine(...)`` to ``Router`` and a
``Principal`` per call for deny-by-default permission pre-filtering
before scoring; pass ``ann_index_factory`` for ANN candidate
generation with exact re-scoring and brute-force fallback. The MCP
gateway (``toolshortlist.gateway.Gateway``) accepts the same router.
"""
from .catalogue import Catalogue
from .embedding import Embedder, SentenceTransformerEmbedder
from .expansion import rm3_expansion_terms, rocchio_expand
from .learned import (
    CORE_FEATURES,
    FIELD_FEATURES,
    SUPPORTED_FEATURES,
    LinearRanker,
    blend_entry_learned,
    train_pairwise,
    train_pointwise,
)
from .models import (
                     ColdConfig,
                     CooccurrenceTailConfig,
                     MultiVectorConfig,
                     PriorConfig,
                     QueryExpansionConfig,
                     RerankConfig,
                     RouteResult,
                     RouteTrace,
                     ScoredTool,
                     Tool,
                     UsageHistory,
                     estimate_tokens,
)
from .policy import Effect, PolicyEngine, PolicyRule, Principal
from .rerank import FastEmbedCrossEncoder, Reranker
from .router import Router
from .text import decompose_query

__version__ = "0.1.0"

__all__ = [
    "Catalogue",
    "ColdConfig",
    "CooccurrenceTailConfig",
    "CORE_FEATURES",
    "FIELD_FEATURES",
    "SUPPORTED_FEATURES",
    "LinearRanker",
    "MultiVectorConfig",
    "QueryExpansionConfig",
    "blend_entry_learned",
    "rm3_expansion_terms",
    "rocchio_expand",
    "train_pairwise",
    "train_pointwise",
    "RerankConfig",
    "Reranker",
    "FastEmbedCrossEncoder",
    "Effect",
    "PolicyEngine",
    "PolicyRule",
    "Principal",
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
