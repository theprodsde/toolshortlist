# Phase C: improvement experiment (MCP-Atlas)

Direction (Karan): decision **without any LLM**, fastest possible,
minimum tokens, right tool per subtask. Headline strategies are
no-LLM (BM25 / tags / namespace tree-graph / local embeddings).
Cross-encoder rerank and any LLM decomposition are labelled
comparisons only, tokens + latency charged. Metrics: per-subtask
top-1/top-3 hits, precision@k, MRR, recall/completeness, loaded-set
size for completeness, schema+extra tokens, and **tail latency
p99/p99.9/p99.99 + max** (not averages).

Pre-declared bar: test R@10 ≥ 0.35 and completeness@20 ≥ 0.15.
**Bar NOT met.** Best frozen config (chosen on dev):
heuristic decomposition (0 LLM tokens) + bge-base over full
schema text + schema-only aliases + namespace-as-feature α=0.3 →
test **R@10 0.268, C@20 0.057, P@1 0.246, P@3 0.178, MRR 0.366**
(Phase B embedding: R@10 0.207, C@20 0.026). Real improvement,
roughly +6 R@10 points, still far from one-shot completeness.

## Ablation (dev 150 / test 350, prompt-only)

| Arm | dev R@10 | test R@10 | test C@20 | test P@1 | MRR |
|---|---|---|---|---|---|
| BM25 | 0.139 | 0.133 | 0.011 | 0.111 | 0.195 |
| BM25+aliases | 0.174 | 0.167 | 0.020 | 0.126 | 0.218 |
| MiniLM trunc (Phase B) | 0.193 | 0.207 | 0.026 | 0.194 | 0.295 |
| MiniLM full text | 0.203 | 0.221 | 0.029 | 0.174 | 0.293 |
| bge-base old text | 0.212 | 0.228 | 0.031 | 0.214 | 0.334 |
| bge-base full text | 0.230 | 0.244 | 0.060 | 0.231 | 0.363 |
| bge full+aliases | 0.233 | 0.238 | 0.051 | 0.271 | 0.386 |
| hybrid BM25+bge | 0.195 | 0.205 | 0.037 | 0.177 | 0.286 |
| decompose+hybrid | 0.237 | 0.255 | 0.049 | 0.226 | 0.337 |
| decompose+bge+aliases | 0.239 | 0.256 | 0.054 | 0.271 | 0.379 |
| decompose+bge+ns-feature | **0.244** | **0.268** | **0.057** | 0.246 | 0.366 |
| namespace tree m3 | 0.066 | 0.072 | 0.000 | 0.057 | 0.099 |
| namespace tree m5 | 0.084 | 0.096 | 0.003 | 0.066 | 0.124 |
| tree m3+graph hop | 0.064 | 0.075 | 0.014 | 0.057 | 0.111 |
| +cross-encoder rerank50 (dev only) | 0.147–0.160 | — | — | — | — |

Levers, straight:
- **Better embedder + full schema text: biggest win** (+4 test
  points over MiniLM trunc). Aliases help precision@1/MRR most.
- **Decomposition (heuristic clauses, mean 3.64/task, 0 LLM
  tokens): +2 points**, best R@50 0.443 dev. Per-subtask clause
  hits: top-1 16.2%, top-3 29.4% of 1,820 clauses contain a gold
  tool — one-from-many per subtask is still weak.
- **Namespace-as-feature: +1 point**, and cuts schema tokens@10
  (2,845 dev vs 4,486 decompose-hybrid; +1,497 index charged).
- **Hybrid BM25+embedding hurts** vs embedding alone (BM25 drag).
- **Namespace tree/graph tag traversal: fast, relevance poor**
  (R@10 0.072–0.096). Tag overlap cannot bridge prompt→tool
  vocabulary. Graph hop helps R@50/completeness slightly.
- **Cross-encoder rerank hurts** (dev R@10 0.237→0.160) and costs
  ~6,400 pair tokens/query + seconds of latency. Rejected.
- Gold-type (best config, test): action R@10 0.322, search 0.238,
  discovery 0.137 — orientation tools remain the hole.
- Loaded-set size for completeness is >100 tools at p50 for
  merged rankings (capped), ~200 for single-query embedding:
  one-shot shortlisting cannot deliver completeness; iterative
  `request_more_tools` per subtask is the product shape.

## Tail latency (warm, single query, this VM 1.5 CPU)

| Strategy | n | p50 ms | p99 | p99.9 | p99.99 | max |
|---|---|---|---|---|---|---|
| namespace tree m3 | 10,500 | 0.179 | 0.302 | 0.505 | 2.262 | 2.448 |
| BM25+aliases | 10,500 | 0.534 | 0.841 | 2.691 | 3.089 | 30.6 |
| embedding bge | 1,050 | 103.6 | 196.2 | 211.6 | 298.5* | 298.5 |
| hybrid | 1,050 | 104.6 | 211.2 | 250.1 | 260.6* | 260.6 |
| decompose hybrid | 300 | 251.4 | 455.7 | 492.5* | 492.5* | 492.5 |
| rerank50 (comparison) | 150 | 2,358 | 3,063 | 3,330* | 3,330* | 3,330 |

\* n < 10,000: p99.99 is the max, not a measured percentile —
stated honestly. Only tree/BM25 have true p99.99 samples.
Tradeoff is stark: millisecond strategies (tree/BM25) have poor
relevance; relevant strategy (embedding) costs ~100 ms p50 /
~300 ms tail per query on this CPU, decomposition ~250–500 ms.
Optimising embedding serving (smaller model, ONNX threads,
batching subqueries) is required before any latency claim.

## Data structure / algorithm

Namespace tree (`scripts/nstree.py`): root → server namespace →
tool; each node carries mechanical schema-only tags; routing =
idf-weighted tag-overlap binary decisions per level, descend
top-m namespaces, rank tools inside; graph cross-links via rare
shared tags (df≤8), one-hop boost. O(servers + loaded tools) set
arithmetic — hence sub-ms — but relevance ceiling is tag
vocabulary. Namespace-as-feature keeps the tree signal as a score
boost on embedding ranking instead of a hard filter: that is the
supported use.

Reproduce: `scripts/run_phasec.py` (dev), `--final` (test once),
`scripts/bench_latency.py`. Raw aggregates:
`data/mcpatlas_phasec_dev.json`, `data/mcpatlas_phasec_final.json`,
`data/mcpatlas_phasec_latency.json`. Rerank test arm not run:
dev ablation already rejected it (hurts + seconds + tokens).
