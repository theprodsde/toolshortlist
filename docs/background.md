# Background: why tool selection, how the market does it, where toolshortlist fits

## One-line answer
The problem is real and now validated by every major lab — but the labs have
shipped the basic version. toolshortlist is NOT better than Claude/OpenAI/Gemini
tool search today on accuracy, and cannot win as "another tool search". It can
win only as the provider-neutral, no-LLM, measurable client-side layer:
completeness for multi-tool tasks, permission/tenant filtering before the model
sees anything, offline/on-prem, and reproducible public benchmarks. If we are
not willing to build that wedge (ANN serving + completeness + gateway
integration), park it.

## How the market does it now (all converged on the same pattern)
Pattern: defer schemas, model searches, load 3-10 full definitions, cache prefix
preserved. Selection = LLM query generation + server-side lexical/semantic search.

- Claude (Anthropic): tool_search_tool regex or BM25 variants, defer_loading.
  58 tools ~55k tokens upfront; tool search ~85% reduction, loads 3-5 tools.
  Accuracy internal MCP eval: Opus 4 49->74%, Opus 4.5 79.5->88.1% (unpublished
  dataset). Limit 10,000 deferred tools/request. Still send all definitions in
  request body; only context is saved. Extra round-trip per search.
  https://platform.claude.com/docs/en/agents-and-tools/tool-use/tool-search-tool
- OpenAI: Responses API tool_search, defer_loading, namespaces (<10 functions
  each recommended; model sees only namespace name+description), hosted or
  client-executed search. Client-executed = exactly toolshortlist's slot.
  https://openai.github.io/openai-agents-python/tools/
- Gemini: Tool Retrieval preview (Nov 2026), defer_loading, name+short
  description visible (~26 tokens/tool), schema on demand, server or client
  retrieval, MCP server deferral. No published accuracy/latency benchmark.
  https://blog.google/innovation-and-ai/technology/developers-tools/gemini-api-tool-retrieval/
- Gateways/products: Stacklok MCP Optimizer hybrid semantic+BM25 find_tool/
  call_tool, claims 94% vs Anthropic 34% on 2,792 tools (vendor-run, synthetic
  queries), 60-85% token cut. Arcade Tool Recommendation: ToolRet
  Completeness@10 45.2% vs BM25 28.8% same harness; whole-run bill -13.6% vs
  100-tool static list. MCP-Zero: LLM active request + hierarchical server->tool
  routing, 98% token cut on APIBank (2025).
- Independent caution: whole-run savings are 9-47% of tokens, not 85-99%
  (that is tool-definition tokens only); tool search can backfire when
  retrieval misses; accuracy loss from long lists is model-dependent.

## TC / SC / tokens at 1k-200k (measured synthetic index + arithmetic)
Assumptions: full schema ~190 tok/tool (98 GitHub tools=18,955 measured);
name+short-desc ~26 tok/tool (Gemini figure). Shortlist load = 10 tools ~1.9k tok.

| Tools | All schemas | Name+desc only | Shortlist 10 | BM25 p50/p99* | Dense brute 384d* | Dense mem |
|---:|---:|---:|---:|---:|---:|---:|
| 1k | 190k | 26k | ~1.9k | 0.012/0.032ms | 0.38ms | 2MB |
| 10k | 1.9M | 260k | ~1.9k | 0.085/0.142ms | 3.8ms | 15MB |
| 50k | 9.5M | 1.3M | ~1.9k | 0.45/1.27ms | 19.6ms | 77MB |
| 200k | 38M | 5.2M | ~1.9k | 2.77/6.90ms | 79.7ms | 307MB |

*Own synthetic inverted-index/numpy measurement on this VM, 200 queries,
20-token docs, 5k vocab — order-of-magnitude, not a product benchmark.

Complexity:
- Feed-all: tokens O(N) per turn, attention cost grows with context; impossible >~1k.
- Name+desc deferral (Gemini/OpenAI individual): tokens still O(N) at 26/tool —
  200k tools = 5.2M tokens, still impossible. Namespaces fix this: O(#namespaces).
- BM25 inverted index: query O(sum posting lists of query terms) ~ sublinear in
  practice, index SC O(total terms). Fastest, weakest semantics.
- Dense brute force: query O(N*d), SC O(N*d) — 200k x 384 = 307MB float32,
  ~80ms/query here. ANN/HNSW: ~O(log N) query, SC ~1.3-2x vectors. Required >50k.
- Namespace tree hard routing: O(depth + leaf size) but accuracy ceiling =
  namespace recall; measured MCP-Atlas top-3 namespace coverage 24.2%,
  namespace-first R@10 0.156 vs oracle 0.563. Soft namespace signal wins.
- LLM-in-loop search (labs): +1 model round-trip (seconds, Stacklok measured
  5.75-12s end-to-end) vs no-LLM router milliseconds. This is our speed edge.

## toolshortlist today, honestly
- MCP-Atlas test (331 tools, multi-tool): core BM25 R@10 0.167/C@20 0.020;
  embedding cold 0.3746/0.1057 (C@20 bar 0.15 not met); candidate_v2 dev
  C@20 0.153 unconfirmed on frozen test.
- ToolRet 44,453 tools: hybrid R@10 0.398 (independent harness: hybrid hit@10
  0.525 full catalog — different metric/harness, not comparable directly).
- Token: 98 tools 18,955 -> ~1,481 = 92.2% fewer (budget-set).
- Latency: BM25 p50 0.53ms at 331 tools; embedding Qwen ~2.2s/clause CPU —
  serving is the weak point, no ANN yet, brute-force cosine.
- Verdict vs market: accuracy BELOW Stacklok/Arcade claims and lab tool search
  on their evals; completeness (the multi-tool metric that matters) is weak
  everywhere (best untrained <=10% AppWorld C@16 in literature) — that is the
  open problem worth solving. Speed/no-LLM/provider-neutral/offline: genuinely
  differentiated. Token saving: same class as everyone, not unique.

## Recommendation
Continue ONLY with repositioning: "the measurable, provider-neutral,
permission-aware tool router for multi-tool completeness" — client-executed
search slot that OpenAI/Gemini explicitly leave open. Build order:
1. ANN (HNSW) + quantized embeddings, p99 <50ms at 200k, publish scaling curve.
2. Completeness-first ranking (set cover / dependency expansion), frozen-test
   candidate_v2, target C@20 >=0.15 cold then >=0.25.
3. Permission/tenant pre-filter + audit trace (labs cannot do this client-side).
4. MCP gateway mode find_tool/call_tool drop-in; head-to-head vs Anthropic BM25
   tool search on same public corpus, publish losses.
Kill criteria: if C@20 cold stays <0.15 after completeness work, or p99 serving
>200ms at 50k, park and fold learnings into agent-memory-sdk/SecondShift.

## How toolshortlist works (summary)

See [How selection works](how-selection-works.md) for the full mechanics: catalogue indexing (namespace + name + description + parameters + aliases), clause decomposition with no LLM in the decision path, BM25 core or clause-max embedding ranking over the flat catalogue, namespace as a soft diversity signal (hard namespace-first routing measured worse — see above), token-budget fill, abstention and an auditable trace. The wedge additions are documented in the permissions/gateway and ANN serving docs as they land.

## Wedge plan and kill criteria

Direction (2027-01-01): the measurable, provider-neutral, permission-aware, no-LLM router for multi-tool completeness — the client-executed search slot the labs leave open. Build order: permission pre-filter + audit, MCP gateway (`find_tool`/`call_tool`), ANN + int8-quantized serving with a published 1k-200k scaling curve, completeness-first ranking, head-to-head vs Anthropic-style BM25 tool search on the same public corpus with losses published.

Kill criteria, stated in advance: if cold C@20 stays below 0.15 after completeness work, or p99 serving exceeds 200 ms at 50k tools, the project is parked and learnings fold into agent-memory-sdk / SecondShift. Dated checkpoints: candidate_v2 frozen confirmation by 2027-01-03, wedge surface live by 2027-01-24, serving proof by 2027-02-07, completeness candidate by 2027-02-14, final keep/park decision 2027-02-21.
