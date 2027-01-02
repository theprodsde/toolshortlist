# toolshortlist docs

Start here:

- [Adding your tools](adding-tools.md) — from_mcp / from_json /
  from_tools, fields that route well, errors
- [How selection works](how-selection-works.md) — ranking,
  token_budget, expansion, abstention, trace
- [Run it in the terminal](run-in-terminal.md) — install,
  examples with expected output, tests (no CLI; it is a library)
- [Background and market](background.md) — why tool selection, how Claude/OpenAI/Gemini do it, TC/SC at 1k-200k, honest verdict, wedge + kill criteria
- [Permissions and gateway](permissions-gateway.md) — deny-by-default pre-filter before ranking, audit, find_tool/call_tool
- [ANN serving](ann-serving.md) — int8-quantized index, IVF pruning, measured 1k-200k scaling
- [Where to use](where-to-use.md) — offers, fit, non-fit
- [Setup and measured token saving](token-saving.md)
- [API contracts](api-contracts.md)
- [Measured results](results.md) — canonical best-by-mode numbers
- [Requirements](REQUIREMENTS.md) · [Architecture](ARCHITECTURE.md)
  · [Roadmap](ROADMAP.md) — design history; Architecture predates
  the shipped API, see its banner
- [Dataset card](dataset.md)

Benchmark evidence (public data, losses included):

- [ToolRet Phase A](toolret-phase-a.md)
- [MCP-Atlas Phase B](mcpatlas-phase-b.md) ·
  [Phase C](mcpatlas-phase-c.md) ·
  [Phase D](mcpatlas-phase-d.md) ·
  [Cold candidate](mcpatlas-cold-candidate.md)
- [Expand simulation](expand-simulation.md) ·
  [Scaling curve](scaling-curve.md) ·
  [Hard slice](hard-slice.md)
- [candidate_v2 pre-registration](benchmarks/candidate-v2-preregistration.md)
  — frozen-test confirmation protocol, registered before scoring
- [candidate_v2 confirmation](benchmarks/candidate-v2-confirmation.md)
  — frozen-test result: **FAIL**, 39/350 vs >= 53/350 required;
  recommended() unchanged, bar not met
- [Completeness E1/E2 record](benchmarks/completeness-e1-e2.md)
  — dev ablation, neither lane clears the +3 bar, lanes closed
- [Completeness E3/E4 record](benchmarks/completeness-e3-e4.md)
  — dev cross-encoder rerank (Δ0 tasks, seconds/task) and
  multi-vector fields (Δ-3, deep-miss rises): neither promotes,
  seams ship default-off, lanes closed as measured
- [Completeness learned/expansion/co-occurrence](benchmarks/completeness-learned-expansion.md)
  — dev: learned ranker deployable nested 25/150 (bar 26, deep
  misses 148->71), PRF/RM3/ensemble do not promote (best 24),
  usage-history co-occurrence tail 31-44/150 as CV proxy with
  popularity/template caveats; seams ship default-off
- [Trained stack](benchmarks/trained-stack.md)
  — dev only, frozen unspent: diagonal adapter entry score as
  a learned-ranker feature (`adapter_entry`), nested CV
  complete 31/150 (bar 26), R@10 0.4408 / R@20 0.6205, deep
  misses 24, latency p50/p99 8.33/14.29 ms encoder excluded;
  opt-in default-off, no bundled weights, recommended()
  unchanged
- [Head-to-head vs Anthropic-style BM25](benchmarks/head-to-head-anthropic-bm25.md)
  — dev n=150, reimplementation not the Anthropic product;
  core BM25 ties/loses, cold embedding wins at ~250x latency

Community: [Discussions](https://github.com/theprodsde/toolshortlist/discussions)
· [Contributing](../CONTRIBUTING.md)
