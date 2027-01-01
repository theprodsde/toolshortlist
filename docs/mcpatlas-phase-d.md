# Phase D: surpassing the bar — cold start vs with history

> **Superseded as project headline:** the cold candidate that followed
> this phase reaches R@10 0.3746 / C@20 0.1057 cold (R@10 bar crossed,
> C@20 bar still not met cold). See [results.md](results.md) and
> [mcpatlas-cold-candidate.md](mcpatlas-cold-candidate.md). This report
> stays as Phase D history.

Pre-declared bar (Phase C): test R@10 ≥ 0.35 and
completeness@20 ≥ 0.15, MCP-Atlas prompt-only, 331 tools,
dev 150 / test 350 frozen split, no LLM in the decision path.

## Result, straight

**With usage history, the bar is surpassed by a wide margin.
Cold start, it is not — yet.**

| Arm | dev R@10 | test R@10 | test R@20 | test C@20 |
|---|---|---|---|---|
| Phase C best (bge-base, round-robin) | 0.244 | 0.268 | — | 0.057 |
| bge-base clause-max, package index text | 0.250 | 0.249 | 0.321 | 0.051 |
| bge-base + discovery entrypoints | 0.278 | 0.254 | 0.353 | 0.054 |
| Qwen3-Embedding-0.6B-Q clause-max | 0.286 | 0.290 | 0.396 | 0.066 |
| Qwen + discovery entrypoints | 0.346 | **0.328** | 0.434 | 0.071 |
| Qwen + discovery + **usage history** | 0.478* | **0.511** | 0.676 | **0.326** |

\* dev history number is 5-fold cross-validated within dev;
test history is trained on dev episodes only. No test labels
were used for tuning or training.

## What moved the numbers

1. **Stronger embedder** (Qwen3-Embedding-0.6B quantized vs
   bge-base): +4 R@10 points test. Arctic-embed-m was worse
   (dev 0.223); cross-encoder rerank still hurts; multi-field
   mean(name, description) helped bge (dev 0.305 with discovery)
   but not Qwen, whose single index vector is best.
2. **Clause-max aggregation** instead of round-robin quota
   merge: a tool's score is its best subquery match.
3. **Discovery-entrypoint boost**: orientation tools
   (list/browse entrypoints) of namespaces present in the
   base top-20 get +0.10 cosine. Discovery gold was the hole
   (Phase C R@10 0.137); this is +4 test points for Qwen.
   In the package, entrypoint-ness is explicit catalogue
   metadata (`Tool.entrypoint` / `discovery_ids`), never
   inferred from names; this harness derives it from names
   and discloses that.
4. **Usage history** (opt-in, off by default): log-frequency
   prior + co-occurrence from past successful episodes.
   This is the big lever — and the one to read carefully.

## The history caveat, in full

A frequency prior **alone, ignoring the query**, scores
dev R@10 0.262 — above cold-start retrieval. MCP-Atlas
trajectories reuse a small set of popular tools, so much of
the history gain is trajectory-frequency bias, not better
query understanding. In deployment the gain depends on how
repetitive your workload is and how much history you have;
it will be near zero for novel tasks and can hurt
rare-but-correct tools. That is why history is a separate,
labelled arm and never blended into the cold-start headline:
**cold start is 0.328 / 0.071, still below the bar.**

## Latency trade-off

Qwen3-0.6B-Q is a 0.6B model: embedding 1,820 clauses took
~68 minutes on this 1.5-CPU VM (~2.2 s/clause amortised,
batch 32), vs bge-base ~6 minutes for the same set.
Per-query embedding latency on this throttled VM (contended
by a parallel benchmark, so treat as upper bound): bge-base
single-query p50 ~780 ms in that run vs 104 ms measured
uncontended in Phase C. BM25 route p50 1.2 ms, with
prior+discovery 2.2 ms (n=10,000; tail inflated by VM
preemption). Serving Qwen at millisecond latency needs
ONNX optimisation / smaller distilled model / GPU — the
quality/latency frontier is: BM25 (ms, R@10 0.133) →
bge-base (~100 ms, 0.254) → Qwen (seconds on this CPU,
0.328), all +discovery, cold.

## Next levers for cold start

- Better embedder serving (distilled/quantized smaller
  Qwen-class, ONNX threads) to make the quality arm usable.
- Learned sparse / SPLADE-style expansion.
- Completeness remains the weak metric cold (0.071 vs
  0.15 bar): iterative `expand()` per subtask is the
  product answer; one-shot completeness needs agent-in-loop
  measurement, not a bigger shortlist.

Reproduce: `scripts/run_phase_d.py` (embeddings cached,
hash-keyed). Raw aggregates: `data/mcpatlas_phase_d.json`.
ToolRet: unchanged arms (BM25/hybrid) — Qwen over 44,453
docs was not run on this CPU; no regression claim is made
for ToolRet beyond the recorded Phase A numbers.
