# ANN serving: int8-quantized index

`toolshortlist.ann_index` replaces the brute-force
float cosine scan in the Router's embedding arm with an int8-quantized
index plus IVF-style coarse-cluster pruning, without a new hard
dependency: pure stdlib, NumPy used when available, `hnswlib` optional
behind a lazy-import adapter.

## Files

- `src/toolshortlist/ann_index.py` — `Int8VectorIndex` (exact quantized scan + IVF ANN +
  permission pre-filter), `HnswlibIndex` adapter, `recall_at_k` and
  `exact_float_search` helpers.
- `benchmarks/bench_ann.py` — synthetic benchmark (clustered default,
  `--distribution random` for the adversarial isotropic case).
- `tests/test_ann_index.py` — 18 tests
- `src/toolshortlist/router.py` — `ann_index_factory` integration: candidate generation + exact re-scoring + brute-force fallback
- `tests/test_router_integration.py` — ANN recall vs exact, `allowed_ids` masking with policy, fallback, forged-backend leak test
- `benchmarks/bench_*.json` — raw results of the runs quoted below.

## API

```python
from toolshortlist.ann_index import Int8VectorIndex

index = Int8VectorIndex()                 # nlist/nprobe auto; seed fixed
index.build(tool_ids, tool_vectors)       # float vectors, dim e.g. 384
index.search(query_vec, k=50)             # IVF ANN -> [(id, cosine), ...]
index.search(query_vec, k=50, allowed_ids=permitted_tool_ids)
index.search_exact(query_vec, k=50)       # exact int8 scan, no pruning
index.memory_bytes()                      # serving memory estimate
index.recall_vs_exact(queries, tool_ids, tool_vectors, k=10)
```

Permission semantics: `allowed_ids` is a pre-filter — a disallowed tool
can never be returned. Small allowed sets (≤2048) are scanned exactly, so
narrow permissions get exact-within-permissions results. Large allowed
sets use IVF + mask with adaptive probe expansion: if the nearest
clusters contain too few permitted candidates (permission set correlated
with topic clusters), `nprobe` doubles until enough permitted candidates
are scanned, so a full top-k is returned whenever k permitted tools
exist.

Quantization: per-vector symmetric int8 (`scale = max|component|/127`),
float query scored against int8 rows. Serving memory ≈ `dim + 4` bytes
per tool plus ids/dict overhead — measured 3.1× smaller than raw float32
at every size below (ids included).

## Measured results (2027-01-01, this shared VM)

Python 3.12.3, NumPy 1.26.4, 4 CPUs visible (shared VM — absolute
latencies indicative, not an SLO), dim 384, 300 queries, k=10,
single-query sequential. Synthetic clustered data: 128 topic centres,
per-component noise σ=0.045, held-out queries from the same centres.
Recall@10 is vs exact float search. p99.9 over 300 queries is near-max.

| N | mode | p50 ms | p99 ms | p99.9 ms | recall@10 | memory |
|---:|---|---:|---:|---:|---:|---:|
| 1k | exact-float | 0.39 | 1.15 | 1.96 | 1.000 | — |
| 1k | ivf (=exact, nlist 1) | 0.39 | 0.55 | 0.58 | 0.995 | 0.48 MB |
| 10k | exact-float | 3.78 | 4.32 | 5.74 | 1.000 | — |
| 10k | exact-quantized | 3.58 | 5.97 | 7.72 | 0.989 | 4.85 MB |
| 10k | ivf nprobe 7/100 | 0.37 | 0.63 | 1.01 | 0.989 | |
| 50k | exact-float | 19.42 | 24.91 | 29.70 | 1.000 | — |
| 50k | exact-quantized | 17.79 | 23.44 | 25.42 | 0.981 | 24.71 MB |
| 50k | **ivf nprobe 14/224** | **1.34** | **1.89** | **2.38** | **0.981** | |
| 50k | ivf nprobe 56/224 | 5.09 | 7.49 | 8.32 | 0.981 | |
| 50k | ivf allowed-1% (500 tools) | 0.36 | 0.61 | 0.67 | 0.992* | |
| 200k | exact-float | 76.37 | 91.86 | 100.05 | 1.000 | — |
| 200k | exact-quantized | 72.05 | 82.43 | 89.19 | 0.976 | 97.71 MB |
| 200k | **ivf nprobe 16/256** | **4.98** | **7.55** | **8.25** | **0.976** | |
| 200k | ivf nprobe 64/256 | 18.58 | 22.73 | 24.27 | 0.976 | |
| 200k | ivf allowed-1% (2000 tools) | 1.56 | 6.32 | 7.61 | 0.998* | |

\* recall within the permitted set. Float32 raw at 200k would be
307.20 MB. Build time: 0.01s / 2.7s / 8.5s / 25.6s for 1k/10k/50k/200k
(offline cost; k-means training dominates).

### Honest caveats

- **Cluster structure is doing the work.** On isotropic random vectors
  at 50k, IVF recall@10 collapses to 0.161 at default nprobe and 0.453
  at 4× nprobe (exact-quantized recall stays 0.986). Real tool
  embeddings sit between these extremes; nprobe must be tuned to a
  recall target on real embeddings before any serving claim.
- Even with zero cluster structure, the exact int8 scan is 23.4ms p99 at
  50k and 82.4ms at 200k — so the 50k kill line does not depend on IVF
  working, only the 200k p99<50ms target does.
- This fixes search, not encoding: Qwen at ~2.2s/clause on CPU still
  dominates end-to-end latency by ~1000× over IVF search. The encoder
  (smaller model, ONNX/int8 runtime, clause-embedding cache) is the
  remaining serving bottleneck.
- hnswlib is not installed in this environment, so the adapter is
  tested only for its clear-error path here.

## Kill-criterion verdict (serving half)

- p99 > 200ms at 50k tools → park: **not triggered.** IVF p99 1.89ms;
  even exact quantized scan 23.44ms — both >8× under the line.
- Target p99 < 50ms at 200k: **met on clustered synthetic** (7.55ms,
  recall 0.976), conditional on real embeddings having usable cluster
  structure at a tuned nprobe.

## Router integration (implemented)

```python
from toolshortlist import Router
from toolshortlist.ann_index import Int8VectorIndex

router = Router(
    catalogue, embedder=embedder, strategy="embedding",  # or "hybrid"
    policy=policy,  # optional; composes with allowed_ids masking
    ann_index_factory=lambda: Int8VectorIndex(nlist=224, nprobe=14),
    ann_candidate_k=200,  # optional; default max(100, 10 * top_k)
)
result = router.route(query, top_k=10, principal=principal)
result.trace.ann_used       # True when ANN generated candidates
result.trace.ann_fallback   # True when brute force served instead
```

How it works:

1. **The router builds the index** — one fresh backend per
   embedding field, from its own document vectors, so the index
   can never disagree with the router about what was embedded.
   The factory must return a new object per call
   (`Int8VectorIndex` and `HnswlibIndex` both satisfy the
   `AnnBackend` protocol structurally). Rebuild the router on
   catalogue change; there is no incremental update.
2. **ANN generates candidates, exact cosines rank them.** Per
   subquery and field the backend returns `ann_candidate_k`
   candidates (plus the count of excluded permitted tools, so
   expansion cannot starve the shortlist), masked by the policy's
   permitted ids as `allowed_ids`. Candidates are re-checked
   against the permitted set and re-scored with exact float
   cosines (mean over fields), so scores, abstention floor and
   hybrid RRF inputs keep their exact meaning — only recall is
   approximate. A buggy/forged backend returning forbidden or
   unknown ids cannot leak: they are dropped before scoring.
3. **Brute-force fallback, never silent.** No factory = exact
   scan (the default). A build failure (hnswlib missing, a zero
   embedding the int8 index rejects), a search failure, or an
   empty candidate set falls back to the exact scan for that
   call, logs a warning, and sets `trace.ann_fallback` +
   `ann_fallback_reason` (exception type only). Small permitted
   pools (≤ candidate fetch) deliberately use the exact scan:
   `ann_used=False, ann_fallback=False`.
4. **Rejected combinations fail loud at construction** instead of
   being silently ignored: ANN without an embedder, ANN with
   `strategy="bm25"`, `ann_candidate_k` without a factory, and
   ANN with `cold_config` — the cold pipeline scores the full
   permitted set (clause-max + BM25 blend + namespace-MMR) and
   candidate truncation would change its measured behaviour
   unvalidated. Use `embedding`/`hybrid` with ANN, or cold
   without it, until a cold+ANN variant is benchmarked.
5. **Recall guardrail still applies.** The integration test
   measures recall@10 vs the exact router on a clustered fixture
   (1.0 at candidate_k=40 on 1,200 tools; ≥0.9 asserted) — that
   is a fixture check, not a serving claim. Tune `nprobe` /
   `ann_candidate_k` on real tool embeddings to a stated recall
   floor vs exact, per the caveats above; isotropic embeddings
   collapse IVF recall regardless of the router wiring.
6. **Costs to budget.** Policy evaluation is O(tools × rules)
   per call and `allowed_ids` masking is O(allowed) inside the
   index (skipped when the policy permits everything); neither
   is cached yet. The encoder remains the end-to-end bottleneck
   (see caveats) — ANN fixes search, not encoding.

