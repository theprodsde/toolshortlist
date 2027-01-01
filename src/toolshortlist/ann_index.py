"""Int8-quantized vector index with IVF-style coarse-cluster pruning.

Standalone serving module for the toolshortlist wedge (provider-neutral,
no-LLM, permission-aware completeness router).  It has no hard dependency
beyond the standard library; NumPy is used when available and is strongly
recommended above a few thousand vectors.  ``hnswlib`` is supported through
an optional adapter (:class:`HnswlibIndex`) that lazy-imports it and raises
a clear error when it is not installed.

Design
------
* Cosine similarity.  Vectors and queries are L2-normalised; a zero or
  non-finite vector is rejected rather than silently scored.
* Int8 scalar quantization with a per-vector symmetric scale
  (``scale = max|component| / 127``).  Serving storage is therefore
  ``dim`` bytes per vector plus a 4-byte scale, versus ``4 * dim`` bytes
  for float32.  Scores are ``scale_i * dot(query, int8_i)`` with a float
  query, which keeps quantization error small (see the benchmark's
  exact-quantized recall row).
* Two search paths over the same storage:

  - :meth:`Int8VectorIndex.search_exact` -- exact scan of every quantized
    vector.  This is the correctness ceiling for the quantized index.
  - :meth:`Int8VectorIndex.search` -- IVF-style ANN: vectors are assigned
    to coarse clusters found by deterministic seeded k-means-lite, stored
    physically grouped by cluster, and a query only scans the ``nprobe``
    clusters whose centroids are closest to it.

* Permission pre-filtering: ``allowed_ids`` restricts results to a caller
  supplied set *before* ranking, so a disallowed tool can never surface.
  When the allowed set is small (``<= small_allowed_threshold``) the index
  scans exactly those vectors instead of probing clusters, so a narrow
  permission set gets exact-within-permissions results and never loses a
  permitted tool to cluster pruning.  For a large allowed set, probing
  expands adaptively (doubling ``nprobe``) until enough permitted
  candidates have been scanned -- a permission set correlated with topic
  clusters (e.g. only billing tools permitted, query about chat) would
  otherwise return fewer than ``k`` results, or none, from the nearest
  clusters alone.  Unknown ids in ``allowed_ids`` are ignored (they cannot
  match anything, and ignoring them avoids leaking which ids exist through
  error behaviour).

Build is chunked: it never materialises a full float32 copy of the corpus,
so peak build memory is the caller's input plus the quantized index.
"""

from __future__ import annotations

import math
import random
import sys
from array import array
from collections.abc import Hashable, Iterable, Sequence
from typing import Any

try:  # NumPy is an accelerator, not a hard dependency.
    import numpy as np
except ImportError:  # pragma: no cover - exercised by monkeypatching in tests
    np = None  # type: ignore[assignment]

Id = Hashable
SearchResult = list[tuple[Id, float]]

_INT8_MAX = 127
_CHUNK = 8192
# Pure-Python k-means is O(sample * nlist * dim); keep it bounded so the
# no-NumPy fallback stays usable for small catalogs instead of hanging.
_PY_MAX_NLIST = 32
_PY_TRAIN_SAMPLE = 512


def recall_at_k(retrieved: Sequence[Id], relevant: Sequence[Id],
                k: int | None = None) -> float:
    """Fraction of the exact top-``k`` ids present in the retrieved top-``k``.

    ``relevant`` is the exact ranking (best first).  The denominator is the
    number of relevant ids considered, so a corpus smaller than ``k`` is not
    penalised.  An empty relevant set is vacuously perfect (1.0).
    """
    if k is not None:
        if k < 1:
            raise ValueError("k must be >= 1")
        retrieved = retrieved[:k]
        relevant = relevant[:k]
    if not relevant:
        return 1.0
    return len(set(retrieved) & set(relevant)) / len(set(relevant))


def exact_float_search(ids: Sequence[Id], vectors, query,
                       k: int = 10,
                       allowed_ids: Iterable[Id] | None = None
                       ) -> SearchResult:
    """Reference exact cosine search over unquantized float vectors.

    This is the ground truth the quantized / IVF paths are measured
    against.  It is O(N * dim) and keeps no index state.
    """
    if k < 1:
        raise ValueError("k must be >= 1")
    if len(ids) != len(vectors):
        raise ValueError("ids and vectors must have the same length")
    allowed = None if allowed_ids is None else set(allowed_ids)
    q = [float(x) for x in query]
    q_norm = math.sqrt(sum(x * x for x in q))
    if q_norm == 0.0 or not math.isfinite(q_norm):
        raise ValueError("query must be finite and non-zero")
    q = [x / q_norm for x in q]

    scored: SearchResult = []
    for pos, vec_id in enumerate(ids):
        if allowed is not None and vec_id not in allowed:
            continue
        vec = vectors[pos]
        if len(vec) != len(q):
            raise ValueError("vector dimension does not match query")
        dot = 0.0
        norm_sq = 0.0
        for a, b in zip(vec, q):
            a = float(a)
            dot += a * b
            norm_sq += a * a
        if norm_sq == 0.0 or not math.isfinite(norm_sq):
            raise ValueError("vectors must be finite and non-zero")
        scored.append((vec_id, dot / math.sqrt(norm_sq)))
    scored.sort(key=lambda item: -item[1])
    return scored[:k]


def _mean_recall(search_fn, queries, ids, vectors, k, allowed_ids=None):
    """Mean recall@k of ``search_fn(query) -> results`` vs exact float."""
    if not queries:
        raise ValueError("queries must be non-empty")
    total = 0.0
    for query in queries:
        exact = [i for i, _ in exact_float_search(
            ids, vectors, query, k=k, allowed_ids=allowed_ids)]
        approx = [i for i, _ in search_fn(query)]
        total += recall_at_k(approx, exact, k=k)
    return total / len(queries)


class Int8VectorIndex:
    """Int8-quantized cosine index with exact scan and IVF ANN search.

    Parameters
    ----------
    nlist:
        Number of coarse IVF clusters.  ``None`` (default) picks
        ``round(sqrt(N))`` capped at 256 (32 without NumPy), or 1 for
        catalogs of at most 1024 vectors where an exact scan is already
        cheap.  ``nlist=1`` disables pruning.
    nprobe:
        Default number of clusters scanned per query.  ``None`` picks
        ``ceil(nlist / 16)``.  Can be overridden per search; raising it
        trades latency for recall, and ``nprobe >= nlist`` is exact.
    seed:
        Seed for k-means initialisation / training-sample selection.
        Builds are deterministic for a given seed and input order.
    train_sample:
        Maximum vectors used to train centroids.
    kmeans_iters:
        Maximum Lloyd iterations (stops early when assignments stabilise).
    small_allowed_threshold:
        Allowed-set size at or below which permission-filtered search scans
        exactly the allowed vectors instead of probing clusters.
    """

    def __init__(self, nlist: int | None = None,
                 nprobe: int | None = None, seed: int = 0,
                 train_sample: int = 8192, kmeans_iters: int = 12,
                 small_allowed_threshold: int = 2048) -> None:
        if nlist is not None and nlist < 1:
            raise ValueError("nlist must be >= 1")
        if nprobe is not None and nprobe < 1:
            raise ValueError("nprobe must be >= 1")
        if train_sample < 1 or kmeans_iters < 1:
            raise ValueError("train_sample and kmeans_iters must be >= 1")
        if small_allowed_threshold < 0:
            raise ValueError("small_allowed_threshold must be >= 0")
        self._nlist_arg = nlist
        self._nprobe_arg = nprobe
        self.seed = seed
        self.train_sample = train_sample
        self.kmeans_iters = kmeans_iters
        self.small_allowed_threshold = small_allowed_threshold

        self.dim: int | None = None
        self.nlist: int = 0
        self.nprobe: int = 0
        self._ids: list[Id] = []          # physically ordered by cluster
        self._pos: dict = {}              # id -> position in _ids
        self._offsets: list[int] = [0]    # cluster slice boundaries
        self._q: Any = None                    # np int8 (N, dim) | list[array('b')]
        self._scales: Any = None               # np float32 (N,) | list[float]
        self._centroids: Any = None            # np float32 (nlist, dim) | list[list]

    # ------------------------------------------------------------------ API

    def __len__(self) -> int:
        return len(self._ids)

    @property
    def ids(self) -> list[Id]:
        """Indexed ids (cluster order, not insertion order)."""
        return list(self._ids)

    def build(self, ids: Sequence[Id], vectors) -> Int8VectorIndex:
        """Build (or rebuild) the index from ``ids`` and float ``vectors``.

        ``vectors`` must be a sized, re-readable sequence of equal-length
        finite non-zero vectors (a list of lists or a 2-D NumPy array).
        The input is not mutated.
        """
        ids = list(ids)
        n = len(ids)
        if n == 0:
            raise ValueError("cannot build an index over zero vectors")
        if len(vectors) != n:
            raise ValueError("ids and vectors must have the same length")
        if len(set(ids)) != n:
            raise ValueError("ids must be unique")
        dim = len(vectors[0])
        if dim < 1:
            raise ValueError("vectors must have dimension >= 1")

        nlist = self._resolve_nlist(n)
        if np is not None:
            self._build_numpy(ids, vectors, dim, nlist)
        else:
            self._build_python(ids, vectors, dim, nlist)

        self.dim = dim
        self.nlist = len(self._offsets) - 1
        default_probe = max(1, math.ceil(self.nlist / 16))
        self.nprobe = min(self.nlist, self._nprobe_arg or default_probe)
        self._pos = {vec_id: pos for pos, vec_id in enumerate(self._ids)}
        return self

    def search(self, query, k: int = 10,
               allowed_ids: Iterable[Id] | None = None,
               nprobe: int | None = None) -> SearchResult:
        """IVF ANN search: scan only the ``nprobe`` nearest clusters.

        With ``allowed_ids`` the result is restricted to that set
        (pre-filter).  A small allowed set is scanned exactly; see the
        module docstring.
        """
        q = self._validate_query(query, k)
        allowed_pos = self._allowed_positions(allowed_ids)
        if allowed_pos is not None:
            if not allowed_pos:
                return []
            if len(allowed_pos) <= self.small_allowed_threshold:
                return self._score_positions(q, allowed_pos, k)
        probe = self.nprobe if nprobe is None else nprobe
        if probe < 1:
            raise ValueError("nprobe must be >= 1")
        probe = min(probe, self.nlist)
        if probe >= self.nlist:
            return self._score_all(q, k, allowed_pos)
        # Completeness guard: keep widening the probe until enough
        # (permitted) candidates have actually been scanned.  Without
        # this, a permission set that lives in different clusters than the
        # query returns < k results even though permitted tools exist.
        if allowed_pos is None:
            target = min(k, len(self._ids))
        else:
            target = min(len(allowed_pos), max(20 * k, 512))
        while True:
            clusters = self._nearest_clusters(q, probe)
            results, scanned = self._score_clusters(
                q, clusters, k, allowed_pos)
            if scanned >= target or probe >= self.nlist:
                return results
            probe = min(self.nlist, probe * 2)

    def search_exact(self, query, k: int = 10,
                     allowed_ids: Iterable[Id] | None = None
                     ) -> SearchResult:
        """Exact scan of every quantized vector (no cluster pruning)."""
        q = self._validate_query(query, k)
        allowed_pos = self._allowed_positions(allowed_ids)
        if allowed_pos is not None:
            if not allowed_pos:
                return []
            if len(allowed_pos) <= self.small_allowed_threshold:
                return self._score_positions(q, allowed_pos, k)
        return self._score_all(q, k, allowed_pos)

    def memory_breakdown(self) -> dict:
        """Serving-memory accounting in bytes, by component.

        Array components are exact.  Python-object components (ids, the
        id->position dict) are ``sys.getsizeof`` estimates and exclude the
        id objects' own payloads beyond their headers.
        """
        self._require_built()
        n, dim = len(self._ids), self.dim or 0
        if np is not None:
            quantized = int(self._q.nbytes)
            scales = int(self._scales.nbytes)
            centroids = int(self._centroids.nbytes)
        else:
            quantized = sum(len(row) for row in self._q)
            scales = sys.getsizeof(self._scales) + 24 * n
            centroids = sum(sys.getsizeof(c) + 24 * dim
                            for c in self._centroids)
        ids_bytes = sys.getsizeof(self._ids) + sum(
            sys.getsizeof(i) for i in self._ids)
        return {
            "quantized_vectors": quantized,
            "scales": scales,
            "centroids": centroids,
            "cluster_offsets": sys.getsizeof(self._offsets),
            "ids": ids_bytes,
            "id_index": sys.getsizeof(self._pos),
            "float32_equivalent": n * dim * 4,
        }

    def memory_bytes(self) -> int:
        """Total estimated serving memory (excludes float32_equivalent)."""
        breakdown = self.memory_breakdown()
        return sum(v for key, v in breakdown.items()
                   if key != "float32_equivalent")

    def recall_vs_exact(self, queries, ids: Sequence[Id], vectors,
                        k: int = 10, nprobe: int | None = None,
                        allowed_ids: Iterable[Id] | None = None) -> float:
        """Mean recall@k of IVF search vs exact float search.

        ``ids``/``vectors`` are the original unquantized corpus the exact
        reference is computed from.  ``allowed_ids`` is applied to both
        sides, measuring recall *within* the permitted set.
        """
        allowed = None if allowed_ids is None else list(allowed_ids)
        return _mean_recall(
            lambda q: self.search(q, k=k, allowed_ids=allowed,
                                  nprobe=nprobe),
            list(queries), ids, vectors, k, allowed_ids=allowed)

    # ------------------------------------------------------------- internal

    def _require_built(self) -> None:
        if self.dim is None:
            raise RuntimeError("index is not built yet; call build() first")

    def _resolve_nlist(self, n: int) -> int:
        if self._nlist_arg is not None:
            nlist = self._nlist_arg
        elif n <= 1024:
            nlist = 1
        else:
            nlist = round(math.sqrt(n))
        cap = 256 if np is not None else _PY_MAX_NLIST
        return max(1, min(nlist, cap, n))

    def _validate_query(self, query, k: int):
        self._require_built()
        if k < 1:
            raise ValueError("k must be >= 1")
        if len(query) != self.dim:
            raise ValueError(
                f"query dimension {len(query)} != index dimension {self.dim}")
        if np is not None:
            q = np.asarray(query, dtype=np.float32)
            norm = float(np.linalg.norm(q))
            if norm == 0.0 or not math.isfinite(norm):
                raise ValueError("query must be finite and non-zero")
            return q / norm
        q = [float(x) for x in query]
        norm = math.sqrt(sum(x * x for x in q))
        if norm == 0.0 or not math.isfinite(norm):
            raise ValueError("query must be finite and non-zero")
        return [x / norm for x in q]

    def _allowed_positions(self, allowed_ids) -> list[int] | None:
        if allowed_ids is None:
            return None
        seen = set()
        positions = []
        for vec_id in allowed_ids:
            pos = self._pos.get(vec_id)
            if pos is not None and pos not in seen:
                seen.add(pos)
                positions.append(pos)
        return positions

    def _finish_ordering(self, ids, assign: list[int], nlist: int) -> list[int]:
        """Return a stable cluster-grouped permutation; set offsets/ids."""
        order = sorted(range(len(ids)), key=lambda i: assign[i])
        counts = [0] * nlist
        for cluster in assign:
            counts[cluster] += 1
        offsets = [0]
        for count in counts:
            offsets.append(offsets[-1] + count)
        self._offsets = offsets
        self._ids = [ids[i] for i in order]
        return order

    # -- NumPy build -------------------------------------------------------

    def _build_numpy(self, ids, vectors, dim: int, nlist: int) -> None:
        n = len(ids)
        rng = np.random.default_rng(self.seed)
        sample_size = min(self.train_sample, n)
        sample_idx = np.sort(rng.choice(n, size=sample_size, replace=False))
        sample_set = set(int(i) for i in sample_idx)
        sample_rows = {}

        quantized = np.empty((n, dim), dtype=np.int8)
        scales = np.empty(n, dtype=np.float32)
        for start in range(0, n, _CHUNK):
            end = min(start + _CHUNK, n)
            block = self._float_block(vectors, start, end, dim)
            norms = np.linalg.norm(block, axis=1)
            if not np.all(np.isfinite(block)) or np.any(norms == 0):
                raise ValueError("vectors must be finite and non-zero")
            block = block / norms[:, None]
            max_abs = np.max(np.abs(block), axis=1)
            block_scales = (max_abs / _INT8_MAX).astype(np.float32)
            quantized[start:end] = np.clip(
                np.round(block / block_scales[:, None]),
                -_INT8_MAX, _INT8_MAX).astype(np.int8)
            scales[start:end] = block_scales
            for pos in range(start, end):
                if pos in sample_set:
                    sample_rows[pos] = block[pos - start].copy()

        sample = np.stack([sample_rows[int(i)] for i in sample_idx])
        centroids = self._train_centroids_numpy(sample, nlist, rng)
        nlist = int(centroids.shape[0])

        assign = np.empty(n, dtype=np.int64)
        for start in range(0, n, _CHUNK):
            end = min(start + _CHUNK, n)
            block = self._float_block(vectors, start, end, dim)
            block = block / np.linalg.norm(block, axis=1)[:, None]
            assign[start:end] = np.argmax(block @ centroids.T, axis=1)

        order = self._finish_ordering(ids, [int(a) for a in assign], nlist)
        order_arr = np.asarray(order, dtype=np.int64)
        self._q = quantized[order_arr]
        self._scales = scales[order_arr]
        self._centroids = centroids

    @staticmethod
    def _float_block(vectors, start: int, end: int, dim: int):
        if isinstance(vectors, np.ndarray):
            if vectors.ndim != 2 or vectors.shape[1] != dim:
                raise ValueError("vectors must be a 2-D array of equal "
                                 "dimension rows")
            return vectors[start:end].astype(np.float32, copy=True)
        block = np.asarray(vectors[start:end], dtype=np.float32)
        if block.ndim != 2 or block.shape[1] != dim:
            raise ValueError("vectors must all have the same dimension")
        return block

    def _train_centroids_numpy(self, sample, nlist: int, rng):
        if nlist == 1:
            centroid = sample.mean(axis=0, keepdims=True)
            norm = np.linalg.norm(centroid)
            return (centroid / norm).astype(np.float32) if norm else \
                sample[:1].astype(np.float32)
        nlist = min(nlist, sample.shape[0])
        init = rng.choice(sample.shape[0], size=nlist, replace=False)
        centroids = sample[init].astype(np.float32).copy()
        previous = None
        for _ in range(self.kmeans_iters):
            sims = sample @ centroids.T
            assign = np.argmax(sims, axis=1)
            if previous is not None and np.array_equal(assign, previous):
                break
            previous = assign
            sums = np.zeros_like(centroids)
            np.add.at(sums, assign, sample)
            counts = np.bincount(assign, minlength=nlist)
            empty = counts == 0
            if np.any(empty):
                # Deterministic rescue: seed empty clusters from the
                # worst-served sample points (lowest best similarity).
                worst = np.argsort(np.max(sims, axis=1), kind="stable")
                taken = 0
                for cluster in np.flatnonzero(empty):
                    sums[cluster] = sample[worst[taken]]
                    counts[cluster] = 1
                    taken += 1
            centroids = sums / counts[:, None]
            norms = np.linalg.norm(centroids, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            centroids = (centroids / norms).astype(np.float32)
        return centroids

    # -- Pure-Python build --------------------------------------------------

    def _build_python(self, ids, vectors, dim: int, nlist: int) -> None:
        n = len(ids)
        rng = random.Random(self.seed)
        normalised: list[list[float]] = []
        for vec in vectors:
            if len(vec) != dim:
                raise ValueError("vectors must all have the same dimension")
            row = [float(x) for x in vec]
            norm = math.sqrt(sum(x * x for x in row))
            if norm == 0.0 or not math.isfinite(norm):
                raise ValueError("vectors must be finite and non-zero")
            normalised.append([x / norm for x in row])

        quantized: list[array] = []
        scales: list[float] = []
        for row in normalised:
            scale = max(abs(x) for x in row) / _INT8_MAX
            scales.append(scale)
            quantized.append(array(
                "b", (max(-_INT8_MAX, min(_INT8_MAX, round(x / scale)))
                      for x in row)))

        sample_size = min(self.train_sample, _PY_TRAIN_SAMPLE, n)
        sample = [normalised[i] for i in
                  sorted(rng.sample(range(n), sample_size))]
        centroids = self._train_centroids_python(sample, nlist, rng)
        nlist = len(centroids)
        assign = [max(range(nlist),
                      key=lambda c: _dot(row, centroids[c]))
                  for row in normalised]

        order = self._finish_ordering(ids, assign, nlist)
        self._q = [quantized[i] for i in order]
        self._scales = [scales[i] for i in order]
        self._centroids = centroids

    def _train_centroids_python(self, sample, nlist: int, rng):
        if nlist == 1:
            dim = len(sample[0])
            mean = [sum(row[j] for row in sample) / len(sample)
                    for j in range(dim)]
            return [_normalise(mean) or list(sample[0])]
        nlist = min(nlist, len(sample))
        centroids = [list(sample[i])
                     for i in rng.sample(range(len(sample)), nlist)]
        previous = None
        for _ in range(self.kmeans_iters):
            assign = [max(range(nlist), key=lambda c: _dot(row, centroids[c]))
                      for row in sample]
            if assign == previous:
                break
            previous = assign
            dim = len(sample[0])
            sums = [[0.0] * dim for _ in range(nlist)]
            counts = [0] * nlist
            for row, cluster in zip(sample, assign):
                counts[cluster] += 1
                acc = sums[cluster]
                for j, x in enumerate(row):
                    acc[j] += x
            worst = sorted(
                range(len(sample)),
                key=lambda i: max(_dot(sample[i], c) for c in centroids))
            taken = 0
            for cluster in range(nlist):
                if counts[cluster] == 0:
                    sums[cluster] = list(sample[worst[taken]])
                    counts[cluster] = 1
                    taken += 1
                mean = [x / counts[cluster] for x in sums[cluster]]
                centroids[cluster] = _normalise(mean) or centroids[cluster]
        return centroids

    # -- Scoring ------------------------------------------------------------

    def _nearest_clusters(self, q, probe: int) -> list[int]:
        if np is not None:
            sims = self._centroids @ q
            if probe >= len(sims):
                return list(range(len(sims)))
            top = np.argpartition(-sims, probe - 1)[:probe]
            return [int(c) for c in top]
        ranked = sorted(range(len(self._centroids)),
                        key=lambda c: -_dot(q, self._centroids[c]))
        return ranked[:probe]

    def _score_all(self, q, k: int, allowed_pos) -> SearchResult:
        if np is not None:
            scores = np.einsum("ij,j->i", self._q, q) * self._scales
            positions = np.arange(len(self._ids))
            if allowed_pos is not None:
                mask = np.zeros(len(self._ids), dtype=bool)
                mask[np.asarray(allowed_pos, dtype=np.int64)] = True
                positions = positions[mask]
                scores = scores[mask]
            return self._topk_numpy(positions, scores, k)
        positions = (range(len(self._ids)) if allowed_pos is None
                     else allowed_pos)
        return self._topk_python(q, list(positions), k)

    def _score_clusters(self, q, clusters: list[int], k: int,
                        allowed_pos) -> tuple[SearchResult, int]:
        """Score probed clusters; also return how many candidates scanned."""
        if np is not None:
            mask = None
            if allowed_pos is not None:
                mask = np.zeros(len(self._ids), dtype=bool)
                mask[np.asarray(allowed_pos, dtype=np.int64)] = True
            pos_parts, score_parts = [], []
            for cluster in clusters:
                start, end = self._offsets[cluster], self._offsets[cluster + 1]
                if start == end:
                    continue
                # Contiguous slice view: no copy of the quantized rows.
                scores = np.einsum("ij,j->i", self._q[start:end], q) \
                    * self._scales[start:end]
                positions = np.arange(start, end)
                if mask is not None:
                    keep = mask[start:end]
                    positions, scores = positions[keep], scores[keep]
                pos_parts.append(positions)
                score_parts.append(scores)
            if not pos_parts:
                return [], 0
            positions = np.concatenate(pos_parts)
            return (self._topk_numpy(positions,
                                     np.concatenate(score_parts), k),
                    int(len(positions)))
        allowed_set = None if allowed_pos is None else set(allowed_pos)
        py_positions: list[int] = []
        for cluster in clusters:
            for pos in range(self._offsets[cluster],
                             self._offsets[cluster + 1]):
                if allowed_set is None or pos in allowed_set:
                    py_positions.append(pos)
        return self._topk_python(q, py_positions, k), len(py_positions)

    def _score_positions(self, q, positions: list[int], k: int) -> SearchResult:
        if np is not None:
            pos_arr = np.asarray(positions, dtype=np.int64)
            scores = np.einsum("ij,j->i", self._q[pos_arr], q) \
                * self._scales[pos_arr]
            return self._topk_numpy(pos_arr, scores, k)
        return self._topk_python(q, positions, k)

    def _topk_numpy(self, positions, scores, k: int) -> SearchResult:
        if len(positions) == 0:
            return []
        take = min(k, len(positions))
        if take < len(positions):
            chosen = np.argpartition(-scores, take - 1)[:take]
        else:
            chosen = np.arange(len(positions))
        ranked = sorted((int(positions[i]), float(scores[i])) for i in chosen)
        ranked.sort(key=lambda item: -item[1])
        return [(self._ids[pos], max(-1.0, min(1.0, score)))
                for pos, score in ranked]

    def _topk_python(self, q, positions: list[int], k: int) -> SearchResult:
        scored = []
        for pos in positions:
            row = self._q[pos]
            dot = 0.0
            for a, b in zip(row, q):
                dot += a * b
            scored.append((pos, dot * self._scales[pos]))
        scored.sort(key=lambda item: (-item[1], item[0]))
        return [(self._ids[pos], max(-1.0, min(1.0, score)))
                for pos, score in scored[:k]]


def _dot(a, b) -> float:
    total = 0.0
    for x, y in zip(a, b):
        total += x * y
    return total


def _normalise(row: list[float]) -> list[float] | None:
    norm = math.sqrt(sum(x * x for x in row))
    if norm == 0.0 or not math.isfinite(norm):
        return None
    return [x / norm for x in row]


class HnswlibIndex:
    """Optional HNSW adapter with the same build/search surface.

    ``hnswlib`` is imported lazily in :meth:`build`; when it is not
    installed a ``RuntimeError`` explains the options instead of failing
    with a bare ``ImportError`` at module import time.  Note hnswlib stores
    float32 vectors internally, so this adapter trades the int8 memory
    saving for graph search; ``memory_bytes`` is an estimate.
    """

    def __init__(self, ef_construction: int = 200, m: int = 16,
                 ef_search: int = 64, seed: int = 0) -> None:
        self.ef_construction = ef_construction
        self.m = m
        self.ef_search = ef_search
        self.seed = seed
        self.dim: int | None = None
        self._ids: list[Id] = []
        self._pos: dict = {}
        self._index: Any = None

    def __len__(self) -> int:
        return len(self._ids)

    def build(self, ids: Sequence[Id], vectors) -> HnswlibIndex:
        try:
            import hnswlib  # type: ignore[import-untyped]
        except ImportError as exc:
            raise RuntimeError(
                "hnswlib is not installed, so HnswlibIndex cannot build. "
                "Install it (pip install hnswlib) or use Int8VectorIndex, "
                "which needs no extra dependency."
            ) from exc
        ids = list(ids)
        if not ids:
            raise ValueError("cannot build an index over zero vectors")
        if len(vectors) != len(ids):
            raise ValueError("ids and vectors must have the same length")
        if len(set(ids)) != len(ids):
            raise ValueError("ids must be unique")
        dim = len(vectors[0])
        if np is not None:
            data = np.asarray(vectors, dtype=np.float32)
            if data.ndim != 2 or data.shape[1] != dim:
                raise ValueError("vectors must all have the same dimension")
            norms = np.linalg.norm(data, axis=1)
            if not np.all(np.isfinite(data)) or np.any(norms == 0):
                raise ValueError("vectors must be finite and non-zero")
            data = data / norms[:, None]
        else:  # hnswlib accepts nested lists too
            data = []
            for vec in vectors:
                if len(vec) != dim:
                    raise ValueError("vectors must all have the same dimension")
                row = _normalise([float(x) for x in vec])
                if row is None:
                    raise ValueError("vectors must be finite and non-zero")
                data.append(row)
        index = hnswlib.Index(space="cosine", dim=dim)
        index.init_index(max_elements=len(ids),
                         ef_construction=self.ef_construction, M=self.m,
                         random_seed=self.seed)
        index.add_items(data, list(range(len(ids))))
        index.set_ef(self.ef_search)
        self._index = index
        self._ids = ids
        self._pos = {vec_id: pos for pos, vec_id in enumerate(ids)}
        self.dim = dim
        return self

    def search(self, query, k: int = 10,
               allowed_ids: Iterable[Id] | None = None,
               ef_search: int | None = None) -> SearchResult:
        if self._index is None or self.dim is None:
            raise RuntimeError("index is not built yet; call build() first")
        if k < 1:
            raise ValueError("k must be >= 1")
        if len(query) != self.dim:
            raise ValueError(
                f"query dimension {len(query)} != index dimension {self.dim}")
        q = _normalise([float(x) for x in query])
        if q is None:
            raise ValueError("query must be finite and non-zero")
        if ef_search is not None:
            self._index.set_ef(ef_search)
        allowed = None if allowed_ids is None else set(allowed_ids)
        if allowed is not None and not allowed:
            return []
        # HNSW has no native pre-filter here, so over-fetch and post-filter,
        # doubling until k permitted results are found or the corpus is
        # exhausted.  A very narrow permission set can therefore degrade to
        # a full scan -- one reason the IVF index handles that case exactly.
        fetch = min(len(self._ids), max(k, k * 4))
        while True:
            labels, distances = self._index.knn_query(q, k=fetch)
            results = [(self._ids[int(label)], 1.0 - float(dist))
                       for label, dist in zip(labels[0], distances[0])
                       if int(label) >= 0
                       and (allowed is None
                            or self._ids[int(label)] in allowed)]
            if len(results) >= k or fetch >= len(self._ids):
                return results[:k]
            fetch = min(len(self._ids), fetch * 2)

    def memory_bytes(self) -> int:
        """Estimated bytes: float32 vectors + graph links + ids."""
        if self.dim is None:
            raise RuntimeError("index is not built yet; call build() first")
        n = len(self._ids)
        vectors = n * self.dim * 4
        graph = n * self.m * 2 * 8  # rough per-link overhead estimate
        ids_bytes = sys.getsizeof(self._ids) + sum(
            sys.getsizeof(i) for i in self._ids) + sys.getsizeof(self._pos)
        return vectors + graph + ids_bytes

    def recall_vs_exact(self, queries, ids: Sequence[Id], vectors,
                        k: int = 10,
                        allowed_ids: Iterable[Id] | None = None) -> float:
        allowed = None if allowed_ids is None else list(allowed_ids)
        return _mean_recall(
            lambda q: self.search(q, k=k, allowed_ids=allowed),
            list(queries), ids, vectors, k, allowed_ids=allowed)
