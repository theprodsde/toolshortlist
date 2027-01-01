"""Tests for ann_index.  Run: python3 -m unittest test_ann_index -v

Uses unittest (no pytest dependency).  Fixtures are clustered synthetic
tool embeddings -- tools grouped by topic (github / slack / billing / ...)
with per-tool noise -- because that is the structure IVF pruning relies
on, plus hand-built small cases for permission filtering.
"""

import importlib.util
import math
import random
import unittest

from toolshortlist import ann_index
from toolshortlist.ann_index import HnswlibIndex, Int8VectorIndex, exact_float_search, recall_at_k

TOPICS = ["github", "slack", "billing", "calendar", "storage", "search"]


def clustered_catalog(n_tools=3000, dim=64, seed=7, noise=0.06):
    """Deterministic clustered catalog: returns (ids, vectors, queries).

    Queries are held-out draws around the same topic centres, like a user
    request embedding that was never itself indexed.
    """
    rng = random.Random(seed)
    centres = []
    for _ in TOPICS:
        centre = [rng.gauss(0, 1) for _ in range(dim)]
        norm = math.sqrt(sum(x * x for x in centre))
        centres.append([x / norm for x in centre])

    def draw(topic):
        return [c + rng.gauss(0, noise) for c in centres[topic]]

    ids, vectors = [], []
    for i in range(n_tools):
        topic = i % len(TOPICS)
        ids.append(f"{TOPICS[topic]}.tool_{i}")
        vectors.append(draw(topic))
    queries = [draw(rng.randrange(len(TOPICS))) for _ in range(60)]
    return ids, vectors, queries


class ExactQuantizedSearchTest(unittest.TestCase):
    def setUp(self):
        self.ids = ["github.create_issue", "github.list_prs",
                    "slack.post_message", "billing.create_invoice"]
        self.vectors = [
            [1.0, 0.1, 0.0, 0.0],
            [0.9, 0.2, 0.0, 0.1],
            [0.0, 0.1, 1.0, 0.0],
            [0.0, 0.0, 0.1, 1.0],
        ]
        self.index = Int8VectorIndex().build(self.ids, self.vectors)

    def test_nearest_tool_first_with_cosine_like_score(self):
        results = self.index.search_exact([1.0, 0.0, 0.0, 0.0], k=2)
        self.assertEqual([r[0] for r in results],
                         ["github.create_issue", "github.list_prs"])
        self.assertAlmostEqual(results[0][1], 0.995, delta=0.01)
        self.assertGreater(results[0][1], results[1][1])

    def test_quantized_ranking_matches_exact_float(self):
        ids, vectors, queries = clustered_catalog(n_tools=600)
        index = Int8VectorIndex().build(ids, vectors)
        recall = 0.0
        for query in queries:
            exact = [i for i, _ in exact_float_search(ids, vectors, query, k=10)]
            approx = [i for i, _ in index.search_exact(query, k=10)]
            recall += recall_at_k(approx, exact, k=10)
        # Int8 per-vector quantization should be near-lossless at dim 64.
        self.assertGreaterEqual(recall / len(queries), 0.95)

    def test_k_larger_than_catalog_returns_everything(self):
        results = self.index.search_exact([1.0, 0.0, 0.0, 0.0], k=100)
        self.assertEqual(len(results), len(self.ids))

    def test_build_does_not_mutate_input(self):
        vectors = [list(v) for v in self.vectors]
        snapshot = [list(v) for v in vectors]
        Int8VectorIndex().build(self.ids, vectors)
        self.assertEqual(vectors, snapshot)


class IvfSearchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ids, cls.vectors, cls.queries = clustered_catalog()
        cls.index = Int8VectorIndex(nlist=48, nprobe=6).build(
            cls.ids, cls.vectors)

    def test_ivf_recall_against_exact_float(self):
        recall = self.index.recall_vs_exact(
            self.queries, self.ids, self.vectors, k=10)
        self.assertGreaterEqual(recall, 0.85)

    def test_wider_probe_never_hurts_recall_much(self):
        narrow = self.index.recall_vs_exact(
            self.queries, self.ids, self.vectors, k=10, nprobe=2)
        wide = self.index.recall_vs_exact(
            self.queries, self.ids, self.vectors, k=10, nprobe=24)
        self.assertGreaterEqual(wide, narrow - 0.02)
        self.assertGreaterEqual(wide, 0.95)

    def test_full_probe_equals_exact_quantized(self):
        for query in self.queries[:10]:
            self.assertEqual(
                [i for i, _ in self.index.search(
                    query, k=10, nprobe=self.index.nlist)],
                [i for i, _ in self.index.search_exact(query, k=10)])

    def test_build_is_deterministic_for_a_seed(self):
        again = Int8VectorIndex(nlist=48, nprobe=6).build(
            self.ids, self.vectors)
        for query in self.queries[:10]:
            self.assertEqual(self.index.search(query, k=10),
                             again.search(query, k=10))


class PermissionFilterTest(unittest.TestCase):
    """The wedge case: only permitted tools may ever be returned."""

    @classmethod
    def setUpClass(cls):
        cls.ids, cls.vectors, cls.queries = clustered_catalog()
        cls.index = Int8VectorIndex(nlist=48, nprobe=4).build(
            cls.ids, cls.vectors)

    def test_results_are_subset_of_allowed(self):
        allowed = [i for i in self.ids if i.startswith("billing.")]
        for query in self.queries[:20]:
            results = self.index.search(query, k=10, allowed_ids=allowed)
            self.assertTrue(results)
            self.assertTrue(all(r[0] in set(allowed) for r in results))

    def test_narrow_permission_set_is_exact_within_permissions(self):
        # Three permitted tools, none of them the global nearest neighbour:
        # cluster pruning must not lose them, so this must match the exact
        # float ranking restricted to the permitted set.
        allowed = ["slack.tool_1", "billing.tool_2", "storage.tool_4"]
        query = self.queries[0]
        expected = [i for i, _ in exact_float_search(
            self.ids, self.vectors, query, k=3, allowed_ids=allowed)]
        results = [i for i, _ in self.index.search(
            query, k=3, allowed_ids=allowed)]
        self.assertEqual(results, expected)

    def test_empty_and_unknown_allowed_ids(self):
        query = self.queries[0]
        self.assertEqual(self.index.search(query, allowed_ids=[]), [])
        self.assertEqual(
            self.index.search(query, allowed_ids=["nope.missing"]), [])
        # Unknown ids mixed with real ones are ignored, not an error.
        results = self.index.search(
            query, k=5, allowed_ids=["nope.missing", self.ids[0]])
        self.assertEqual([r[0] for r in results], [self.ids[0]])

    def test_large_allowed_set_still_filtered_under_pruning(self):
        # > small_allowed_threshold, so the IVF+mask path runs.  ids[::2]
        # keeps only github/billing/storage tools, so a slack-flavoured
        # query's nearest clusters contain no permitted tools at all:
        # adaptive probe expansion must still return a full top-10.
        allowed = self.ids[::2]
        index = Int8VectorIndex(
            nlist=48, nprobe=6, small_allowed_threshold=10).build(
                self.ids, self.vectors)
        for query in self.queries[:20]:
            results = index.search(query, k=10, allowed_ids=allowed)
            self.assertTrue(all(r[0] in set(allowed) for r in results))
            self.assertEqual(len(results), 10)


class MemoryTest(unittest.TestCase):
    def test_int8_memory_well_under_float32(self):
        ids, vectors, _ = clustered_catalog(n_tools=2000, dim=384)
        index = Int8VectorIndex().build(ids, vectors)
        breakdown = index.memory_breakdown()
        self.assertEqual(breakdown["quantized_vectors"], 2000 * 384)
        self.assertEqual(breakdown["float32_equivalent"], 2000 * 384 * 4)
        self.assertEqual(index.memory_bytes(), sum(
            v for key, v in breakdown.items()
            if key != "float32_equivalent"))
        # With NumPy arrays, ids/dict overhead included, still at least
        # 2.5x smaller overall. The pure-Python fallback stores rows as
        # array('b') plus Python-object overhead, so it is only required
        # to beat the float32 equivalent, not the 2.5x array bound.
        if ann_index.np is not None:
            self.assertLess(index.memory_bytes(),
                            breakdown["float32_equivalent"] / 2.5)
        else:
            self.assertLess(index.memory_bytes(),
                            breakdown["float32_equivalent"])


class ValidationTest(unittest.TestCase):
    def test_rejects_bad_builds(self):
        with self.assertRaises(ValueError):
            Int8VectorIndex().build([], [])
        with self.assertRaises(ValueError):
            Int8VectorIndex().build(["a", "a"], [[1.0, 0.0], [0.0, 1.0]])
        with self.assertRaises(ValueError):
            Int8VectorIndex().build(["a"], [[0.0, 0.0]])
        with self.assertRaises(ValueError):
            Int8VectorIndex().build(["a", "b"], [[1.0, 0.0], [1.0]])
        with self.assertRaises(ValueError):
            Int8VectorIndex().build(["a"], [[float("nan"), 1.0]])
        with self.assertRaises(ValueError):
            Int8VectorIndex().build(["a"], [[1.0, 0.0], [0.0, 1.0]])

    def test_rejects_bad_searches(self):
        index = Int8VectorIndex().build(["a", "b"], [[1.0, 0.0], [0.0, 1.0]])
        with self.assertRaises(ValueError):
            index.search([1.0, 0.0], k=0)
        with self.assertRaises(ValueError):
            index.search([1.0, 0.0, 0.0])
        with self.assertRaises(ValueError):
            index.search([0.0, 0.0])
        with self.assertRaises(RuntimeError):
            Int8VectorIndex().search([1.0, 0.0])


class RecallHelperTest(unittest.TestCase):
    def test_recall_at_k(self):
        self.assertEqual(recall_at_k(["a", "b"], ["a", "b"]), 1.0)
        self.assertEqual(recall_at_k(["a", "x"], ["a", "b"]), 0.5)
        self.assertEqual(recall_at_k(["x", "a"], ["a", "b"], k=1), 0.0)
        self.assertEqual(recall_at_k([], []), 1.0)
        with self.assertRaises(ValueError):
            recall_at_k(["a"], ["a"], k=0)


class PurePythonFallbackTest(unittest.TestCase):
    """The no-NumPy path must stay correct (small catalogs only)."""

    def test_search_and_ivf_without_numpy(self):
        ids, vectors, queries = clustered_catalog(n_tools=900)
        original = ann_index.np
        ann_index.np = None
        try:
            index = Int8VectorIndex(nlist=24, nprobe=6).build(ids, vectors)
            self.assertGreater(index.memory_bytes(), 0)
            recall = index.recall_vs_exact(queries, ids, vectors, k=10)
            allowed = [i for i in ids if i.startswith("github.")]
            results = index.search(queries[0], k=5, allowed_ids=allowed)
        finally:
            ann_index.np = original
        self.assertGreaterEqual(recall, 0.8)
        self.assertTrue(all(r[0].startswith("github.") for r in results))


class HnswlibAdapterTest(unittest.TestCase):
    def test_adapter_behaviour_depends_on_installation(self):
        ids, vectors, queries = clustered_catalog(n_tools=600)
        if importlib.util.find_spec("hnswlib") is None:
            with self.assertRaises(RuntimeError) as ctx:
                HnswlibIndex().build(ids, vectors)
            self.assertIn("hnswlib is not installed", str(ctx.exception))
            self.assertIn("Int8VectorIndex", str(ctx.exception))
        else:
            index = HnswlibIndex().build(ids, vectors)
            recall = index.recall_vs_exact(queries, ids, vectors, k=10)
            self.assertGreaterEqual(recall, 0.9)
            allowed = [i for i in ids if i.startswith("search.")]
            results = index.search(queries[0], k=5, allowed_ids=allowed)
            self.assertTrue(all(r[0].startswith("search.") for r in results))
            self.assertGreater(index.memory_bytes(), 0)


if __name__ == "__main__":
    unittest.main()
