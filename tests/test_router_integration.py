# Copyright 2026 Karan Gehlod / TheProdSDE
# SPDX-License-Identifier: Apache-2.0
"""Router integration: policy pre-filter + ANN backend + gateway.

The security property under test is zero leak: a forbidden tool
must not appear in the shortlist, the trace (ids or counts), or
influence permitted scores (BM25 IDF, namespace boost, prior
normalisation, discovery injection). The strongest form is the
permitted-only oracle: routing with a policy must equal routing a
catalogue that only ever contained the permitted tools.
"""
import pathlib
import re
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]
                       / "src"))
from toolshortlist import (  # noqa: E402
    Catalogue,
    ColdConfig,
    Effect,
    PolicyEngine,
    PolicyRule,
    Principal,
    PriorConfig,
    Router,
    Tool,
    UsageHistory,
)
from toolshortlist.ann_index import Int8VectorIndex  # noqa: E402
from toolshortlist.gateway import (  # noqa: E402
    Gateway,
    ToolUnavailableError,
)
from toolshortlist.policy import InMemoryAuditSink  # noqa: E402

PRINCIPAL = Principal("user-1", "tenant-1", frozenset({"readers"}))
OTHER = Principal("user-2", "tenant-2", frozenset({"readers"}))

TOOLS = [
    Tool(id="fs/list", name="list_directory", namespace="filesystem",
         description="List contents of a directory on disk",
         tags=("read",)),
    Tool(id="fs/read", name="read_file", namespace="filesystem",
         description="Read a text file from disk", tags=("read",)),
    Tool(id="gh/issue", name="create_issue", namespace="github",
         description="Create a new issue in a repository",
         tags=("write",)),
    Tool(id="gh/prs", name="list_pull_requests", namespace="github",
         description="List open pull requests in a repository",
         tags=("read",), entrypoint_kind="discovery"),
    Tool(id="slack/send", name="send_message", namespace="slack",
         description="Send a message to a channel", tags=("write",)),
    Tool(id="calc/eval", name="calculate", namespace="calculator",
         description="Evaluate an arithmetic expression",
         tags=("compute",)),
    # Forbidden for PRINCIPAL below; deliberately the best lexical
    # match for several queries so a post-filter would leak/starve.
    Tool(id="vault/read_secret", name="read_secret", namespace="vault",
         description="Read a secret file directory repository "
                     "message arithmetic credential",
         tags=("secret",), entrypoint_kind="discovery"),
    Tool(id="vault/rotate", name="rotate_secret", namespace="vault",
         description="Rotate a secret credential file",
         tags=("secret",)),
]
CATALOGUE = Catalogue.from_tools(TOOLS)
PERMITTED = TOOLS[:6]
FORBIDDEN_IDS = {"vault/read_secret", "vault/rotate"}

VOCAB = ["directory", "file", "issue", "message", "arithmetic",
         "repository", "channel", "disk"]


def embed(texts):
    return [[float(t.lower().count(w)) + 0.01 for w in VOCAB]
            for t in texts]


def allow_permitted_policy():
    return PolicyEngine([
        PolicyRule("allow-readers", Effect.ALLOW,
                   tenant_ids=frozenset({"tenant-1"}),
                   groups=frozenset({"readers"}),
                   namespaces=frozenset(
                       {"filesystem", "github", "slack",
                        "calculator"})),
    ])


def assert_no_leak(test, result):
    test.assertTrue(FORBIDDEN_IDS.isdisjoint(result.ids))
    trace_text = repr(result.trace)
    for forbidden in FORBIDDEN_IDS:
        test.assertNotIn(forbidden, trace_text)
    test.assertNotIn("vault", trace_text)
    test.assertTrue(FORBIDDEN_IDS.isdisjoint(
        result.trace.excluded_ids))
    test.assertTrue(FORBIDDEN_IDS.isdisjoint(
        result.trace.skipped_over_budget))
    test.assertTrue(FORBIDDEN_IDS.isdisjoint(
        result.trace.injected_ids))


class TestPolicyPreFilter(unittest.TestCase):
    def test_zero_leak_shortlist_and_trace_counts(self):
        router = Router(CATALOGUE, policy=allow_permitted_policy())
        result = router.route(
            "read secret file directory repository",
            top_k=6, principal=PRINCIPAL,
            exclude=("vault/read_secret", "fs/list"),
            context_ids=("vault/rotate",))
        assert_no_leak(self, result)
        self.assertTrue(result.ids)
        self.assertEqual(result.trace.allowed_count, 6)
        self.assertEqual(result.trace.catalogue_size, 6)
        self.assertEqual(
            result.trace.flat_tokens,
            sum(t.schema_tokens for t in PERMITTED))
        self.assertEqual(result.trace.policy_version, 1)
        # Forbidden excluded id dropped, permitted one recorded.
        self.assertEqual(result.trace.excluded_ids, ("fs/list",))

    def test_empty_permission_abstains_like_no_match(self):
        router = Router(CATALOGUE, policy=allow_permitted_policy())
        denied = router.route("read file directory", top_k=5,
                              principal=OTHER)
        no_match = router.route("quantum chromodynamics lattice",
                                top_k=5, principal=PRINCIPAL)
        self.assertTrue(denied.abstained)
        self.assertEqual(denied.ids, ())
        self.assertEqual(denied.trace.abstain_reason,
                         no_match.trace.abstain_reason)
        self.assertEqual(denied.trace.allowed_count, 0)
        self.assertEqual(denied.trace.catalogue_size, 0)
        self.assertEqual(denied.trace.flat_tokens, 0)
        assert_no_leak(self, denied)

    def test_fail_closed_principal_contract(self):
        with_policy = Router(CATALOGUE,
                             policy=allow_permitted_policy())
        with self.assertRaises(ValueError):
            with_policy.route("read file")
        with self.assertRaises(ValueError):
            with_policy.expand("read file", loaded=())
        with self.assertRaises(TypeError):
            with_policy.route("read file", principal="user-1")
        without = Router(CATALOGUE)
        with self.assertRaises(ValueError):
            without.route("read file", principal=PRINCIPAL)

    def test_filter_before_scoring_topk_completeness(self):
        # Forbidden vault tools are the strongest matches; a
        # post-filter over an unrestricted top-2 would return
        # fewer than 2 permitted tools. Pre-filtering ranks
        # within the permitted set, so top_k is honoured.
        router = Router(CATALOGUE, policy=allow_permitted_policy())
        result = router.route("read secret file", top_k=2,
                              principal=PRINCIPAL)
        self.assertEqual(len(result.ids), 2)
        assert_no_leak(self, result)

    def test_filter_before_scoring_bm25_idf_rank_flip(self):
        # Many forbidden docs contain "alpha", so globally alpha
        # is common (low IDF) and beta_tool wins. Within the
        # permitted set alpha/beta are equally rare and the
        # higher-tf alpha_tool wins. A post-filter would keep the
        # global order; pre-filter scoring flips it.
        tools = [
            Tool(id="a/alpha", name="alpha_tool", namespace="keep",
                 description="alpha alpha alpha"),
            Tool(id="b/beta", name="beta_tool", namespace="keep",
                 description="beta"),
        ] + [Tool(id=f"f/{i}", name=f"filler{i}",
                  namespace="secret", description="alpha alpha")
             for i in range(20)]
        catalogue = Catalogue.from_tools(tools)
        unrestricted = Router(catalogue).route("alpha beta", top_k=2)
        self.assertEqual(unrestricted.ids[0], "b/beta")
        policy = PolicyEngine([PolicyRule(
            "allow-keep", Effect.ALLOW,
            namespaces=frozenset({"keep"}))])
        result = Router(catalogue, policy=policy).route(
            "alpha beta", top_k=2, principal=PRINCIPAL)
        self.assertEqual(result.ids, ("a/alpha", "b/beta"))
        oracle = Router(Catalogue.from_tools(tools[:2])).route(
            "alpha beta", top_k=2)
        self.assertEqual([s.score for s in result.tools],
                         [s.score for s in oracle.tools])

    def test_permitted_only_oracle_across_strategies(self):
        policy = allow_permitted_policy()
        oracle_cat = Catalogue.from_tools(PERMITTED)
        cases = [
            (dict(), "list directory file repository"),
            (dict(embedder=embed, strategy="embedding"),
             "arithmetic message repository"),
            (dict(embedder=embed, strategy="hybrid"),
             "send message channel file"),
            (dict(namespace_alpha=0.3), "github issue repository"),
            (dict(embedder=embed,
                  cold_config=ColdConfig.recommended()),
             "create issue repository and send message"),
            (dict(embedder=embed,
                  cold_config=ColdConfig.candidate_v2()),
             "list directory file disk repository"),
        ]
        for kwargs, query in cases:
            with self.subTest(kwargs=sorted(kwargs), query=query):
                got = Router(CATALOGUE, policy=policy,
                             **kwargs).route(
                                 query, top_k=4,
                                 principal=PRINCIPAL)
                want = Router(oracle_cat, **kwargs).route(
                    query, top_k=4)
                self.assertEqual(got.ids, want.ids)
                self.assertEqual([s.score for s in got.tools],
                                 [s.score for s in want.tools])
                assert_no_leak(self, got)

    def test_prior_and_discovery_cannot_use_forbidden(self):
        history = UsageHistory.from_episodes(
            [["vault/read_secret"]] * 50
            + [["gh/issue", "gh/prs"], ["gh/issue"]])
        router = Router(
            CATALOGUE, policy=allow_permitted_policy(),
            history=history,
            prior_config=PriorConfig(prior_weight=0.5,
                                     cooccurrence_weight=0.5,
                                     discovery_weight=0.3))
        result = router.route("repository issue", top_k=4,
                              principal=PRINCIPAL,
                              context_ids=("vault/read_secret",))
        assert_no_leak(self, result)
        # History count and prior normalisation are permitted-only:
        # gh/issue is the most-used permitted tool, so its prior
        # is 1.0 despite 50 forbidden uses.
        self.assertEqual(result.trace.history_uses, 3)
        issue = next(s for s in result.tools
                     if s.tool.id == "gh/issue")
        self.assertEqual(issue.signals["usage_prior"], 1.0)
        self.assertEqual(issue.signals["cooccurrence"], 0.0)

    def test_budget_abstain_reason_uses_permitted_smallest(self):
        router = Router(CATALOGUE, policy=allow_permitted_policy())
        result = router.route("read file directory", top_k=5,
                              token_budget=1, principal=PRINCIPAL)
        self.assertTrue(result.abstained)
        smallest = min(t.schema_tokens for t in PERMITTED
                       if t.id in result.trace.skipped_over_budget)
        self.assertIn(str(smallest), result.trace.abstain_reason)
        assert_no_leak(self, result)

    def test_revocation_between_route_and_expand(self):
        policy = allow_permitted_policy()
        router = Router(CATALOGUE, policy=policy)
        first = router.route("list directory file", top_k=2,
                             principal=PRINCIPAL)
        self.assertIn("fs/list", first.ids)
        version = policy.add_rule(PolicyRule(
            "revoke-list", Effect.DENY,
            tool_ids=frozenset({"fs/list"})))
        second = router.route("list directory file", top_k=2,
                              principal=PRINCIPAL)
        self.assertNotIn("fs/list", second.ids)
        self.assertEqual(second.trace.policy_version, version)
        self.assertEqual(second.trace.allowed_count, 5)
        # Loaded ids from before revocation are dropped silently.
        more = router.expand("list directory file", loaded=first,
                             top_k=3, principal=PRINCIPAL)
        self.assertNotIn("fs/list", more.ids)
        self.assertNotIn("fs/list", more.trace.excluded_ids)

    def test_policy_mutation_mid_partition_retries(self):
        class MutatingPolicy(PolicyEngine):
            def __init__(self, rules):
                super().__init__(rules)
                self.mutated = False

            def decide(self, principal, tool):
                decision = super().decide(principal, tool)
                if not self.mutated:
                    self.mutated = True
                    self.add_rule(PolicyRule(
                        "revoke-list", Effect.DENY,
                        tool_ids=frozenset({"fs/list"})))
                return decision

        policy = MutatingPolicy(allow_permitted_policy().rules)
        result = Router(CATALOGUE, policy=policy).route(
            "list directory file", top_k=3, principal=PRINCIPAL)
        # The mixed-version first pass is discarded; the retry
        # runs entirely under the new policy version.
        self.assertNotIn("fs/list", result.ids)
        self.assertEqual(result.trace.policy_version, policy.version)


class TestDefaultIdentity(unittest.TestCase):
    """No policy / no ANN: identical ids and trace values to the
    pre-integration router, scores to 1e-12 (golden fixture
    captured from main before this change; latency excluded).
    One BM25 score differs by 1 ulp from some pre-change runs:
    term summation order was hash-seed dependent and is now
    sorted, so the value below is the deterministic one. Scores
    are not asserted bit-exact because float sum() changed in
    Python 3.12 (Neumaier compensated summation, gh-100425):
    on 3.10/3.11 the embedding/cold scores below differ by
    1 ulp, which is summation noise, not a behaviour change."""

    GOLDEN = [
        (dict(), "list contents of a directory", dict(top_k=3),
         ("fs/list", "gh/prs"),
         (8.404523691660314, 1.6868233004882807)),
        (dict(embedder=embed, strategy="embedding"),
         "arithmetic expression", dict(top_k=3),
         ("calc/eval",), (0.9999151448014612,)),
        (dict(embedder=embed, strategy="hybrid"),
         "send message channel", dict(top_k=3),
         ("slack/send",), (0.03278688524590164,)),
        (dict(embedder=embed, cold_config=ColdConfig.recommended()),
         "create issue in repository and send message",
         dict(top_k=4),
         ("gh/issue", "gh/prs", "slack/send", "calc/eval"),
         (0.8061295888474687, 0.6931604392854931,
          0.541044135263746, 0.01444483409620532)),
        (dict(namespace_alpha=0.3), "github issue repository",
         dict(top_k=3), ("gh/issue", "gh/prs"),
         (6.567929040630553, 2.9886086011224062)),
    ]

    def test_golden_default_behaviour(self):
        catalogue = Catalogue.from_tools(PERMITTED)
        for kwargs, query, route_kwargs, ids, scores in self.GOLDEN:
            with self.subTest(query=query):
                result = Router(catalogue, **kwargs).route(
                    query, **route_kwargs)
                self.assertEqual(result.ids, ids)
                self.assertEqual(len(result.tools), len(scores))
                for scored, want in zip(result.tools, scores):
                    self.assertAlmostEqual(scored.score, want,
                                           delta=1e-12)
                self.assertEqual(result.trace.catalogue_size, 6)
                self.assertEqual(result.trace.flat_tokens, 147)
                self.assertEqual(result.trace.policy_version, 0)
                self.assertIsNone(result.trace.allowed_count)
                self.assertFalse(result.trace.ann_used)
                self.assertFalse(result.trace.ann_fallback)


# -- ANN fixtures -----------------------------------------------------

def clustered_catalogue(n_clusters=12, per=100):
    return Catalogue.from_tools([
        Tool(id=f"c{ci}/item{j}", name=f"item{j}",
             namespace=f"ns{ci % 3}",
             description=f"cluster{ci} topic{ci} item{j}",
             tags=("even" if j % 2 == 0 else "odd",))
        for ci in range(n_clusters) for j in range(per)])


def _noise(seed, count, sigma=0.05):
    """Deterministic pseudo-normal noise, identical on every
    Python version and platform.

    random.gauss is not used: the random module only guarantees
    random() reproducibility across versions, so a fixture built
    on gauss could silently change shape on an upgrade. This is
    a splitmix64 integer PRNG (pure integer arithmetic) feeding
    an Irwin-Hall sum of three uniforms, scaled to standard
    deviation sigma and bounded at +/-3 sigma.
    """
    mask = (1 << 64) - 1
    state = seed & mask
    out = []
    for _ in range(count):
        total = 0.0
        for _ in range(3):
            state = (state + 0x9E3779B97F4A7C15) & mask
            z = state
            z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
            z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
            z ^= z >> 31
            total += (z >> 11) / float(1 << 53)
        # Sum of 3 uniforms has sd 0.5; rescale to sigma.
        out.append((total - 1.5) * 2.0 * sigma)
    return out


def clustered_embed(texts):
    out = []
    for text in texts:
        match = re.search(r"cluster(\d+)", text)
        ci = int(match.group(1)) if match else 0
        match = re.search(r"item(\d+)", text)
        item = int(match.group(1)) if match else -1
        vector = [0.0] * 16
        vector[ci] = 1.0
        if item >= 0:
            noise = _noise(ci * 10000 + item, len(vector))
            vector = [x + n for x, n in zip(vector, noise)]
        out.append(vector)
    return out


def ann_factory():
    return Int8VectorIndex(nlist=24, nprobe=4, seed=7)


class SpyBackend:
    """Delegates to Int8VectorIndex, recording search masks."""

    def __init__(self):
        self.inner = ann_factory()
        self.searches = []

    def build(self, ids, vectors):
        return self.inner.build(ids, vectors)

    def search(self, query, k=10, allowed_ids=None):
        self.searches.append((k, None if allowed_ids is None
                              else set(allowed_ids)))
        return self.inner.search(query, k=k,
                                 allowed_ids=allowed_ids)


class ExplodingSearchBackend(SpyBackend):
    def search(self, query, k=10, allowed_ids=None):
        raise RuntimeError("index corrupted")


class ExplodingBuildBackend:
    def build(self, ids, vectors):
        raise RuntimeError("hnswlib is not installed")

    def search(self, query, k=10, allowed_ids=None):
        raise AssertionError("search must not be called")


class ForgedBackend:
    """Returns forbidden/unknown ids plus one real candidate."""

    def build(self, ids, vectors):
        self.ids = list(ids)
        return self

    def search(self, query, k=10, allowed_ids=None):
        return [("vault/read_secret", 9.9), ("nope/unknown", 9.8),
                (self.ids[0], 0.5)]


class TestAnnIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalogue = clustered_catalogue()
        cls.exact = Router(cls.catalogue, embedder=clustered_embed,
                           strategy="embedding", decompose=False)

    def make_ann(self, **kwargs):
        kwargs.setdefault("ann_index_factory", ann_factory)
        kwargs.setdefault("ann_candidate_k", 40)
        return Router(self.catalogue, embedder=clustered_embed,
                      strategy="embedding", decompose=False, **kwargs)

    def test_ann_recall_vs_exact_and_exact_rescoring(self):
        exact = self.exact.route("cluster3 topic3", top_k=10)
        got = self.make_ann().route("cluster3 topic3", top_k=10)
        self.assertTrue(got.trace.ann_used)
        self.assertFalse(got.trace.ann_fallback)
        recall = len(set(got.ids) & set(exact.ids)) / 10
        self.assertGreaterEqual(recall, 0.9)
        # Scores are exact float cosines, not quantized ANN scores:
        # every returned score equals the exact router's score.
        exact_scores = {s.tool.id: s.score
                        for s in self.exact.route(
                            "cluster3 topic3", top_k=100).tools}
        for scored in got.tools:
            self.assertEqual(scored.score,
                             exact_scores[scored.tool.id])

    def test_ann_allowed_ids_masking_composes_with_policy(self):
        policy = PolicyEngine([PolicyRule(
            "allow-even", Effect.ALLOW,
            tags=frozenset({"even"}))])
        spies = []

        def factory():
            spy = SpyBackend()
            spies.append(spy)
            return spy

        router = Router(self.catalogue, embedder=clustered_embed,
                        strategy="embedding", decompose=False,
                        policy=policy, ann_index_factory=factory,
                        ann_candidate_k=40)
        got = router.route("cluster3 topic3", top_k=10,
                           principal=PRINCIPAL)
        self.assertTrue(got.trace.ann_used)
        self.assertEqual(got.trace.allowed_count, 600)
        self.assertTrue(all(int(i.split("item")[1]) % 2 == 0
                            for i in got.ids))
        # The backend was masked to exactly the permitted set.
        self.assertTrue(spies[0].searches)
        for _k, allowed in spies[0].searches:
            self.assertEqual(len(allowed), 600)
            self.assertTrue(all(
                int(i.split("item")[1]) % 2 == 0 for i in allowed))
        exact = Router(self.catalogue, embedder=clustered_embed,
                       strategy="embedding", decompose=False,
                       policy=policy).route(
                           "cluster3 topic3", top_k=10,
                           principal=PRINCIPAL)
        recall = len(set(got.ids) & set(exact.ids)) / 10
        self.assertGreaterEqual(recall, 0.9)

    def test_ann_search_failure_falls_back_to_exact(self):
        router = self.make_ann(
            ann_index_factory=ExplodingSearchBackend)
        got = router.route("cluster3 topic3", top_k=10)
        exact = self.exact.route("cluster3 topic3", top_k=10)
        self.assertEqual(got.ids, exact.ids)
        self.assertEqual([s.score for s in got.tools],
                         [s.score for s in exact.tools])
        self.assertFalse(got.trace.ann_used)
        self.assertTrue(got.trace.ann_fallback)
        self.assertEqual(got.trace.ann_fallback_reason,
                         "RuntimeError")

    def test_ann_build_failure_falls_back_to_exact(self):
        router = self.make_ann(
            ann_index_factory=ExplodingBuildBackend)
        got = router.route("cluster3 topic3", top_k=10)
        exact = self.exact.route("cluster3 topic3", top_k=10)
        self.assertEqual(got.ids, exact.ids)
        self.assertTrue(got.trace.ann_fallback)
        self.assertEqual(got.trace.ann_fallback_reason,
                         "RuntimeError")

    def test_forged_backend_cannot_leak_forbidden(self):
        policy = PolicyEngine([PolicyRule(
            "allow-even", Effect.ALLOW,
            tags=frozenset({"even"}))])
        router = Router(self.catalogue, embedder=clustered_embed,
                        strategy="embedding", decompose=False,
                        policy=policy,
                        ann_index_factory=ForgedBackend,
                        ann_candidate_k=40)
        got = router.route("cluster3 topic3", top_k=10,
                           principal=PRINCIPAL)
        self.assertNotIn("vault/read_secret", got.ids)
        self.assertNotIn("vault", repr(got.trace))

    def test_small_pool_uses_exact_scan_not_ann(self):
        router = Router(Catalogue.from_tools(PERMITTED),
                        embedder=embed, strategy="embedding",
                        ann_index_factory=ann_factory)
        got = router.route("arithmetic expression", top_k=3)
        self.assertEqual(got.ids[0], "calc/eval")
        self.assertFalse(got.trace.ann_used)
        self.assertFalse(got.trace.ann_fallback)

    def test_multi_field_ann_builds_one_index_per_field(self):
        built = []

        def factory():
            spy = SpyBackend()
            built.append(spy)
            return spy

        router = Router(self.catalogue, embedder=clustered_embed,
                        strategy="embedding", decompose=False,
                        embedding_fields=("name", "description"),
                        ann_index_factory=factory,
                        ann_candidate_k=40)
        self.assertEqual(len(built), 2)
        got = router.route("cluster3 topic3", top_k=5)
        self.assertTrue(got.trace.ann_used)
        self.assertTrue(got.ids)

    def test_zero_embedding_build_falls_back_not_crashes(self):
        # Int8VectorIndex rejects zero vectors; a catalogue whose
        # embedder returns zeros routed fine before ANN existed,
        # so opting into ANN must degrade to exact scan (which
        # abstains on zero cosines), not break construction.
        router = Router(self.catalogue,
                        embedder=lambda texts: [[0.0] * 4
                                                for _ in texts],
                        strategy="embedding", decompose=False,
                        ann_index_factory=ann_factory,
                        ann_candidate_k=40)
        got = router.route("cluster3 topic3", top_k=10)
        self.assertTrue(got.abstained)
        self.assertTrue(got.trace.ann_fallback)

    def test_with_history_preserves_policy_and_ann(self):
        policy = PolicyEngine([PolicyRule(
            "allow-even", Effect.ALLOW,
            tags=frozenset({"even"}))])
        router = self.make_ann(policy=policy)
        clone = router.with_history(
            UsageHistory.from_episodes([["c3/item2"]]),
            PriorConfig(prior_weight=0.2))
        got = clone.route("cluster3 topic3", top_k=5,
                          principal=PRINCIPAL)
        self.assertTrue(got.trace.ann_used)
        self.assertEqual(got.trace.allowed_count, 600)
        with self.assertRaises(ValueError):
            clone.route("cluster3 topic3", top_k=5)

    def test_ann_config_validation(self):
        with self.assertRaises(ValueError):  # cold + ANN
            Router(CATALOGUE, embedder=embed,
                   cold_config=ColdConfig.recommended(),
                   ann_index_factory=ann_factory)
        with self.assertRaises(ValueError):  # no embedder
            Router(CATALOGUE, ann_index_factory=ann_factory)
        with self.assertRaises(ValueError):  # bm25 never calls it
            Router(CATALOGUE, embedder=embed, strategy="bm25",
                   ann_index_factory=ann_factory)
        with self.assertRaises(ValueError):  # candidate_k alone
            Router(CATALOGUE, embedder=embed, ann_candidate_k=10)
        with self.assertRaises(ValueError):
            Router(CATALOGUE, embedder=embed,
                   ann_index_factory=ann_factory, ann_candidate_k=0)
        shared = SpyBackend()
        with self.assertRaises(ValueError):  # reused index object
            Router(self.catalogue, embedder=clustered_embed,
                   embedding_fields=("name", "description"),
                   ann_index_factory=lambda: shared)
        with self.assertRaises(TypeError):  # no build/search
            Router(CATALOGUE, embedder=embed,
                   ann_index_factory=lambda: object())


class TestGatewayRouter(unittest.TestCase):
    def make_gateway(self, **overrides):
        policy = overrides.pop("policy", allow_permitted_policy())
        router = overrides.pop(
            "router", Router(CATALOGUE, policy=policy))
        sink = InMemoryAuditSink()
        gateway = Gateway(
            tools=CATALOGUE.tools, policy=policy,
            executor=lambda tool_id, args, principal: {"ok": tool_id},
            router=router, audit_sink=sink, **overrides)
        return gateway, policy, sink

    def test_find_tool_uses_router_and_policy(self):
        gateway, _policy, sink = self.make_gateway()
        result = gateway.find_tool(
            PRINCIPAL, "read secret file directory", top_k=3)
        ids = [t.id for t in result.tools]
        self.assertTrue(ids)
        self.assertTrue(FORBIDDEN_IDS.isdisjoint(ids))
        self.assertNotIn("vault", repr(result.to_dict()))
        record = sink.records[-1]
        self.assertEqual(record.permitted_count, 6)
        self.assertEqual(record.returned_tool_ids, tuple(ids))
        # Denied ids exist only in the operator audit record.
        self.assertEqual(set(record.denied_tool_ids), FORBIDDEN_IDS)

    def test_find_tool_token_budget_and_revocation(self):
        gateway, policy, _sink = self.make_gateway()
        result = gateway.find_tool(PRINCIPAL, "list directory file",
                                   top_k=5, token_budget=30)
        self.assertLessEqual(
            sum(t.schema_tokens for t in result.tools), 30)
        first = gateway.find_tool(PRINCIPAL, "list directory",
                                  top_k=1)
        tool_id = first.tools[0].id
        policy.add_rule(PolicyRule(
            "revoke", Effect.DENY, tool_ids=frozenset({tool_id})))
        with self.assertRaises(ToolUnavailableError):
            gateway.call_tool(PRINCIPAL, tool_id, {})
        after = gateway.find_tool(PRINCIPAL, "list directory",
                                  top_k=5)
        self.assertNotIn(tool_id, [t.id for t in after.tools])

    def test_gateway_router_contract_errors(self):
        policy = allow_permitted_policy()
        with self.assertRaises(ValueError):  # policy-free router
            Gateway(tools=CATALOGUE.tools, policy=policy,
                    executor=lambda *a: None,
                    router=Router(CATALOGUE))
        with self.assertRaises(ValueError):  # ranker + router
            Gateway(tools=CATALOGUE.tools, policy=policy,
                    executor=lambda *a: None,
                    ranker=lambda q, tools, k: tools[:k],
                    router=Router(CATALOGUE, policy=policy))
        # Divergent policy instance: fail loud at find_tool.
        gateway, _p, _s = self.make_gateway(
            router=Router(CATALOGUE,
                          policy=allow_permitted_policy()))
        with self.assertRaises(ValueError):
            gateway.find_tool(PRINCIPAL, "read file")
        # Stale router catalogue: fail loud at find_tool.
        gateway, _p, _s = self.make_gateway(
            router=Router(Catalogue.from_tools(PERMITTED),
                          policy=_p))
        with self.assertRaises(ValueError):
            gateway.find_tool(PRINCIPAL, "read file")


if __name__ == "__main__":
    unittest.main()
