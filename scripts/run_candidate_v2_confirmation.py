# Copyright 2026 Karan Gehlod / TheProdSDE
# SPDX-License-Identifier: Apache-2.0
"""One pre-registered frozen-test confirmation of candidate_v2.

Registered 2027-01-01 against main 8817221 (PR #27 router
integration merged after the local draft; policy/ANN opt-in
default off, only default-path change is BM25 sorted term
summation, ~1 ulp). DO NOT RUN until
docs/benchmarks/candidate-v2-preregistration.md is committed
and mirrored on issue #19. Protocol (registered):
hash-guard every asset, refuse if results exist, score the
recommended() control arm and assert it reproduces the published
headline, then score candidate_v2 exactly once. Decision rule:
pass iff C@20 >= 53/350 and R@10 >= 0.3646 and R@20 >= 0.50.

Usage:
  python3 scripts/run_candidate_v2_confirmation.py --preflight
      Hashes + cache shapes + results-absent check only.
      Reads no test prompts, labels, or clause texts.
  python3 scripts/run_candidate_v2_confirmation.py
      The one registered run. Writes
      data/mcpatlas_candidate_v2_confirmation.json unedited.
"""
import hashlib
import json
import pathlib
import statistics
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
CACHE = pathlib.Path.home() / "workspace" / ".toolshortlist-phase-d-cache"
OUT = ROOT / "data" / "mcpatlas_candidate_v2_confirmation.json"
PREFIX = ("Instruct: Given a task description, retrieve "
          "the tools needed to complete it\nQuery: ")
PUBLISHED = {"recall@10": 0.3746, "recall@20": 0.5116,
             "completeness@20": 0.1057}

# sha256 frozen in the pre-registration (2027-01-01; models/
# router/bm25 are the post-merge main 8817221 values).
HASHES = {
    "data/mcpatlas_split.json":
        "e9b8c1f1a987d2440ae551348f872afc7892638e6cd87f84b8ff12811290d54c",
    "data/mcpatlas_tasks.json":
        "6d9ae79629c36b0ab799bbde130781a9e90f3f59f4cdf71a11a0deb2ef36a7e5",
    "data/mcpatlas/schemas.json":
        "bba2a4f761a45cde70503b1db30e1471bc741b48fdfd16b957a55766ac14ed1c",
    "data/mcpatlas_cold_candidate.json":
        "9aadcce710af81edc894bfcd2d7e9172321cf2bf5e950fc957fab1b73d9ae168",
    "src/toolshortlist/models.py":
        "35a1db68029f75acd69bb5681d898a1d94ef73dba29394113a1c5f8a6a99ac29",
    "src/toolshortlist/router.py":
        "9681e58371f0718d04a7b561d3aae7f8e0bcf5844399a3908018670b485dacf3",
    "src/toolshortlist/text.py":
        "d48f6c1cb6b4c5cbaabb65de26a2ccc0fe8c8580c50470cf9cbe6a65c0500837",
    "src/toolshortlist/bm25.py":
        "cd9dba1affe0b6771fad0ebbd3218b91b696bfa6b1e5dc4541ff5a09345f327c",
    "scripts/phasec.py":
        "a2a18720a710176000acc7f2e911ad995b5af545a304a32cd7fada4be41de862",
    "scripts/run_mcpatlas_baselines.py":
        "3802c1925d6e498d507eff65c9b60ad1f5b2157a1b730382d2a88a77566c278c",
}
CACHE_HASHES = {
    "qwen3-0.6b-q-tools-95b97c78d3df4336.npy":
        "c39ab238048ceb9c74c522eb9f87b35c622ecb7bade3cb4c58e66e0a7c7068ee",
    "qwen3-0.6b-q-clauses-241faeb1e6744212.npy":
        "bf231e7a2b0a7af32042af8884d6305c7f5b5e36bf29914faaece6926139534d",
    "cold-clause-variants.npz":
        "00f2921301d5f1a1785ebc30974fbc85128506fbb78e480898b43585a7d1dfdb",
    "cold-test-clauses.npz":
        "98efb5ffef40aed33418f90e345aaecffe93804a6f66da6fa70c41965dde357e",
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def preflight():
    """Metric-independent integrity checks. No test data read."""
    problems = []
    for rel, want in HASHES.items():
        path = ROOT / rel
        if not path.exists():
            problems.append(f"MISSING {rel}")
        elif sha256(path) != want:
            problems.append(f"HASH MISMATCH {rel}")
    for name, want in CACHE_HASHES.items():
        path = CACHE / name
        if not path.exists():
            problems.append(f"MISSING cache {name}")
        elif sha256(path) != want:
            problems.append(f"HASH MISMATCH cache {name}")
    if OUT.exists():
        problems.append(f"{OUT.name} exists; confirmation already "
                        "run, refusing to re-roll")
    return problems


def main():
    problems = preflight()
    if problems:
        raise SystemExit("preflight failed:\n" + "\n".join(problems))
    print("preflight ok: all registered hashes match, no prior results")
    if "--preflight" in sys.argv:
        return

    sys.path.insert(0, str(ROOT / "scripts"))
    sys.path.insert(0, str(ROOT / "src"))
    import numpy as np
    import phasec
    from run_mcpatlas_baselines import load

    from toolshortlist import Catalogue, ColdConfig, Router, Tool
    from toolshortlist.text import decompose_query, index_text

    tasks, tools, _ = load()
    split = json.loads((ROOT / "data/mcpatlas_split.json").read_text())
    by_id = {t["id"]: t for t in tasks}
    dev = [by_id[i] for i in split["dev"]]
    test = [by_id[i] for i in split["test"]]
    assert len(test) == 350 and len(tools) == 331

    catalogue = Catalogue.from_tools([
        Tool(id=t["id"], name=t["name"], namespace=t["server"],
             description=t["description"],
             input_schema=t["inputSchema"],
             entrypoint_kind=(phasec.gold_type(t["id"])
                              if phasec.gold_type(t["id"])
                              in ("discovery", "search") else ""))
        for t in tools])
    tool_vecs = np.load(CACHE / "qwen3-0.6b-q-tools-95b97c78d3df4336.npy")
    vec_of = {index_text(tool): tool_vecs[i]
              for i, tool in enumerate(catalogue.tools)}
    old_subs = [phasec.decompose(t["prompt"]) for t in dev + test]
    old_vecs = np.load(CACHE / "qwen3-0.6b-q-clauses-241faeb1e6744212.npy")
    pos = 0
    for subs in old_subs:
        for q in subs:
            vec_of[q] = old_vecs[pos]
            pos += 1
    for name in ("cold-clause-variants.npz", "cold-test-clauses.npz"):
        saved = np.load(CACHE / name, allow_pickle=True)
        vec_of.update(dict(zip(saved["texts"].tolist(), saved["vecs"])))

    cfg = ColdConfig.candidate_v2()
    subqueries = [decompose_query(
        t["prompt"], max_queries=cfg.max_subqueries,
        min_clause_words=cfg.min_clause_words,
        split_commas=cfg.split_commas) for t in test]
    missing = sorted({q for subs in subqueries for q in subs
                      if q not in vec_of})
    print(f"test tasks={len(test)} missing clause vecs={len(missing)}")
    if missing:  # registered embedder fallback; count is reported
        from fastembed import TextEmbedding
        embedder = TextEmbedding(
            "Qwen/Qwen3-Embedding-0.6B-Q", threads=2,
            cache_dir=str(pathlib.Path.home()
                          / "workspace" / ".fastembed_cache"))
        vecs = np.array(list(embedder.embed(
            [PREFIX + q for q in missing], batch_size=32)),
            dtype=np.float32)
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
        vec_of.update(dict(zip(missing, vecs)))

    class CachedEmbedder:
        def __call__(self, texts):
            return [vec_of[t].tolist() for t in texts]

        def embed_query(self, query):
            return vec_of[query].tolist()

    def score(config):
        router = Router(catalogue, embedder=CachedEmbedder(),
                        cold_config=config)
        rows, lat = [], []
        for task in test:
            t0 = time.perf_counter()
            ranked = list(router.route(task["prompt"], top_k=20).ids)
            lat.append((time.perf_counter() - t0) * 1000)
            gold = set(task["gold"])
            rows.append({
                "recall@10": len(set(ranked[:10]) & gold) / len(gold),
                "recall@20": len(set(ranked[:20]) & gold) / len(gold),
                "completeness@20": float(gold <= set(ranked[:20]))})
        agg = {m: round(statistics.mean(r[m] for r in rows), 4)
               for m in rows[0]}
        agg["complete"] = int(sum(r["completeness@20"] for r in rows))
        agg["tasks"] = len(rows)
        lat = np.array(lat)
        agg["router_only_ms"] = {
            f"p{p}": round(float(np.percentile(lat, p)), 1)
            for p in (50, 99, 99.9)} | {"n": len(lat)}
        return agg, rows

    # Control gate: deterministic reproduction of the headline.
    control, control_rows = score(ColdConfig.recommended())
    print("control recommended:", control)
    for metric, want in PUBLISHED.items():
        if abs(control[metric] - want) > 0.00005:
            raise SystemExit(
                f"INVALID RUN: control {metric}={control[metric]} "
                f"!= published {want}; aborting before candidate "
                "scoring. Record as infrastructure failure.")

    candidate, cand_rows = score(cfg)
    print("candidate_v2:", candidate)

    rng = np.random.RandomState(0)
    boot = rng.randint(0, 350, size=(10000, 350))
    paired = {}
    for metric in PUBLISHED:
        diff = (np.array([r[metric] for r in cand_rows])
                - np.array([r[metric] for r in control_rows]))
        s = diff[boot].mean(axis=1)
        paired[metric] = {
            "delta": round(float(diff.mean()), 4),
            "ci95": [round(float(np.percentile(s, 2.5)), 4),
                     round(float(np.percentile(s, 97.5)), 4)],
            "p_gt0": round(float(np.mean(s > 0)), 3)}
    # Wilson 95% CI for C@20 proportion.
    p, n, z = candidate["complete"] / 350, 350, 1.96
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / denom

    passed = (candidate["complete"] >= 53
              and candidate["recall@10"] >= 0.3646
              and candidate["recall@20"] >= 0.50)
    OUT.write_text(json.dumps({
        "config": "ColdConfig.candidate_v2 (namespace-MMR 0.05/free2 "
                  "head10, tail namespace_cap=5; rest identical to "
                  "recommended)",
        "preregistration": "docs/benchmarks/candidate-v2-preregistration.md",
        "missing_clause_vecs_embedded": len(missing),
        "control_recommended": control,
        "candidate_v2": candidate,
        "paired_bootstrap_vs_control": paired,
        "c20_wilson_ci95": [round(centre - half, 4),
                            round(centre + half, 4)],
        "decision_rule": "pass iff complete>=53/350 and R@10>=0.3646 "
                         "and R@20>=0.50",
        "verdict": "pass" if passed else "fail",
    }, indent=1))
    print("verdict:", "pass" if passed else "fail", "wrote", OUT.name)


if __name__ == "__main__":
    main()
