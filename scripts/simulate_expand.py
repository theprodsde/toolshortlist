# Copyright 2026 Karan Gehlod / TheProdSDE
# SPDX-License-Identifier: Apache-2.0
"""Agent-in-loop expand simulation (docs/expand-simulation.md).

Question: cold one-shot completeness@20 is 0.071 (Phase D,
Qwen3-Embedding-0.6B-Q clause-max + discovery, bar 0.15). Does
iterative Router.expand per clause/subtask beat a budget-matched
one-shot shortlist, with no usage history and no LLM?

Simulation, prompt-only, frozen MCP-Atlas split (dev 150 tune,
test 350 report once), cached Phase D embeddings only (this script
fails loud rather than downloading/re-embedding):

- Initial load: clause-max + discovery top-10 (Phase D cold config).
- Expand: rounds of round-robin requests, one next unseen tool per
  clause per round, from that clause's own ranking (the agent asks
  for more tools for the subtask it is on; loaded ids excluded,
  exactly Router.expand semantics). Batch size per clause only
  changes round count, not the final set, so it is reported as
  rounds-to-cap, not tuned as a quality lever.
- Arms: one-shot top-N; expand-global (next from the clause-max
  ranking; sanity arm, must equal one-shot at the same cap);
  expand-clause at matched caps; expand-clause with a score-floor
  stopping rule (a clause stops asking when its next candidate
  scores below tau); expand-clause token-capped at the dev-mean
  one-shot token spend; oracle-stop expand (gold used ONLY to stop,
  never to select: an upper bound on what a perfect agent that
  knows when it is done could save, not a deployable policy).

What this does not model: a real agent reformulating the subtask
query after seeing tool results, or deciding a subtask is done
from execution feedback. Clauses are a subtask proxy; the fixed-
budget and score-floor arms are the deployable readings, the
oracle arm bounds the stopping-rule value.
"""
import hashlib
import json
import pathlib
import random
import statistics
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))
sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src"))
import numpy as np  # noqa: E402
import phasec  # noqa: E402
from run_mcpatlas_baselines import load  # noqa: E402
from run_phase_d import CACHE, DISC_BOOST, DISC_TOP_N, MODELS  # noqa: E402

from toolshortlist import Catalogue  # noqa: E402
from toolshortlist.text import index_text  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
LABEL = "qwen3-0.6b-q"
CAPS = (10, 20, 30, 40, 50, 60, 80, 100)
TAUS = (0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80)


def cached(label, model, texts, prefix=""):
    """Phase D cache read; never embed (68 min on this VM)."""
    key = hashlib.sha256(
        (model + prefix + "\n".join(texts)).encode()).hexdigest()[:16]
    path = CACHE / f"{label}-{key}.npy"
    if not path.exists():
        raise SystemExit(f"missing cached embeddings {path}; "
                         "run scripts/run_phase_d.py first")
    return np.load(path)


def discovery_boost_row(row, servers, is_disc):
    top_servers = set(servers[np.argsort(-row)[:DISC_TOP_N]])
    return row + np.array([
        DISC_BOOST if is_disc[i] and servers[i] in top_servers
        else 0.0 for i in range(len(row))])


class Task:
    """Per-task rankings: global clause-max + per-clause."""

    def __init__(self, task, clause_scores, servers, is_disc,
                 clause_discovery):
        self.gold = set(task["gold"])
        self.n_clauses = clause_scores.shape[0]  # incl. full prompt
        boosted = [discovery_boost_row(r, servers, is_disc)
                   if clause_discovery else r
                   for r in clause_scores]
        self.clause_scores = boosted
        self.clause_rankings = [list(np.argsort(-r)) for r in boosted]
        global_row = discovery_boost_row(
            clause_scores.max(axis=0), servers, is_disc)
        self.global_ranking = list(np.argsort(-global_row))

    def subtask_rankings(self, clause_set):
        # decompose() puts the full prompt first, then clauses.
        if clause_set == "clauses" and self.n_clauses > 1:
            return self.clause_rankings[1:], self.clause_scores[1:]
        return self.clause_rankings, self.clause_scores


def expand_sequence(task, clause_set, cap, tau=None, oracle=False,
                    token_cap=None, tokens=None):
    """Loaded ids in exposure order + stage sizes (init, rounds).

    Round-robin: one next unseen tool per subtask per round.
    tau: a subtask stops asking when its next candidate's score
    (boosted cosine) is below tau. oracle: stop as soon as the
    loaded set covers gold (stopping only; selection is blind).
    token_cap: stop before exceeding the schema-token budget.
    """
    rankings, scores = task.subtask_rankings(clause_set)
    loaded, seen = [], set()
    spent = 0

    def take(i):
        nonlocal spent
        loaded.append(i)
        seen.add(i)
        if tokens is not None:
            spent += tokens[i]

    for i in task.global_ranking[:10]:
        take(i)
    stages = [len(loaded)]
    pointers = [0] * len(rankings)
    active = [True] * len(rankings)
    while len(loaded) < cap and any(active):
        if oracle and task.gold <= {IDS[i] for i in loaded}:
            break
        progressed = False
        for c, ranking in enumerate(rankings):
            if not active[c] or len(loaded) >= cap:
                continue
            while (pointers[c] < len(ranking)
                   and ranking[pointers[c]] in seen):
                pointers[c] += 1
            if pointers[c] >= len(ranking):
                active[c] = False
                continue
            nxt = ranking[pointers[c]]
            if tau is not None and scores[c][nxt] < tau:
                active[c] = False
                continue
            if (token_cap is not None
                    and spent + tokens[nxt] > token_cap):
                active[c] = False
                continue
            pointers[c] += 1
            take(nxt)
            progressed = True
            if oracle and task.gold <= {IDS[i] for i in loaded}:
                break
        stages.append(len(loaded))
        if not progressed:
            break
    return loaded, stages


IDS = []  # tool ids by index, set in main


def row_metrics(loaded, stages, gold, tokens):
    ids = [IDS[i] for i in loaded]
    hit = len(set(ids) & gold)
    stage_tokens = [sum(tokens[i] for i in loaded[:s])
                    for s in stages]
    return {
        "complete": float(gold <= set(ids)),
        "recall": hit / len(gold) if gold else 0.0,
        "tools": len(loaded),
        "tokens": stage_tokens[-1] if stage_tokens else 0,
        # Schemas re-sent every turn: sum of loaded-set tokens
        # over init + each expand round.
        "cumulative_tokens": sum(stage_tokens),
        "rounds": max(0, len(stages) - 1),
    }


def aggregate(rows):
    out = {m: round(statistics.mean(r[m] for r in rows), 4)
           for m in rows[0]}
    out["tools_p50"] = statistics.median(r["tools"] for r in rows)
    out["tools_p90"] = sorted(r["tools"] for r in rows)[
        int(0.9 * (len(rows) - 1))]
    out["tokens_p50"] = statistics.median(r["tokens"] for r in rows)
    out["tasks"] = len(rows)
    return out


def arm_oneshot(tasks, cap, tokens):
    return [row_metrics(t.global_ranking[:cap], [cap], t.gold,
                        tokens) for t in tasks]


def arm_oneshot_tokencap(tasks, token_cap, tokens):
    """Router budget semantics: walk the ranking, skip tools that
    do not fit, keep smaller ones that do."""
    rows = []
    for t in tasks:
        loaded, spent = [], 0
        for i in t.global_ranking:
            if spent + tokens[i] <= token_cap:
                loaded.append(i)
                spent += tokens[i]
        rows.append(row_metrics(loaded, [len(loaded)], t.gold,
                                tokens))
    return rows


def arm_expand(tasks, clause_set, cap, tokens, **kw):
    rows = []
    for t in tasks:
        loaded, stages = expand_sequence(
            t, clause_set, cap, tokens=tokens, **kw)
        rows.append(row_metrics(loaded, stages, t.gold, tokens))
    return rows


def paired_bootstrap_ci(rows_a, rows_b, metric="complete",
                        reps=2000, seed=0):
    diffs = [a[metric] - b[metric] for a, b in zip(rows_a, rows_b)]
    rng = random.Random(seed)
    means = sorted(
        statistics.mean(rng.choice(diffs) for _ in diffs)
        for _ in range(reps))
    return [round(means[int(0.025 * reps)], 4),
            round(means[int(0.975 * reps)], 4)]


def main():
    global IDS
    tasks_all, tools, _ = load()
    split = json.loads((ROOT / "data/mcpatlas_split.json").read_text(encoding="utf-8"))
    by_id = {t["id"]: t for t in tasks_all}
    dev_raw = [by_id[i] for i in split["dev"]]
    test_raw = [by_id[i] for i in split["test"]]
    IDS = [t["id"] for t in tools]
    catalogue = Catalogue.from_mcp({
        server: [{"name": t["name"],
                  "description": t["description"],
                  "inputSchema": t["inputSchema"]}
                 for t in tools if t["server"] == server]
        for server in sorted({t["server"] for t in tools})})
    by_key = {(t.namespace, t.name): t for t in catalogue.tools}
    # Package estimator (ceil(bytes/4)), what Router budgets with.
    tokens = [by_key[(t["server"], t["name"])].schema_tokens
              for t in tools]
    index_texts = [index_text(by_key[(t["server"], t["name"])])
                   for t in tools]
    all_raw = dev_raw + test_raw
    subqueries = [phasec.decompose(t["prompt"]) for t in all_raw]
    flat = [q for qs in subqueries for q in qs]
    model, prefix = MODELS[LABEL]
    tool_vecs = cached(f"{LABEL}-tools", model, index_texts)
    query_vecs = cached(f"{LABEL}-clauses", model, flat, prefix)
    clause_scores = query_vecs @ tool_vecs.T
    servers = np.array([t["server"] for t in tools])
    is_disc = np.array([phasec.gold_type(i) == "discovery"
                        for i in IDS])
    missing_gold = sorted({g for t in all_raw for g in t["gold"]}
                          - set(IDS))

    def build(raw, task_offset, clause_discovery):
        out = []
        idx = sum(len(qs) for qs in subqueries[:task_offset])
        for task, qs in zip(raw, subqueries[task_offset:]):
            out.append(Task(task, clause_scores[idx:idx + len(qs)],
                            servers, is_disc, clause_discovery))
            idx += len(qs)
        return out

    n_dev_clauses = len(dev_raw)  # task offset into subqueries
    results = {
        "config": {"model": model, "initial_top_k": 10,
                   "discovery_top_n": DISC_TOP_N,
                   "discovery_boost": DISC_BOOST,
                   "history": False, "llm": False,
                   "token_estimator": "package ceil(bytes/4)",
                   "flat_tokens": sum(tokens),
                   "pool_tools": len(tools),
                   "gold_missing_from_pool": missing_gold,
                   "mean_gold_dev": round(statistics.mean(
                       len(t["gold"]) for t in dev_raw), 3),
                   "mean_gold_test": round(statistics.mean(
                       len(t["gold"]) for t in test_raw), 3),
                   "mean_subtasks_dev": round(statistics.mean(
                       max(1, len(qs) - 1)
                       for qs in subqueries[:len(dev_raw)]), 3),
                   "mean_subtasks_test": round(statistics.mean(
                       max(1, len(qs) - 1)
                       for qs in subqueries[len(dev_raw):]), 3)},
        "dev_grid": {}, "test": {}}

    # --- dev tuning: clause set x per-clause discovery, cap 30 ---
    grid = {}
    for clause_set in ("clauses", "all"):
        for disc in (True, False):
            dev = build(dev_raw, 0, disc)
            rows = arm_expand(dev, clause_set, 30, tokens)
            grid[f"{clause_set}/disc={disc}"] = aggregate(rows)
    results["dev_grid"]["expand@30"] = grid
    best_key = max(grid, key=lambda k: (
        grid[k]["complete"], grid[k]["recall"], -grid[k]["tokens"]))
    clause_set = best_key.split("/")[0]
    clause_disc = best_key.endswith("True")
    results["dev_grid"]["frozen"] = {
        "clause_set": clause_set, "clause_discovery": clause_disc,
        "rule": "max dev completeness@30, tie recall, then tokens"}

    dev = build(dev_raw, 0, clause_disc)
    test = build(test_raw, n_dev_clauses, clause_disc)

    # --- dev tuning: score-floor tau under a mean-tools budget ---
    tau_grid = {}
    for tau in TAUS:
        rows = arm_expand(dev, clause_set, 60, tokens, tau=tau)
        tau_grid[str(tau)] = aggregate(rows)
    results["dev_grid"]["tau_cap60"] = tau_grid
    frozen_tau = {}
    for budget in (20, 30):
        ok = [tau for tau in TAUS
              if tau_grid[str(tau)]["tools"] <= budget]
        frozen_tau[budget] = (max(ok, key=lambda tau: (
            tau_grid[str(tau)]["complete"],
            tau_grid[str(tau)]["recall"])) if ok else None)
    results["dev_grid"]["frozen_tau"] = {
        str(k): v for k, v in frozen_tau.items()}

    # Token caps from dev one-shot mean spend (frozen for test).
    token_caps = {}
    for cap in (20, 30):
        token_caps[cap] = round(aggregate(
            arm_oneshot(dev, cap, tokens))["tokens"])
    results["dev_grid"]["token_caps_from_dev_oneshot"] = {
        str(k): v for k, v in token_caps.items()}

    # --- frozen test report ---
    test_rows = {}
    for cap in CAPS:
        test_rows[f"oneshot@{cap}"] = arm_oneshot(test, cap, tokens)
        if cap > 10:
            test_rows[f"expand_clause@{cap}"] = arm_expand(
                test, clause_set, cap, tokens)
    # Sanity: expand-global must reproduce one-shot exactly.
    global_rows = []
    for t in test:
        loaded = t.global_ranking[:30]
        global_rows.append(row_metrics(loaded, [10, 30], t.gold,
                                       tokens))
    assert ([r["complete"] for r in global_rows]
            == [r["complete"] for r in test_rows["oneshot@30"]])
    for budget, tau in frozen_tau.items():
        if tau is not None:
            test_rows[f"expand_tau{tau}_budget{budget}"] = arm_expand(
                test, clause_set, 60, tokens, tau=tau)
    for cap, tcap in token_caps.items():
        test_rows[f"expand_tokencap{cap}"] = arm_expand(
            test, clause_set, 100, tokens, token_cap=tcap)
        test_rows[f"oneshot_tokencap{cap}"] = arm_oneshot_tokencap(
            test, tcap, tokens)
    for cap in (30, 60, 100):
        test_rows[f"oracle_stop@{cap}"] = arm_expand(
            test, clause_set, cap, tokens, oracle=True)
    results["test"] = {k: aggregate(v) for k, v in test_rows.items()}
    results["test"]["expand_minus_oneshot_complete_ci95"] = {
        str(cap): paired_bootstrap_ci(
            test_rows[f"expand_clause@{cap}"],
            test_rows[f"oneshot@{cap}"])
        for cap in (20, 30, 40, 60)}
    results["test"]["expand_minus_oneshot_recall_ci95"] = {
        str(cap): paired_bootstrap_ci(
            test_rows[f"expand_clause@{cap}"],
            test_rows[f"oneshot@{cap}"], metric="recall")
        for cap in (20, 30, 40, 60)}

    # Completeness curve, caps step 5 (descriptive, frozen config):
    # smallest cap reaching the 0.15 bar, each arm.
    curve = {}
    for cap in range(10, 105, 5):
        curve[str(cap)] = {
            "oneshot_complete": aggregate(
                arm_oneshot(test, cap, tokens))["complete"],
            "expand_complete": aggregate(arm_expand(
                test, clause_set, cap, tokens))["complete"]}
    results["test_curve_step5"] = curve
    # Oracle conditional: among tasks complete by cap 60, exposure
    # actually needed vs the fixed 60-tool load.
    oracle_rows = test_rows["oracle_stop@60"]
    done = [r for r in oracle_rows if r["complete"]]
    results["test_oracle_conditional"] = {
        "complete_by_60": len(done), "tasks": len(oracle_rows),
        "tools_mean": round(statistics.mean(
            r["tools"] for r in done), 2),
        "tools_p50": statistics.median(r["tools"] for r in done),
        "tokens_mean": round(statistics.mean(
            r["tokens"] for r in done)),
        "rounds_mean": round(statistics.mean(
            r["rounds"] for r in done), 2)}

    # Round trajectory on test (frozen config, cap 60).
    traj = []
    seqs = [expand_sequence(t, clause_set, 60, tokens=tokens)
            for t in test]
    for stage in range(0, 13):
        rows = []
        for t, (loaded, stages) in zip(test, seqs):
            s = stages[min(stage, len(stages) - 1)]
            rows.append(row_metrics(loaded[:s], stages[:stage + 1]
                                    if stage < len(stages)
                                    else stages, t.gold, tokens))
        agg = aggregate(rows)
        traj.append({"stage": stage, "tools": agg["tools"],
                     "complete": agg["complete"],
                     "recall": agg["recall"],
                     "tokens": agg["tokens"],
                     "cumulative_tokens": agg["cumulative_tokens"]})
    results["test_trajectory_cap60"] = traj

    # Stratification at cap 30.
    def strat(keyfn):
        buckets = {}
        for i, t in enumerate(test_raw):
            buckets.setdefault(keyfn(t, test[i]), []).append(i)
        return {k: {
            "tasks": len(v),
            "oneshot30_complete": round(statistics.mean(
                test_rows["oneshot@30"][i]["complete"]
                for i in v), 4),
            "expand30_complete": round(statistics.mean(
                test_rows["expand_clause@30"][i]["complete"]
                for i in v), 4),
            "oneshot30_recall": round(statistics.mean(
                test_rows["oneshot@30"][i]["recall"] for i in v), 4),
            "expand30_recall": round(statistics.mean(
                test_rows["expand_clause@30"][i]["recall"]
                for i in v), 4)} for k, v in sorted(buckets.items())}

    results["test_strata_cap30"] = {
        "gold_count": strat(lambda t, _: (
            "<=3" if len(t["gold"]) <= 3 else
            "4-5" if len(t["gold"]) <= 5 else ">=6")),
        "subtasks": strat(lambda _, t: (
            "1" if t.n_clauses <= 2 else
            "2" if t.n_clauses == 3 else "3+"))}

    # Dev headline for the frozen config (context, not selection).
    results["dev_frozen"] = {
        f"oneshot@{cap}": aggregate(arm_oneshot(dev, cap, tokens))
        for cap in (10, 20, 30)}
    results["dev_frozen"].update({
        f"expand_clause@{cap}": aggregate(
            arm_expand(dev, clause_set, cap, tokens))
        for cap in (20, 30)})

    out = ROOT / "data" / "mcpatlas_expand_sim.json"
    out.write_text(json.dumps(results, indent=1))
    print(json.dumps(results["config"], indent=1))
    print("dev grid expand@30:", json.dumps(grid, indent=1))
    print("frozen:", clause_set, clause_disc, "tau:", frozen_tau,
          "token caps:", token_caps)
    for k, v in results["test"].items():
        print(k, v)
    print("trajectory:", json.dumps(traj))
    print("strata:", json.dumps(results["test_strata_cap30"],
                                indent=1))
    print("wrote", out.name)


if __name__ == "__main__":
    main()
