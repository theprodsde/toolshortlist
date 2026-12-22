# toolshortlist

**Status: Phase 1 dataset + hard query slice + Phase 2 baselines +
Phase A (ToolRet) + Phase B (MCP-Atlas) public-data baselines built;
router not yet built.** Synthetic data is demoted to controlled
ablations — headline evidence is public data
([ToolRet Phase A](docs/toolret-phase-a.md),
[MCP-Atlas Phase B](docs/mcpatlas-phase-b.md)). Straight result on
real MCP tasks (331-tool catalogue): namespace routing Recall@10
0.153 vs embedding 0.207 — the namespace bet is not winning yet,
and the report says why.
Docs:
[Requirements](docs/REQUIREMENTS.md) ·
[Architecture](docs/ARCHITECTURE.md) ·
[Roadmap](docs/ROADMAP.md) ·
[Dataset card](docs/dataset.md) ·
[Hard slice design](docs/hard-slice.md) ·
[Phase 2 baselines](docs/phase2-baselines.md) — 500 synthetic tools
+ 98 real GitHub MCP tools, 698 labelled queries + 238 hard queries
(dev/held-out). Straight result so far: on hard queries BM25
Recall@10 is 0.569 and namespace tag-overlap top-2 is 0.542 — the
namespace bet is not winning yet, and the report says why.

> An agent with 500 tools can't put every schema in context.
> Route the query to the right namespace, load only that subset —
> and prove, with numbers, that the right tool was in it.

## The problem

400–500 tools × ~150–300 schema tokens each = 75k–150k tokens per turn
before the user speaks, plus degraded tool choice from near-duplicate
tools competing in one flat list. This problem surfaced repeatedly in
interviews: *how does the agent select the right tool correctly,
without burning tokens — and how do you validate the selection?*

## The approach

1. **Recipes library** — known task patterns map deterministically to
   required namespaces/tools ("open PRs in my repo" → `github.pull_requests`).
   Recipes handle the common cases; screening handles the rest.
2. **Compact capability index** — screening sees namespace names +
   one-line summaries + tag keywords (~375 tokens for 25 namespaces),
   never full schemas. Feeding all tags/schemas to the screener would
   just move the context problem one level up.
3. **Recursive namespace tree** — namespaces nest (`github` →
   `pull_requests`/`issues`/`actions`); screening descends level by
   level, each level a small menu, and stops when a node holds ≤15
   tools. Cost grows with tree depth, not tool count. Tag/graph
   cross-links overlay the tree for tools with multiple homes.
4. **Confidence + margin loading** — clear winner loads one branch;
   low margin loads top-2/3. **Escape hatch:** `request_more_tools`
   expands mid-task, so wrong screening is a detour, not a dead end.
   Nothing plausible → abstain rather than force a wrong tool.
5. **Validation first-class** — router Recall@k (the accuracy ceiling)
   measured separately from selection accuracy, against a flat
   baseline, with a random-router negative control. Tokens, latency,
   fallback rate, and per-namespace failures published with raw outputs.

## What success looks like (to be measured, not claimed)

≥80% fewer tool-schema tokens than flat loading at 500 tools, with
end-to-end selection accuracy within 2 points of flat on a held-out
labelled set — or a report that says plainly the bar was missed and why.

## Planned quick start

_Not yet available — implementation begins after requirements review._
Planned shape: register a catalog (MCP/OpenAI/Anthropic/JSON), route a
query to a budgeted tool subset with an auditable trace, run the eval
harness against the flat baseline.

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
