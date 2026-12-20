# toolshortlist Phase 1 — source inventory & one correction to the plan

Prepared 2026-12-20. Research only; no code. Dataset-shape decision
is **pending Karan's M0 approval** — this document records both
options and the recommendation; it does not settle the decision.

## Correction: "real MCP servers" is harder than the plan implied

- The MCP project's reference repo now maintains only **7 reference
  servers** (Everything, Fetch, Filesystem, Git, Memory, Sequential
  Thinking, Time). Slack, Postgres, Google Drive, Sentry and the old
  GitHub reference server were moved to `servers-archived`. So a
  400–500 tool catalogue cannot be assembled from reference servers;
  it must come from **vendor-published** servers, most of which are
  remote + OAuth, so `tools/list` capture needs auth or a local
  package.
  Sources: https://raw.githubusercontent.com/modelcontextprotocol/servers/main/README.md
  and https://prowlo.com/blog/mcp-server-list
- **GitHub's official MCP server alone: 92 tools in 22 toolsets, 45
  loaded by default** (v2.1.0, Nov 2026). That is a ready-made real
  namespace tree — toolsets map almost 1:1 onto our namespace nodes,
  and it covers Karan's own "open PRs in my repo" example.
  Source: https://agentradar.cc/blog/github-mcp-server-tools
- A Dec 2026 audit of 25 official/reference servers found **688 tools
  totalling ~311,658 estimated schema tokens**, and tool count does
  **not** predict token cost (Brave Search: 9 tools, ~31k tokens;
  Cloudflare: 89 tools, ~7.8k tokens). Implication for our metrics:
  record **actual schema bytes/tokens per tool**, never assume a flat
  ~200 tokens/tool, or the ≥80% token-cut claim will not survive
  scrutiny.
  Source: https://dev.to/princejain756/i-audited-25-official-mcp-servers-688-tools-311658-tokens-and-where-417621-bytes-hide-2nh0
- The official MCP Registry (registry.modelcontextprotocol.io) is a
  metadata catalog with a read-only API — good for discovering vendor
  servers, but a listing is not an endorsement and it does not host
  tool schemas.
  Source: https://www.mcpbundles.com/guides/find-mcp-servers

## Discrepancy to settle before Phase 1

ROADMAP.md MVP says **400–500 synthetic tools first**, real MCP
catalogue in E6/M4. The plan given in chat today said real MCP first.
These give different evidence:

| | Synthetic first (roadmap) | Real first (today's plan) |
|---|---|---|
| Taxonomy control | Full: tree depth, overlaps, near-duplicates by design | Whatever vendors shipped; shallow, uneven |
| Stage-wise Recall@k | Clean attribution | Confounded by vendor naming quality |
| External validity | Weak until E6 | Strong from day one |
| Capture cost | Zero auth | OAuth/local packages per vendor, version drift |
| Token numbers | Assumed schema sizes | Real schema bytes |

**Recommendation: hybrid, roadmap order kept.** Synthetic controlled
catalogue (500 tools, ~25 namespaces, designed overlaps) for the
stage-wise metrics, plus **GitHub MCP's 92 real tools as the external
slice from the start** (one vendor, local binary, no OAuth needed to
list tools, toolsets = namespaces). That keeps M2 honest numbers fast
and answers "does it work on real tools?" without capturing 10 vendor
servers. Full multi-vendor catalogue stays E6.

External labelled benchmarks (ToolBench 16k+ APIs, API-Bank) exist for
tool selection, but they measure end selection/planning, not
namespace routing or token budget — useful as a later cross-check,
not as our dataset. Source:
https://github.com/intellistream/sagedata/blob/HEAD/sage/data/sources/agent_benchmark/external_benchmarks/README.md

## What Phase 1 then needs (no input blocking)

1. Synthetic catalogue generator spec: namespace tree, tool naming/
   description templates with deliberate near-duplicates, schema-size
   distribution sampled from real servers (not flat 200 tokens).
2. GitHub MCP capture: pin version, `tools/list` with all toolsets,
   store raw JSON + hash, map toolsets → namespace path.
3. Labelled queries: per-tool + paraphrase + multi-tool + no-tool,
   dev/held-out split, labelling guide (ROADMAP S0.3).
4. Dataset card: sources, versions, hashes, licence notes.

Gate remains M0: Karan accepts requirements + this dataset shape
before code.
