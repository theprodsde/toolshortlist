# Setup and measured token saving

## Setup (2 minutes)

```bash
git clone https://github.com/theprodsde/toolshortlist
cd toolshortlist
pip install .                  # core: stdlib only
pip install ".[embedding]"     # optional embedder extra
python3 examples/token_savings.py
```

Wire it into an agent in three steps:

1. Build a `Catalogue` from your MCP `tools/list` output
   (`Catalogue.from_mcp(...)`, `from_json(path)`, or
   `from_tools(...)`).
2. Per subtask, `router.route(query, token_budget=1_500)`
   and load only `result.tools` schemas into context.
   Lead with `token_budget`, not `top_k`: at matched token
   spend, token-budgeting beat count-budgeting by +6–7
   completeness points on MCP-Atlas.
3. Mid-task, if the loaded set is missing a tool, call
   `router.request_more_tools(subtask, loaded=result)`.
   If `result.abstained`, ask or fall back — do not guess.

## Measured saving (bundled catalogue)

`examples/token_savings.py`, 98 real GitHub MCP tools,
BM25 default, `token_budget=1_500`, measured 2027-01-01:

```text
catalogue: 98 tools, flat ~18,955 schema tokens/turn
 1,486 tokens (92.2% saved, 8 tools)  list open pull requests
 1,476 tokens (92.2% saved, 5 tools)  create a new issue
 1,488 tokens (92.1% saved, 8 tools)  search code
 1,473 tokens (92.2% saved, 8 tools)  get file contents
mean shortlist ~1,481 vs flat 18,955 = 92.2% fewer tokens
```

Read that honestly: the saving is largely set by the budget
you choose. It is only real if the needed tool is in the
shortlist — recall is the ceiling (cold R@10 0.375,
completeness@20 0.106 on MCP-Atlas; see README). Token counts
are `ceil(utf8_bytes/4)` estimates, not a model tokenizer.

## Measure yours

Swap the catalogue and queries in `examples/token_savings.py`
for your own, label the gold tool per query, and report three
numbers together: tokens vs flat, recall of the gold tool,
and how often `expand()` recovered a miss. Share the result
in Discussions (Show and tell) — real catalogues are the
evidence this project needs most.
