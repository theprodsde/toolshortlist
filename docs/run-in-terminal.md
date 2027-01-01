# Run it in the terminal

toolshortlist is a Python library (≥ 3.10, core is stdlib-only).
There is **no CLI**: no console script and no `python -m
toolshortlist` — you run the bundled examples, your own script, or
the test suite. Everything below runs offline; the only download
is the optional embedding extra's model.

## Install

```bash
git clone https://github.com/theprodsde/toolshortlist
cd toolshortlist
pip install .                  # core: stdlib only, no dependencies
pip install ".[embedding]"     # optional: sentence-transformers embedder
pip install -e ".[dev]"        # contributors: pytest for the test suite
```

Not on PyPI yet — install from the checkout. The examples also run
straight from a checkout with nothing installed, because each one
puts `src/` on `sys.path` itself.

## Run the examples

```bash
python3 examples/quickstart.py           # route + expand + abstain, 4 tools
python3 examples/from_github_catalogue.py  # 98 real GitHub MCP tools
python3 examples/embedding_callable.py   # inject-your-own embedder seam
python3 examples/token_savings.py        # flat vs shortlist tokens, measured
python3 examples/add_your_tools.py       # from_mcp / from_json / from_tools
```

Expected output (scores are deterministic; latency varies):

```text
$ python3 examples/quickstart.py
route: abstained=False tokens~53 (flat would be ~228)
  1. filesystem/list_directory score=7.039
request_more_tools: abstained=False tokens~47 (flat would be ~228)
  1. filesystem/read_file score=6.457
abstain: abstained=True tokens~0 (flat would be ~228)
  reason: no tool matched the query above the abstention threshold

$ python3 examples/from_github_catalogue.py
catalogue: 98 tools, flat ~18,955 schema tokens
shortlist: ~1,088 tokens, 0.22 ms
  1. github/pull_requests/list_pull_requests score=11.817 ~259 tokens
  ...
```

## Try it interactively

From the repo root, with the package installed (or
`PYTHONPATH=src`):

```bash
PYTHONPATH=src python3
```

```python
from toolshortlist import Catalogue, Router

catalogue = Catalogue.from_json("data/github_mcp_catalogue.json")
router = Router(catalogue)
result = router.route("search code in a repository",
                      token_budget=1_500, top_k=5)
result.ids
result.estimated_tokens, result.trace.flat_tokens
more = router.expand("create a new issue", loaded=result, top_k=5)
more.ids
```

## Run the tests

```bash
pip install -e ".[dev]"
python3 -m pytest tests -q
```

`pyproject.toml` already sets `testpaths = ["tests"]` and
`pythonpath = ["src"]`, so no environment setup is needed. A
single file, e.g. the package API tests:

```bash
python3 -m pytest tests/test_package_router.py -q
```

Without pytest, the stdlib runner covers most of the suite —
but not all of it: `tests/test_usage_prior.py` imports pytest, so
`python3 -m unittest discover -s tests` reports one import error
for that module while the rest run. Use pytest for the full
suite; that is what CI runs.

```bash
python3 -m unittest tests.test_package_router -v   # 26 API tests, stdlib only
```

## Benchmarks

Benchmark/reproduction scripts live in `scripts/` and
`benchmarks/`; each phase doc under `docs/` gives its exact
reproduction command and dataset licence (MCP-Atlas CC BY 4.0;
ToolRet is download-only, never vendored). Headline numbers and
their caveats are canonical in [results.md](results.md) — do not
quote a phase doc's superseded arm as the current result.

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `ModuleNotFoundError: No module named 'toolshortlist'` | Not installed and not in the repo root: `pip install .`, or run with `PYTHONPATH=src` from the checkout |
| `No module named toolshortlist.__main__` | Expected — there is no CLI; run an example or your own script |
| `ValueError: duplicate tool id` | Two servers expose the same name without namespaces — pass `{server: [tools]}` or explicit `id`s ([adding tools](adding-tools.md)) |
| Everything abstains | Query vocabulary never overlaps descriptions (BM25), or `abstain_threshold` too high for your embedder — check `trace.abstain_reason`, add aliases, or inject an embedder |
| Shortlist misses the tool you expected | Check `trace.skipped_over_budget` (budget), then the tool's description/aliases; expand per subtask instead of raising `top_k` blindly |
