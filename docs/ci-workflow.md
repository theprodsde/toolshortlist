# CI workflow (paste manually)

The Muse GitHub App cannot write `.github/workflows/*`. Create
`.github/workflows/ci.yml` in the GitHub web UI with:

```yaml
name: CI
on:
  push:
    branches: [main]
  pull_request:
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
      - name: Install package and test deps
        run: |
          python -m pip install --upgrade pip
          python -m pip install -e . pytest
      - name: Run tests
        run: python -m pytest tests -q
```

This runs the full suite (94 tests at the package + Phase D PR:
dataset integrity, baselines, MCP-Atlas/ToolRet recorded-result
checks, package router, scaling benchmark, usage prior). The core
package is stdlib-only, so no model downloads are needed in CI.
Earlier versions of this doc only checked founding docs / dataset
tests — do not use them, as CI would never run the package tests.
