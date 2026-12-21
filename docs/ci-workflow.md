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
      - name: Check founding docs exist
        run: |
          test -f README.md
          test -f docs/REQUIREMENTS.md
          test -f docs/ARCHITECTURE.md
          test -f docs/ROADMAP.md
          test -f LICENSE
      - name: Dataset integrity tests
        run: python -m unittest discover -s tests -v
```

This runs the founding-docs check plus the Phase 1 dataset integrity
tests (`tests/test_dataset.py`, 4 tests). An earlier version of this
doc predated Phase 1 and only checked that docs exist — do not use it,
as CI would never run the dataset tests.
