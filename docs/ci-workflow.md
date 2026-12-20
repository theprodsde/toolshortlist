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
  docs:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - name: Check founding docs exist
        run: |
          test -f README.md
          test -f docs/REQUIREMENTS.md
          test -f docs/ARCHITECTURE.md
          test -f docs/ROADMAP.md
          test -f LICENSE
```
