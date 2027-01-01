# Contributing to toolshortlist

Thanks for helping. This project measures honestly: losses are
published, bars are declared before runs, and no claim ships
without reproducible evidence. Contributions that keep that bar
are very welcome — especially real catalogues, failure cases,
and feedback from running it in an actual agent.

## Ways to contribute

- **Feedback / discussion** — how you set it up, what token
  saving you measured, where routing missed. Use
  [Discussions](https://github.com/theprodsde/toolshortlist/discussions)
  (Q&A, Ideas, Show and tell) or the feedback issue form.
- **Bug reports** — use the bug form; include catalogue size,
  strategy, query, expected vs returned tool ids, and the trace.
- **Benchmark scenarios** — realistic queries/tools with
  meaningful assertions; failures reported honestly are valued,
  not hidden.
- **Code** — pick an issue, comment to claim it, open a PR.

## Ground rules (project invariants)

- **No LLM in the decision path.** Routing must stay
  deterministic and millisecond-class; an embedder callable may
  be injected, a model call may not decide.
- **Benchmark claims rest on public datasets**, with losses
  published. Synthetic data is for harness checks/ablations.
- **Latency claims include tail percentiles** (p99/p99.9/p99.99)
  with sample counts, never p50 alone.
- **Cold and history-assisted numbers are never blended.**
  Usage history is opt-in and its frequency-prior caveat stays.
- **No growing hand-made word lists** or dataset-specific hacks;
  principled mechanisms, small named config with rationale.
- Contributor PRs merge first for proper credit; maintainer
  changes stack on top. Nothing merges without CI green.

## Development

```bash
git clone https://github.com/theprodsde/toolshortlist
cd toolshortlist
pip install -e ".[dev]"        # core is stdlib-only
python3 -m pytest tests -q
python3 examples/quickstart.py # offline, no LLM
```

## Pull requests

Fill the PR template truthfully: exactly one type ticked,
checklist items ticked only if done (else `n/a — reason`).
Update `CHANGELOG.md` under `[Unreleased]` and docs when
behaviour/usage changes. CI must run and go green before merge;
first-time-fork PRs need a maintainer to approve workflow runs.
