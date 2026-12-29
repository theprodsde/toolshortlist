# benchmarks

Scaling-curve benchmark (40 / 98 / 331 / 44,453 tools). See
[docs/scaling-curve.md](../docs/scaling-curve.md) for method,
results and caveats.

```bash
python benchmarks/run_benchmark.py --quick --with-perf
python benchmarks/run_benchmark.py --full  --with-perf   # + BM25 verification reruns from raw local data
python benchmarks/run_benchmark.py --quick --no-plots    # JSON + summary only
```

Modules: `run_benchmark.py` (CLI), `scaling_core.py` (metrics,
percentiles, environment, schema validation), `scaling_arms.py`
(newly run + recorded arms, verification reruns),
`scaling_perf.py` (latency), `scaling_plots.py` (PNG/SVG),
`scaling_report.py` (generated Markdown summary).
Generated outputs: `results/scaling_results.json`,
`results/summary.md`, `results/plots/*.{png,svg}` — regenerate,
never hand-edit. Recorded vs newly run provenance is labelled on
every arm; ToolRet data is download-only and never vendored.
