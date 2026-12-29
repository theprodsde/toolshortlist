# Copyright 2026 Karan Gehlod / TheProdSDE
# SPDX-License-Identifier: Apache-2.0
"""One-command scaling-curve benchmark.

    python benchmarks/run_benchmark.py --quick [--with-perf]
    python benchmarks/run_benchmark.py --full  [--with-perf]

Scales 40 / 98 / 331 / 44,453 tools. The 40-tool single-tool
recall@6 setting (external BM25 router: 40 tools -> 6, 96% over 25
cases) is replicated newly on a deterministic subset; 98 is newly
run; 331 (MCP-Atlas) and 44,453 (ToolRet) arms are recorded
aggregates from data/*.json, labelled recorded in every output.
--full additionally reruns BM25 from raw local data when present
(MCP-Atlas schemas harvested locally; ToolRet download-only, never
vendored) as a verification check. Writes schema-versioned JSON,
a generated Markdown summary and PNG+SVG plots under
benchmarks/results/.
"""
import argparse
import datetime
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))

import scaling_arms  # noqa: E402
import scaling_core as core  # noqa: E402
import scaling_perf  # noqa: E402
import scaling_plots  # noqa: E402
import scaling_report  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]

CAVEATS = [
    "Not a controlled pool-size sweep: dataset, query set, gold "
    "count, token kind and embedding model all change across "
    "scales. The curve shows how the easy single-tool setting "
    "differs from multi-tool reality; it does not isolate pool "
    "size as the cause.",
    "40/98 queries are synthetic template queries generated from "
    "tool names (direct + paraphrase dev split), so lexical arms "
    "saturate at recall 1.000. This replicates the shape of the "
    "external 40-tool/25-case/96% recall@6 setting, not its tools "
    "or queries, and supports no superiority claim at 40 tools.",
    "Embedding arm differs by scale: corpus TF-IDF+SVD LSA at "
    "40/98 (newly run, no neural model), bge-base at 331 and "
    "MiniLM at 44,453 (recorded). Phase C at 40/98 is a lexical "
    "proxy (decompose + alias BM25 + namespace feature), not the "
    "recorded bge Phase C arm at 331; Phase C was not run at "
    "44,453 (no namespace/schema fields in ToolRet).",
    "Recorded arms are aggregates from data/*.json; metrics that "
    "were never recorded (recall@6 at 331/44,453, completeness@20 "
    "at 44,453, latency p95 at 331) are null/n/a, never "
    "interpolated.",
    "MCP-Atlas gold is trajectory-derived (lower-bound recall); "
    "some harvested schemas are reconstructed (labelled in "
    "data/mcpatlas_baselines.json). MCP-Atlas is CC BY 4.0 "
    "(ScaleAI); see NOTICE. ToolRet has no declared licence: "
    "download-only, never vendored; only aggregates and split "
    "ids are published.",
    "Tokens are not one unit across scales: ceil(bytes/4) schema "
    "estimator at 40/98, tiktoken cl100k_base schema tokens at "
    "331, ceil(bytes/4) documentation tokens at 44,453.",
    "Latency: newly run arms are warm single-query at 98 tools "
    "with n>=10,000, GC disabled during measurement; recorded "
    "331-tool embedding/hybrid arms have n=1,050 or less, so "
    "their p99.99 is the max, labelled as such. Machines differ "
    "between newly run and recorded. The newly run wall-clock "
    "tail was measured on a shared VM and includes scheduler "
    "preemption (periodic ~30-50ms stalls); cpu_percentiles and "
    "cpu_ms_per_query in the JSON exclude preemption and are "
    "the stable arm-comparison numbers.",
]


def build_results(mode, with_perf):
    scales = [
        scaling_arms.github_scale(ROOT, 40),
        scaling_arms.github_scale(ROOT, 98),
        scaling_arms.recorded_mcpatlas_scale(ROOT),
        scaling_arms.recorded_toolret_scale(ROOT),
    ]
    # Latency before verification: the 44,453-tool rerun loads
    # ~100MB of raw data and would inflate the peak-RSS figures
    # reported beside the 98-tool arms.
    latency = {
        "newly_run": (scaling_perf.newly_run_latency(ROOT)
                      if with_perf else []),
        "recorded": scaling_perf.recorded_latency(ROOT),
    }
    verification = []
    if mode == "full":
        verification = [
            scaling_arms.verify_mcpatlas_bm25(ROOT),
            scaling_arms.verify_toolret_bm25(ROOT),
        ]
    sources = [
        "data/github_mcp_catalogue.json", "data/queries_dev.json",
        "data/mcpatlas_tasks.json", "data/mcpatlas_split.json",
        "data/mcpatlas_baselines.json",
        "data/mcpatlas_phasec_final.json",
        "data/mcpatlas_phasec_latency.json",
        "data/toolret_baselines.json", "data/toolret_split.json",
    ]
    return {
        "schema_version": core.SCHEMA_VERSION,
        "generated_at": datetime.datetime.now(
            datetime.timezone.utc).isoformat(timespec="seconds"),
        "mode": mode,
        "seed": core.SEED,
        "environment": core.capture_environment(ROOT),
        "source_files": {name: core.sha256_file(ROOT / name)
                         for name in sources},
        "scales": scales,
        "latency": latency,
        "verification_reruns": verification,
        "caveats": CAVEATS,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--quick", action="store_true",
                       help="newly run 40/98, recorded 331/44,453 "
                            "(default)")
    group.add_argument("--full", action="store_true",
                       help="quick + BM25 verification reruns "
                            "from raw local data when present")
    parser.add_argument("--with-perf", action="store_true",
                        help="measure latency (n>=10,000 per arm "
                             "at 98 tools)")
    parser.add_argument("--no-plots", action="store_true",
                        help="skip PNG/SVG generation")
    parser.add_argument("--out-dir", type=pathlib.Path,
                        default=ROOT / "benchmarks" / "results")
    args = parser.parse_args(argv)
    mode = "full" if args.full else "quick"
    results = build_results(mode, args.with_perf)
    core.validate_results(results)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.out_dir / "scaling_results.json"
    json_path.write_text(json.dumps(results, indent=1) + "\n")
    summary_path = args.out_dir / "summary.md"
    summary_path.write_text(scaling_report.render_summary(results))
    print(f"wrote {json_path}")
    print(f"wrote {summary_path}")
    if not args.no_plots:
        for path in scaling_plots.generate_plots(
                results, args.out_dir / "plots"):
            print(f"wrote {path}")
    for scale in results["scales"]:
        arms = ", ".join(
            f"{a['arm']} R@10={a['recall_at_10']}"
            for a in scale["arms"]
            if a["recall_at_10"] is not None)
        print(f"{scale['pool_tools']:>6} tools: {arms}")
    for check in results["verification_reruns"]:
        print(f"verification {check['check']}: {check['status']}"
              + (f" delta R@10 {check['delta_recall_at_10']:+.4f}"
                 if check["status"] == "newly_run" else
                 f" ({check['reason']})"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
