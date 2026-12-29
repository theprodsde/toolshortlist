# Copyright 2026 Karan Gehlod / TheProdSDE
# SPDX-License-Identifier: Apache-2.0
"""Figures generated from the results document (never hand-drawn
numbers): scaling curve, recall/completeness by arm, tokens vs
completeness Pareto, latency percentiles. PNG + SVG each.

Honesty constraints baked into the figures: pool size, dataset,
query set, gold count and embedding model all change across
scales, so lines are dashed with a break annotation — this is not
a controlled pool-size-only sweep. Missing recorded metrics are
shown as gaps / n/a, never interpolated.
"""
import pathlib

import scaling_core as core

ARM_STYLE = {
    "bm25": ("BM25", "#0072B2", "o"),
    "embedding": ("embedding*", "#E69F00", "s"),
    "hybrid": ("hybrid RRF", "#009E73", "^"),
    "phasec": ("Phase C†", "#CC79A7", "D"),
    "random": ("random", "#999999", "x"),
}
FOOTNOTE = ("* embedding model differs by scale (LSA 40/98, "
            "bge-base 331, MiniLM 44,453).  "
            "† Phase C lexical proxy at 40/98, recorded bge "
            "Phase C at 331, not run at 44,453.\n"
            "Dataset, queries and gold count change across "
            "scales — not a controlled pool-size-only sweep; "
            "scaling-curve x axis is categorical, not to scale.")


def _series(results, metric):
    """(scale_index, value) per arm; categorical x because the
    pools span three orders of magnitude and a log axis crushes
    the 40/98/331 points together."""
    out = {}
    for i, scale in enumerate(results["scales"]):
        for arm in scale["arms"]:
            if arm.get(metric) is not None:
                out.setdefault(arm["arm"], []).append(
                    (i, arm[metric]))
    return out


def _save(fig, out_dir, name):
    paths = []
    for ext in ("png", "svg"):
        path = out_dir / f"{name}.{ext}"
        fig.savefig(path, dpi=200, bbox_inches="tight")
        paths.append(str(path))
    return paths


def _scaling_curve(plt, results, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True)
    for ax, metric, title in (
            (axes[0], "recall_at_10", "Recall@10 by pool size"),
            (axes[1], "completeness_at_20",
             "Completeness@20 by pool size")):
        offsets = {"bm25": (0, -13), "embedding": (-16, 5),
                   "hybrid": (14, -13), "phasec": (10, 6),
                   "random": (0, 6)}
        for arm, points in _series(results, metric).items():
            label, color, marker = ARM_STYLE[arm]
            xs, ys = zip(*points)
            ax.plot(xs, ys, "--", color=color, marker=marker,
                    label=label, linewidth=1.4)
            for x, y in points:
                if y < 0.99:  # 1.000 labels only overlap
                    ax.annotate(f"{y:.3f}", (x, y), fontsize=7.5,
                                textcoords="offset points",
                                xytext=offsets[arm], ha="center")
        ax.set_xticks(range(4))
        ax.set_xticklabels(["40\nsingle-tool", "98\nsingle-tool",
                            "331\nmulti (4.1 gold)",
                            "44,453\nmulti"])
        # categorical x, not to scale (stated in the footnote)
        ax.set_ylim(-0.03, 1.08)
        ax.set_title(title, fontsize=11)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("fraction")
    axes[0].legend(fontsize=8, loc="lower left")
    fig.suptitle("toolshortlist scaling curve: single-tool recall "
                 "saturates, multi-tool completeness collapses",
                 fontsize=12)
    fig.text(0.01, -0.02, FOOTNOTE, fontsize=7.5, ha="left")
    return _save(fig, out_dir, "scaling_curve")


def _by_arm(plt, results, out_dir):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharey=True)
    for ax, scale in zip(axes.flat, results["scales"]):
        arms = [a for a in scale["arms"]
                if a["provenance"] != "unavailable"]
        x = range(len(arms))
        recall = [a["recall_at_10"] or 0 for a in arms]
        complete = [a["completeness_at_20"] or 0 for a in arms]
        ax.bar([i - 0.2 for i in x], recall, width=0.4,
               label="recall@10", color="#0072B2")
        ax.bar([i + 0.2 for i in x], complete, width=0.4,
               label="completeness@20", color="#CC79A7")
        for i, arm in enumerate(arms):
            if arm["completeness_at_20"] is None:
                ax.annotate("C@20 n/a\n(not recorded)",
                            (i + 0.2, 0.03), fontsize=7,
                            ha="center")
            if arm["recall_at_6"] is not None:
                ax.plot([i - 0.2], [arm["recall_at_6"]], "k_",
                        markersize=14)
        ax.set_xticks(list(x))
        ax.set_xticklabels([ARM_STYLE[a["arm"]][0] for a in arms],
                           fontsize=8)
        mean_gold = scale["mean_gold"]
        ax.set_title(f"{scale['pool_tools']:,} tools, "
                     f"{scale['queries']:,} queries, mean gold "
                     f"{mean_gold if mean_gold is not None else 'n/a'}",
                     fontsize=10)
        ax.set_ylim(0, 1.12)
        ax.grid(axis="y", alpha=0.3)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=9, loc="upper center",
               ncol=2, bbox_to_anchor=(0.5, 0.99))
    fig.suptitle("Recall@10 vs completeness@20 by arm "
                 "(black tick = recall@6 where measured)",
                 fontsize=12, y=1.03)
    fig.text(0.01, -0.01, FOOTNOTE, fontsize=7.5, ha="left")
    return _save(fig, out_dir, "recall_completeness_by_arm")


def _tokens_pareto(plt, results, out_dir):
    points = []
    for scale in results["scales"]:
        for arm in scale["arms"]:
            quality = arm["completeness_at_20"]
            kind = "C@20"
            if quality is None:
                quality, kind = arm["completeness_at_10"], "C@10"
            if quality is None or arm["tokens_at_10"] is None:
                continue
            points.append({
                "id": f"{scale['pool_tools']:,}/{arm['arm']}",
                "tokens": arm["tokens_at_10"], "quality": quality,
                "arm": arm["arm"], "kind": kind})
    front = {p["id"] for p in core.pareto_frontier(points)}
    fig, ax = plt.subplots(figsize=(9, 5))
    # Hand-placed offsets: the saturated 40/98 cluster and the
    # 331 cluster would otherwise label over each other.
    label_offsets = {
        "40/bm25": (-64, 6), "40/embedding": (-70, -13),
        "40/hybrid": (8, 7), "98/bm25": (10, -13),
        "98/embedding": (-30, 9), "98/hybrid": (12, 2),
        "331/embedding": (-96, 6), "331/phasec": (8, -13),
        "331/bm25": (-30, -16), "98/random": (8, 6),
        "44,453/embedding": (-24, -18),
        "40/phasec": (8, -14), "98/phasec": (-72, 6),
    }
    saturated = [p for p in points if p["quality"] == 1.0
                 and p["tokens"] < 2300]
    for p in points:
        _label, color, marker = ARM_STYLE[p["arm"]]
        on_front = p["id"] in front
        style = {}
        if marker != "x":  # unfilled marker: edgecolor is ignored
            style = {"edgecolors": "black" if on_front else "none",
                     "linewidths": 1.2}
        ax.scatter(p["tokens"], p["quality"], c=color, marker=marker,
                   s=110 if on_front else 60, zorder=3, **style)
        if p in saturated:
            continue  # one combined label below
        ax.annotate(f"{p['id']} ({p['kind']})",
                    (p["tokens"], p["quality"]), fontsize=7.5,
                    textcoords="offset points",
                    xytext=label_offsets.get(p["id"], (6, 4)))
    if saturated:
        ax.annotate("40/98 bm25+embedding+hybrid\n"
                    "(C@20 = 1.000, saturated)",
                    (2100, 1.0), fontsize=7.5,
                    textcoords="offset points", xytext=(-40, 10))
    ax.set_ylim(-0.06, 1.14)
    ax.set_xscale("log")
    ax.set_xlabel("mean loaded tokens@10 (schema tokens; "
                  "documentation tokens at 44,453)")
    ax.set_ylabel("completeness (C@20, or C@10 at 44,453)")
    ax.set_title("Tokens vs completeness — black outline = Pareto "
                 "frontier\n(across different datasets: frontier is "
                 "descriptive, not a ranking)", fontsize=11)
    ax.grid(alpha=0.3)
    fig.text(0.01, -0.01, FOOTNOTE, fontsize=7.5, ha="left")
    return _save(fig, out_dir, "tokens_pareto")


def _latency(plt, results, out_dir):
    entries = (results["latency"]["newly_run"]
               + [e for e in results["latency"]["recorded"]
                  if e["arm"] in ("bm25_alias", "embedding_bge",
                                  "hybrid", "decompose_hybrid",
                                  "nstree_m3")])
    if not entries:
        return []
    pcts = [("p50_ms", "p50"), ("p95_ms", "p95"),
            ("p99_ms", "p99"), ("p99_9_ms", "p99.9"),
            ("p99_99_ms", "p99.99"), ("max_ms", "max")]
    fig, ax = plt.subplots(figsize=(10, 5))
    for entry in entries:
        xs = [i for i, (key, _) in enumerate(pcts)
              if entry.get(key) is not None]
        ys = [entry[pcts[i][0]] for i in xs]
        recorded = entry["provenance"] == "recorded"
        label = (f"{entry['arm']} @{entry['pool_tools']} "
                 f"({'recorded' if recorded else 'newly run'}, "
                 f"n={entry['n']:,}"
                 + (", p99.99=max" if entry["p99_99_is_max"]
                    else "") + ")")
        ax.plot(xs, ys, "--" if recorded else "-",
                marker="o", label=label, linewidth=1.3)
    ax.set_yscale("log")
    ax.set_xticks(range(len(pcts)))
    ax.set_xticklabels([label for _, label in pcts])
    ax.set_ylabel("latency ms/query (log scale)")
    ax.set_title("Tail latency by arm — lexical arms n>=10,000; "
                 "embedding arms smaller n, labelled", fontsize=11)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7.5, loc="upper left")
    return _save(fig, out_dir, "latency_percentiles")


def generate_plots(results, out_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise SystemExit(
            "matplotlib is required for plots: "
            "pip install -r requirements-benchmark.txt "
            f"(or pass --no-plots). Original error: {exc}")
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for builder in (_scaling_curve, _by_arm, _tokens_pareto,
                    _latency):
        paths.extend(builder(plt, results, out_dir))
        plt.close("all")
    return paths
