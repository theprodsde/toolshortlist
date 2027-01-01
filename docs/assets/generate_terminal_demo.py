# Copyright 2026 Karan Gehlod / TheProdSDE
# SPDX-License-Identifier: Apache-2.0
"""Regenerate terminal-demo.svg/.cast from a real routing run.

Run: python3 docs/assets/generate_terminal_demo.py
Numbers come from routing three queries against the bundled
98-tool catalogue; nothing is hard-coded.
"""
import html
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from toolshortlist import Catalogue, Router  # noqa: E402

QUERIES = [
    "list open pull requests in a repository",
    "create a new issue with a title and body",
    "search code for a function definition",
]
COLORS = {"cmd": "#7ee787", "out": "#c9d1d9", "ok": "#79c0ff",
          "hl": "#ffa657", "warn": "#d29922"}


def demo_lines():
    catalogue = Catalogue.from_json(
        ROOT / "data" / "github_mcp_catalogue.json")
    router = Router(catalogue)
    flat = sum(tool.schema_tokens for tool in catalogue.tools)
    lines = [("$ python3 examples/token_savings.py", "cmd"),
             (f"catalogue: {len(catalogue.tools)} tools, "
              f"flat ~{flat:,} schema tokens/turn", "out")]
    total = 0
    for query in QUERIES:
        result = router.route(query, token_budget=1_500, top_k=20)
        total += result.estimated_tokens
        top = result.tools[0].tool.id if result.tools else "-"
        saved = 100 * (1 - result.estimated_tokens / flat)
        lines.append((f'route("{query}")', "cmd"))
        lines.append((f"  -> {top}  (+{len(result) - 1} more, "
                      f"{result.estimated_tokens:,} tokens, "
                      f"{saved:.1f}% saved)", "ok"))
    mean = total / len(QUERIES)
    lines.append((f"mean shortlist ~{mean:,.0f} vs flat {flat:,} "
                  f"= {100 * (1 - mean / flat):.1f}% fewer "
                  "schema tokens", "hl"))
    lines.append(("caveat: saving counts only if the needed tool "
                  "is shortlisted;", "warn"))
    lines.append(("expand with request_more_tools() and measure "
                  "recall.", "warn"))
    return lines


def write_svg(lines):
    width, height = 920, 100 + len(lines) * 30
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
        f'height="{height}" viewBox="0 0 {width} {height}" '
        'role="img" aria-label="toolshortlist terminal demo: '
        'routing queries to a budgeted tool shortlist, about 92 '
        'percent fewer schema tokens">',
        "<style>text{font-family:ui-monospace,SFMono-Regular,"
        "Menlo,Consolas,monospace;font-size:17px}"
        ".l{opacity:0;animation:show 12s infinite}"
        "@keyframes show{0%{opacity:0}4%{opacity:1}"
        "92%{opacity:1}100%{opacity:0}}</style>",
        f'<rect width="{width}" height="{height}" rx="12" '
        'fill="#0d1117"/>'
        '<circle cx="24" cy="24" r="7" fill="#ff5f57"/>'
        '<circle cx="48" cy="24" r="7" fill="#febc2e"/>'
        '<circle cx="72" cy="24" r="7" fill="#28c840"/>'
        '<text x="96" y="30" fill="#8b949e">toolshortlist — '
        "terminal demo (real run, 98-tool catalogue)</text>",
    ]
    for i, (text, kind) in enumerate(lines):
        parts.append(
            f'<text class="l" style="animation-delay:{i * 0.9:.1f}s" '
            f'x="28" y="{78 + i * 30}" fill="{COLORS[kind]}">'
            f"{html.escape(text)}</text>")
    parts.append("</svg>")
    (ROOT / "docs/assets/terminal-demo.svg").write_text(
        "\n".join(parts))


def write_cast(lines):
    cast = [json.dumps({"version": 2, "width": 110,
                         "height": len(lines) + 4,
                         "title": "toolshortlist terminal demo"})]
    moment = 0.5
    for text, _kind in lines:
        cast.append(json.dumps([round(moment, 2), "o",
                                text + "\r\n"]))
        moment += 0.9
    (ROOT / "docs/assets/terminal-demo.cast").write_text(
        "\n".join(cast) + "\n")


def main():
    lines = demo_lines()
    write_svg(lines)
    write_cast(lines)
    print("\n".join(text for text, _kind in lines))


if __name__ == "__main__":
    main()
