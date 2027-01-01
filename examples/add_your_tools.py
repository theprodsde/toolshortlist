# Copyright 2026 Karan Gehlod / TheProdSDE
# SPDX-License-Identifier: Apache-2.0
"""Add your tools three ways, then route, expand, abstain.

Offline, no LLM, no network. Run from a checkout without
installing:

    python3 examples/add_your_tools.py

Companion to docs/adding-tools.md and docs/how-selection-works.md.
"""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from toolshortlist import Catalogue, Router, Tool  # noqa: E402


def show(label, result):
    print(f"{label}: abstained={result.abstained} "
          f"tokens~{result.estimated_tokens} "
          f"(flat would be ~{result.trace.flat_tokens})")
    for scored in result.tools:
        print(f"  {scored.rank}. {scored.tool.id} "
              f"score={scored.score:.3f} signals={dict(scored.signals)}")
    if result.trace.skipped_over_budget:
        print(f"  skipped over budget: "
              f"{result.trace.skipped_over_budget}")


def from_mcp_servers():
    """Several MCP servers at once: {server: [tools]} mapping.
    The server name namespaces each tool id."""
    return Catalogue.from_mcp({
        "filesystem": [
            {"name": "list_directory",
             "description": "List the contents of a directory on disk.",
             "inputSchema": {"type": "object", "properties": {
                 "path": {"type": "string",
                          "description": "Directory path to inspect"}}}},
            {"name": "read_file",
             "description": "Read the full contents of a text file.",
             "inputSchema": {"type": "object", "properties": {
                 "path": {"type": "string",
                          "description": "File path"}}}},
        ],
        "github": [
            {"name": "create_issue",
             "description": "Create a new issue in a GitHub repository.",
             "inputSchema": {"type": "object", "properties": {
                 "repo": {"type": "string",
                          "description": "Repository name"},
                 "title": {"type": "string",
                           "description": "Issue title"}}}},
        ],
    })


def from_dicts_and_tool_objects():
    """Your own code's tools: Tool objects and plain dicts mixed.
    Aliases/tags are indexed verbatim; entrypoint_kind is explicit
    metadata, never inferred from the name."""
    return Catalogue.from_tools([
        Tool(id="filesystem/list_directory", name="list_directory",
             namespace="filesystem",
             description="List the contents of a directory on disk.",
             input_schema={"type": "object", "properties": {
                 "path": {"type": "string",
                          "description": "Directory path to inspect"}}},
             aliases=("browse folder",), tags=("files",),
             entrypoint_kind="discovery"),
        {"name": "send_message", "namespace": "slack",
         "description": "Send a message to a Slack channel.",
         "parameters": {"type": "object", "properties": {
             "channel": {"type": "string"},
             "text": {"type": "string"}}}},
    ])


def main():
    catalogue = from_mcp_servers()
    print(f"from_mcp: {len(catalogue)} tools, ids={catalogue.ids}")
    router = Router(catalogue)  # BM25+aliases, no LLM, no network

    # Lead with token_budget; top_k is the count safety cap.
    # (top_k=1 here so the expansion below has somewhere to go;
    # with a large budget and top_k=20 this tiny catalogue would
    # load every plausible tool at once.)
    first = router.route("list the contents of a directory",
                         token_budget=1_500, top_k=1)
    show("route", first)

    # Mid-task: next batch for a subtask, loaded ids excluded.
    more = router.request_more_tools("read a text file",
                                     loaded=first, top_k=2,
                                     token_budget=1_500)
    show("request_more_tools", more)

    # Abstention: load nothing, don't guess.
    nothing = router.route("quantum chromodynamics lattice")
    show("abstain", nothing)
    print(f"  reason: {nothing.trace.abstain_reason}")

    # Aliases bridge user vocabulary to tool names.
    own = Router(from_dicts_and_tool_objects())
    show("alias route", own.route("browse folder",
                                  token_budget=1_500))

    # From a JSON file: the repo's real 98-tool GitHub catalogue.
    github = Catalogue.from_json(
        ROOT / "data" / "github_mcp_catalogue.json")
    result = Router(github).route(
        "list open pull requests in a repository",
        token_budget=1_500, top_k=5)
    print(f"from_json: {len(github)} tools, "
          f"flat ~{github.flat_tokens:,} tokens")
    show("github route", result)


if __name__ == "__main__":
    main()
