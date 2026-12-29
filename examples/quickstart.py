# Copyright 2026 Karan Gehlod / TheProdSDE
# SPDX-License-Identifier: Apache-2.0
"""Offline quickstart: route, expand, abstain. No network, no LLM.

Run from a checkout without installing:
    python3 examples/quickstart.py
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]
                       / "src"))

from toolshortlist import Catalogue, Router  # noqa: E402

TOOLS = [
    {"name": "list_directory", "server": "filesystem",
     "description": "List the contents of a directory on disk.",
     "inputSchema": {"type": "object", "properties": {
         "path": {"type": "string",
                  "description": "Directory path to inspect"}}}},
    {"name": "read_file", "server": "filesystem",
     "description": "Read the full contents of a text file.",
     "inputSchema": {"type": "object", "properties": {
         "path": {"type": "string", "description": "File path"}}}},
    {"name": "create_issue", "server": "github",
     "description": "Create a new issue in a GitHub repository.",
     "inputSchema": {"type": "object", "properties": {
         "repo": {"type": "string", "description": "Repository name"},
         "title": {"type": "string", "description": "Issue title"}}}},
    {"name": "send_message", "server": "slack",
     "description": "Send a message to a Slack channel.",
     "inputSchema": {"type": "object", "properties": {
         "channel": {"type": "string", "description": "Channel name"},
         "text": {"type": "string", "description": "Message text"}}}},
]


def show(label, result):
    print(f"{label}: abstained={result.abstained} "
          f"tokens~{result.estimated_tokens} "
          f"(flat would be ~{result.trace.flat_tokens})")
    for scored in result.tools:
        print(f"  {scored.rank}. {scored.tool.id} "
              f"score={scored.score:.3f}")


def main():
    router = Router(Catalogue.from_mcp(TOOLS))

    first = router.route("list the contents of a directory",
                         top_k=1, token_budget=400)
    show("route", first)

    # Iterative expansion: the agent needs more, per subtask.
    more = router.request_more_tools("read file contents from a path",
                                     loaded=first, top_k=2)
    show("request_more_tools", more)

    # Abstention: nothing plausible -> load nothing, don't guess.
    nothing = router.route("quantum chromodynamics lattice")
    show("abstain", nothing)
    print(f"  reason: {nothing.trace.abstain_reason}")


if __name__ == "__main__":
    main()
