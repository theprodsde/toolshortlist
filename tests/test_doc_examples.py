# Copyright 2026 Karan Gehlod / TheProdSDE
# SPDX-License-Identifier: Apache-2.0
"""Docs must stay true: python blocks parse, mermaid is safe,
core examples actually run."""
import ast
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
DOCS = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]


def _blocks(text, lang):
    return re.findall(rf"```{lang}\n(.*?)```", text, re.S)


def test_python_blocks_parse():
    for doc in DOCS:
        for block in _blocks(doc.read_text(encoding="utf-8"), "python"):
            ast.parse(block, filename=str(doc))


def test_mermaid_blocks_have_no_literal_backslash_n():
    for doc in DOCS:
        for block in _blocks(doc.read_text(encoding="utf-8"), "mermaid"):
            assert "\\n" not in block, doc


def test_internal_doc_links_resolve():
    for doc in DOCS:
        for target in re.findall(r"\]\(([^)#]+)(?:#[^)]*)?\)",
                                 doc.read_text(encoding="utf-8")):
            if target.startswith(("http://", "https://")):
                continue
            assert (doc.parent / target).exists(), (doc, target)


def test_token_savings_example_runs():
    out = subprocess.run(
        [sys.executable, "examples/token_savings.py"],
        cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    assert "fewer schema tokens" in out.stdout
