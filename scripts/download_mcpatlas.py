# Copyright 2026 Karan Gehlod / TheProdSDE
# SPDX-License-Identifier: Apache-2.0
"""Download MCP-Atlas at pinned revisions into data/mcpatlas/
(gitignored), verify SHA-256, and write the slim derived task file
that IS vendored (CC BY 4.0, attribution in NOTICE).

Pins: dataset ScaleAI/MCP-Atlas@8c563b5 (parquet SHA-256 verified),
server template scaleapi/mcp-atlas@a0b3c97. Requires optional
pyarrow: pip install -r requirements-mcpatlas.txt
"""
import hashlib
import json
import pathlib
import sys
import urllib.request

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import mcpatlas  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "mcpatlas"
DATASET_REV = "8c563b55d7c967755f474299848049834d624617"
PARQUET_SHA256 = ("2d7bc052f14cbcb3b8294293481053f7111d256f9c9deaa96f3"
                  "ff632d19958d0")
REPO_COMMIT = "a0b3c97962e5b5e5b5dd7c519cdd699e9804ac16"
TEMPLATE_PATH = ("services/agent-environment/src/agent_environment/"
                 "mcp_server_template.json")


def fetch(url, dest):
    print(f"GET {url}")
    urllib.request.urlretrieve(url, dest)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    parquet = OUT / "MCP-Atlas.parquet"
    if not parquet.exists():
        fetch("https://huggingface.co/datasets/ScaleAI/MCP-Atlas/"
              f"resolve/{DATASET_REV}/MCP-Atlas.parquet", parquet)
    digest = hashlib.sha256(parquet.read_bytes()).hexdigest()
    if digest != PARQUET_SHA256:
        raise SystemExit(f"parquet SHA-256 mismatch: {digest}")
    print("parquet SHA-256 verified")

    template = OUT / "mcp_server_template.json"
    if not template.exists():
        fetch("https://raw.githubusercontent.com/scaleapi/mcp-atlas/"
              f"{REPO_COMMIT}/{TEMPLATE_PATH}", template)
    servers = sorted(json.loads(template.read_text(encoding="utf-8"))["mcpServers"])
    print(f"{len(servers)} servers in pinned template")

    import pyarrow.parquet as pq
    rows = pq.read_table(parquet).to_pylist()
    tasks = []
    for r in rows:
        gold = mcpatlas.gold_tools(r["TRAJECTORY"])
        gold_servers = {mcpatlas.server_of(g, servers) for g in gold}
        tasks.append({
            "id": r["TASK"],
            "prompt": r["PROMPT"],
            "gold": gold,
            "enabled": mcpatlas.enabled_tools(r["ENABLED_TOOLS"]),
            "gold_servers": len(gold_servers - {None}),
        })
    tasks.sort(key=lambda t: t["id"])
    derived = {
        "source": "ScaleAI/MCP-Atlas (CC BY 4.0), public split",
        "dataset_revision": DATASET_REV,
        "parquet_sha256": PARQUET_SHA256,
        "repo_commit": REPO_COMMIT,
        "gold": "distinct tools called in reference trajectory "
                "(lower-bound recall; see docs/mcpatlas-phase-b.md)",
        "tasks": tasks,
    }
    dest = ROOT / "data" / "mcpatlas_tasks.json"
    dest.write_text(json.dumps(derived, indent=1))
    gold_all = {g for t in tasks for g in t["gold"]}
    print(f"{len(tasks)} tasks, {len(gold_all)} distinct gold tools "
          f"-> {dest} ({dest.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
