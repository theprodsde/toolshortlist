# Copyright 2026 Karan Gehlod / TheProdSDE
# SPDX-License-Identifier: Apache-2.0
"""Harvest tool schemas from the 36 pinned MCP-Atlas servers.

Runs each server from data/mcpatlas/mcp_server_template.json (pinned
package versions, scaleapi/mcp-atlas@a0b3c97) over stdio and calls
MCP tools/list with dummy credentials. Nothing is executed against
real services. Snapshot lands in gitignored data/mcpatlas/schemas.json
(schemas are third-party works, not vendored); its SHA-256 and the
tool-name list are published in data/mcpatlas_baselines.json.

Declared deviations from the template: uvx servers get
--with "mcp<2" (mcp 2.x breaks the pinned servers' imports; server
versions unchanged), /data paths redirect to data/mcpatlas/sandbox,
${VAR} env/args get dummy values, proxy/CA env passes through so
package registries are reachable. Server processes get no real
credentials: environment is built from scratch.

Requires node/npx and uv (pip install uv) on PATH.
"""
import hashlib
import json
import os
import pathlib
import subprocess
import sys
import threading
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "mcpatlas"
TIMEOUT = 240


def harvest(name, cmd, args, env_extra):
    env = {k: os.environ[k] for k in os.environ
           if "proxy" in k.lower() or k in (
               "SSL_CERT_FILE", "NODE_EXTRA_CA_CERTS",
               "NODE_USE_ENV_PROXY")}
    sandbox = OUT / "sandbox"
    env.update({
        "PATH": os.environ["PATH"],
        "HOME": str(sandbox / "home"),
        "npm_config_cache": str(sandbox / "npm-cache"),
        "UV_CACHE_DIR": str(sandbox / "uv-cache"),
    })
    env.update(env_extra)
    (sandbox / "home").mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(
        [cmd] + args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, text=True, env=env, cwd=sandbox)
    lines = []
    threading.Thread(
        target=lambda: lines.extend(proc.stdout), daemon=True).start()

    def send(obj):
        proc.stdin.write(json.dumps(obj) + "\n")
        proc.stdin.flush()

    try:
        send({"jsonrpc": "2.0", "id": 1, "method": "initialize",
              "params": {"protocolVersion": "2024-11-05",
                         "capabilities": {},
                         "clientInfo": {"name": "toolshortlist-harvest",
                                        "version": "0.1"}}})
        time.sleep(2)
        send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        send({"jsonrpc": "2.0", "id": 2, "method": "tools/list",
              "params": {}})
        deadline = time.time() + TIMEOUT
        while time.time() < deadline:
            for line in list(lines):
                try:
                    obj = json.loads(line)
                except ValueError:
                    continue
                if obj.get("id") == 2:
                    proc.kill()
                    return (obj.get("result") or {}).get("tools")
            if proc.poll() is not None:
                break
            time.sleep(0.5)
        err = proc.stderr.read() if proc.poll() is not None else ""
        proc.kill()
        raise RuntimeError(f"{name}: no tools/list response; "
                           f"stderr tail: {err[-500:]}")
    except BrokenPipeError as exc:
        proc.kill()
        raise RuntimeError(f"{name}: server exited early") from exc


def server_command(name, cfg):
    sandbox = str(OUT / "sandbox")
    env = {}
    for k, v in cfg.get("env", {}).items():
        env[k] = ("dummy-harvest-value" if "${" in v
                  else v.replace("/data", sandbox))
    args = []
    for a in cfg["args"]:
        a = a.replace("/data", sandbox)
        if "${" in a:
            a = ("mongodb://localhost:27017"
                 if a.startswith("${MONGODB") else "dummy")
        args.append(a)
    cmd = cfg["command"]
    if cmd == "uvx":
        args = ["--with", "mcp<2"] + args
    if cmd == "npx" and "-y" not in args:
        args = ["-y"] + args
    return cmd, args, env


def main():
    template = OUT / "mcp_server_template.json"
    if not template.exists():
        raise SystemExit("run scripts/download_mcpatlas.py first")
    servers = json.loads(template.read_text(encoding="utf-8"))["mcpServers"]
    dest = OUT / "schemas.json"
    results = json.loads(dest.read_text(encoding="utf-8")) if dest.exists() else {}
    failures = {}
    for name, cfg in servers.items():
        if results.get(name):
            print(f"{name}: cached {len(results[name])} tools")
            continue
        cmd, args, env = server_command(name, cfg)
        try:
            tools = harvest(name, cmd, args, env)
        except RuntimeError as exc:
            failures[name] = str(exc)
            print(f"{name}: FAILED {exc}")
            continue
        if not tools:
            failures[name] = "empty tools/list"
            print(f"{name}: FAILED empty tools/list")
            continue
        results[name] = tools
        dest.write_text(json.dumps(results, sort_keys=True))
        print(f"{name}: {len(tools)} tools")
    total = sum(len(v) for v in results.values())
    digest = hashlib.sha256(dest.read_bytes()).hexdigest()
    print(f"harvested {total} tools from {len(results)}/"
          f"{len(servers)} servers; snapshot sha256 {digest}")
    if failures:
        print("failures:", json.dumps(failures, indent=1))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
