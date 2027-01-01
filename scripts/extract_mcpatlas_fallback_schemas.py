# Copyright 2026 Karan Gehlod / TheProdSDE
# SPDX-License-Identifier: Apache-2.0
"""Reconstruct schemas for the 4 MCP-Atlas servers that cannot answer
tools/list in this environment, by parsing their pinned source text.
Nothing from these packages is executed.

Why each failed harvest (2026-12-22):
- github, weather: git-based npx specs; npm Arborist bug
  ("GitFetcher requires an Arborist constructor").
- mongodb: server connects to MongoDB at startup; no instance here.
- slack: Go binary validates workspace tokens at startup.

Sources (pinned, text only):
- github: geobio/smitheryai-mcp-servers-github@6836843 src/tools/*.ts
- weather: geobio/smitheryai-mcp-servers-weather@3474c78 src/index.ts
- mongodb: npm mongodb-mcp-server@0.2.0 tarball src/tools/**/*.ts
- slack: npm slack-mcp-server@1.1.23 tarball README.md

Names/descriptions/parameter names are exact from source; inputSchema
JSON is reconstructed from zod/README declarations, so schema-token
counts for these 4 servers are approximate. Reconstructed tools carry
"_reconstructed": true in the snapshot and are declared in results.
"""
import io
import json
import pathlib
import re
import tarfile
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "mcpatlas"

GITHUB_REPO = "geobio/smitheryai-mcp-servers-github"
GITHUB_SHA = "68368436034fb0003a6d8ed91afc9d0a64142b84"
WEATHER_REPO = "geobio/smitheryai-mcp-servers-weather"
WEATHER_SHA = "3474c7841d00f5f40c087c5d2188a5c0f41bd134"


def fetch_text(url):
    req = urllib.request.Request(
        url, headers={"User-Agent": "toolshortlist"})
    return urllib.request.urlopen(req, timeout=30).read().decode()


def github_files(repo, sha, paths):
    # Raw file fetch (no API: unauthenticated API rate-limits).
    return {p: fetch_text(
        f"https://raw.githubusercontent.com/{repo}/{sha}/{p}")
        for p in paths}


def _balanced(text, start):
    """Substring from the '{' at start to its matching '}'."""
    depth, i, quote = 0, start, None
    while i < len(text):
        ch = text[i]
        if quote:
            if ch == "\\":
                i += 1
            elif ch == quote:
                quote = None
        elif ch in "\"'`":
            quote = ch
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
        i += 1
    raise ValueError("unbalanced braces")


def _string_literal(text, start):
    quote = text[start]
    i = start + 1
    while i < len(text):
        if text[i] == "\\":
            i += 1
        elif text[i] == quote:
            inner = text[start + 1:i]
            inner = inner.replace("\\n", " ").replace("\\\"", '"') \
                .replace("\\'", "'")
            return inner, i + 1
        i += 1
    raise ValueError("unterminated string")


def parse_zod_params(block):
    """{param: z.type()...describe("...")} -> JSON-schema properties."""
    props, required = {}, []
    for m in re.finditer(r"(?m)^\s*([A-Za-z_][\w-]*)\s*:\s*z\s*\.", block):
        name = m.group(1)
        rest = block[m.end():]
        nxt = re.search(r"(?m)^\s*[A-Za-z_][\w-]*\s*:\s*z\s*\.", rest)
        seg = rest[:nxt.start()] if nxt else rest
        type_m = re.match(r"\s*(\w+)", seg)
        ztype = type_m.group(1) if type_m else "string"
        jtype = {"string": "string", "number": "number",
                 "boolean": "boolean", "array": "array",
                 "object": "object", "enum": "string"}.get(
                     ztype, "string")
        prop = {"type": jtype}
        desc_m = re.search(r"\.describe\(\s*([\"'])", seg)
        if desc_m:
            try:
                desc, _ = _string_literal(seg, desc_m.end() - 1)
                prop["description"] = desc
            except (ValueError, json.JSONDecodeError):
                pass
        props[name] = prop
        if ".optional()" not in seg and ".default(" not in seg:
            required.append(name)
    return props, required


def parse_server_tool_ts(files):
    tools = []
    for path, text in sorted(files.items()):
        for m in re.finditer(r"server\.tool\(\s*([\"'])", text):
            name, pos = _string_literal(text, m.end() - 1)
            desc_m = re.search(r"\s*,\s*([\"'])", text[pos:])
            if not desc_m:
                continue
            desc, pos2 = _string_literal(
                text, pos + desc_m.end() - 1)
            brace = text.find("{", pos + pos2)
            block = _balanced(text, brace)
            props, required = parse_zod_params(block)
            tools.append({
                "name": name, "description": desc,
                "inputSchema": {"type": "object",
                                "properties": props,
                                "required": required},
                "_reconstructed": True,
            })
    return tools


def npm_tarball_files(package, version, suffixes):
    meta = json.loads(fetch_text(
        f"https://registry.npmjs.org/{package}/{version}"))
    data = urllib.request.urlopen(
        meta["dist"]["tarball"], timeout=60).read()
    files = {}
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        for member in tar.getmembers():
            if member.isfile() and member.name.endswith(suffixes):
                files[member.name] = tar.extractfile(
                    member).read().decode(errors="replace")
    return files


def parse_mongodb(files):
    # Shared arg descriptions, e.g. DbOperationArgs.database.
    shared = {}
    for text in files.values():
        for m in re.finditer(
                r"(?m)^\s{4}(\w+):\s*z\.", text):
            seg = text[m.end():m.end() + 400]
            desc_m = re.search(r"\.describe\(\s*([\"'])", seg)
            if desc_m:
                try:
                    desc, _ = _string_literal(seg, desc_m.end() - 1)
                    shared.setdefault(m.group(1), desc)
                except (ValueError, json.JSONDecodeError):
                    pass
    tools = []
    for path, text in sorted(files.items()):
        name_m = re.search(r'public name = "([^"]+)"', text)
        desc_m = re.search(r'protected description =\s*"([^"]+)"',
                           text)
        if not name_m or not desc_m:
            continue
        props, required = {}, []
        shape_m = re.search(r"argsShape = \{", text)
        if shape_m:
            try:
                block = _balanced(text, shape_m.end() - 1)
            except ValueError:
                block = text[shape_m.end():shape_m.end() + 2000]
            for key in re.findall(r"(?m)^\s*(\w+):", block):
                props[key] = {"type": "string"}
                if key in shared:
                    props[key]["description"] = shared[key]
                required.append(key)
        tools.append({
            "name": name_m.group(1), "description": desc_m.group(1),
            "inputSchema": {"type": "object", "properties": props,
                            "required": required},
            "_reconstructed": True,
        })
    return tools


def parse_slack_readme(text):
    tools = []
    sections = re.split(r"(?m)^### \d+\. ", text)
    for section in sections[1:]:
        head = re.match(r"([\w-]+):?\s*\n([^\n]+)", section)
        if not head:
            continue
        name, desc = head.group(1), head.group(2).strip()
        if name.startswith("slack://"):
            continue
        props, required = {}, []
        for pm in re.finditer(
                r"(?m)^\s*- `([\w-]+)` \((\w+)([^)]*)\):\s*(.+)$",
                section):
            pname, ptype, flags, pdesc = pm.groups()
            props[pname] = {
                "type": "number" if ptype == "number" else "string",
                "description": pdesc.strip()}
            if "required" in flags:
                required.append(pname)
        tools.append({
            "name": name, "description": desc,
            "inputSchema": {"type": "object", "properties": props,
                            "required": required},
            "_reconstructed": True,
        })
    return tools


def main():
    dest = OUT / "schemas.json"
    results = json.loads(dest.read_text(encoding="utf-8")) if dest.exists() else {}
    extracted = {
        "github": parse_server_tool_ts(
            github_files(GITHUB_REPO, GITHUB_SHA, [
                "src/tools/issues.ts", "src/tools/pullrequests.ts",
                "src/tools/repositories.ts", "src/tools/search.ts"])),
        "weather": parse_server_tool_ts(
            github_files(WEATHER_REPO, WEATHER_SHA, ["src/index.ts"])),
        "mongodb": parse_mongodb(npm_tarball_files(
            "mongodb-mcp-server", "0.2.0", (".ts",))),
        "slack": parse_slack_readme(npm_tarball_files(
            "slack-mcp-server", "1.1.23", ("README.md",))[
                "package/README.md"]),
    }
    for server, tools in extracted.items():
        if not tools:
            raise SystemExit(f"{server}: extraction found no tools")
        results[server] = tools
        print(f"{server}: {len(tools)} reconstructed tools "
              f"{sorted(t['name'] for t in tools)}")
    dest.write_text(json.dumps(results, sort_keys=True))
    total = sum(len(v) for v in results.values())
    print(f"snapshot now {total} tools / {len(results)} servers")


if __name__ == "__main__":
    main()
