# Copyright 2026 Karan Gehlod / TheProdSDE
# SPDX-License-Identifier: Apache-2.0
"""Deterministic Phase 1 dataset generator for toolshortlist.

Synthetic catalogue: seeded templates modelled on real SaaS/API tool
surfaces, clearly labelled synthetic. GitHub slice: parsed from the
official github/github-mcp-server README automated-tools section
(pass --github-readme PATH --github-commit SHA). Token accounting:
schema_tokens = ceil(len(utf8(json(name+description+input_schema)))/4),
a documented estimator applied identically to both catalogues; it is
NOT a model tokenizer count (see docs/dataset.md).
"""
import argparse
import hashlib
import json
import math
import pathlib
import random
import re
import sys

SEED = 20261220
ROOT = pathlib.Path(__file__).resolve().parents[1]

# namespace -> {subnamespace: [objects]} ; verbs shared with per-ns extras
CATALOGUE_SPEC = {
 "email": {"messages": ["message", "thread", "draft", "attachment"], "labels": ["label", "filter", "folder"], "contacts": ["contact", "distribution_list"]},
 "calendar": {"events": ["event", "meeting", "reminder"], "rooms": ["room", "resource"], "schedules": ["availability", "working_hours"]},
 "chat": {"channels": ["channel", "thread", "reaction"], "messages": ["message", "pinned_message"], "members": ["member", "user_group"]},
 "files": {"storage": ["file", "folder", "shared_link"], "versions": ["file_version", "trash_item"], "permissions": ["sharing_permission", "access_request"]},
 "docs": {"documents": ["document", "comment", "suggestion"], "templates": ["template", "snippet"], "exports": ["export_job", "pdf_render"]},
 "sheets": {"workbooks": ["spreadsheet", "sheet", "named_range"], "cells": ["cell_range", "formula", "chart"], "imports": ["import_job", "csv_upload"]},
 "crm": {"accounts": ["account", "contact", "lead"], "pipeline": ["deal", "pipeline_stage", "activity"], "campaigns": ["campaign", "sequence"]},
 "payments": {"charges": ["charge", "refund", "dispute"], "methods": ["payment_method", "bank_account"], "payouts": ["payout", "balance"]},
 "billing": {"invoices": ["invoice", "credit_note", "quote"], "subscriptions": ["subscription", "plan", "coupon"], "tax": ["tax_rate", "tax_report"]},
 "support": {"tickets": ["ticket", "ticket_comment", "sla_policy"], "knowledge": ["help_article", "macro"], "customers": ["customer", "satisfaction_survey"]},
 "analytics": {"reports": ["report", "dashboard", "funnel"], "events": ["event_stream", "cohort", "segment"], "exports": ["data_export", "scheduled_report"]},
 "marketing": {"ads": ["ad_campaign", "ad_set", "audience"], "content": ["landing_page", "social_post"], "seo": ["keyword_report", "backlink"]},
 "hr": {"people": ["employee", "department", "org_chart"], "leave": ["leave_request", "holiday_calendar"], "payroll": ["payslip", "payroll_run"]},
 "recruiting": {"jobs": ["job_posting", "candidate", "application"], "interviews": ["interview", "scorecard", "offer_letter"], "sourcing": ["talent_pool", "referral"]},
 "devops": {"pipelines": ["pipeline", "deployment", "build_artifact"], "incidents": ["incident", "alert", "oncall_schedule"], "repos": ["repository", "pull_request", "branch"]},
 "cloud": {"compute": ["virtual_machine", "container_cluster", "function"], "network": ["load_balancer", "dns_record", "firewall_rule"], "storage": ["bucket", "volume", "snapshot"]},
 "database": {"tables": ["table", "index", "migration"], "queries": ["saved_query", "query_plan"], "backups": ["backup", "replica"]},
 "security": {"access": ["api_key", "role", "access_policy"], "audit": ["audit_log", "login_attempt"], "vulnerabilities": ["vulnerability", "scan_report"]},
 "ecommerce": {"catalog": ["product", "variant", "collection"], "orders": ["order", "cart", "discount_code"], "customers": ["customer_account", "review"]},
 "inventory": {"stock": ["stock_level", "warehouse", "transfer"], "suppliers": ["supplier", "purchase_order"], "counts": ["stock_count", "adjustment"]},
 "shipping": {"shipments": ["shipment", "label", "tracking_event"], "carriers": ["carrier", "rate_quote"], "returns": ["return_request", "return_label"]},
 "travel": {"bookings": ["flight_booking", "hotel_booking", "itinerary"], "expenses": ["expense_report", "receipt"], "policies": ["travel_policy", "approval"]},
 "health": {"patients": ["patient", "appointment", "prescription"], "records": ["medical_record", "lab_result"], "billing": ["insurance_claim", "copay"]},
 "education": {"courses": ["course", "lesson", "assignment"], "students": ["student", "enrollment", "grade"], "exams": ["quiz", "certificate"]},
 "social": {"posts": ["post", "story", "comment"], "audience": ["follower_list", "mention"], "insights": ["engagement_report", "hashtag_report"]},
}
VERBS = ["list", "get", "create", "update", "delete", "search", "archive", "export"]
VERB_PHRASE = {"list": "List", "get": "Get details of a", "create": "Create a new",
               "update": "Update an existing", "delete": "Delete a", "search": "Search for",
               "archive": "Archive a", "export": "Export"}
PARAMS = {
 "list": [("limit", "integer", "Maximum items to return"), ("cursor", "string", "Pagination cursor")],
 "get": [("id", "string", "Unique identifier")],
 "create": [("name", "string", "Display name"), ("metadata", "object", "Arbitrary key-value metadata")],
 "update": [("id", "string", "Unique identifier"), ("patch", "object", "Fields to change")],
 "delete": [("id", "string", "Unique identifier"), ("confirm", "boolean", "Must be true to confirm deletion")],
 "search": [("query", "string", "Free-text search query"), ("limit", "integer", "Maximum items to return")],
 "archive": [("id", "string", "Unique identifier")],
 "export": [("format", "string", "Export format: csv or json"), ("since", "string", "ISO-8601 start time")],
}

def schema_tokens(name, description, schema):
    payload = json.dumps({"name": name, "description": description, "input_schema": schema},
                         sort_keys=True, separators=(",", ":"))
    return math.ceil(len(payload.encode()) / 4)

def synthetic_tools():
    rng = random.Random(SEED)
    tools = []
    for ns, subs in CATALOGUE_SPEC.items():
        for sub, objects in subs.items():
            for obj in objects:
                verbs = VERBS if rng.random() < 0.72 else rng.sample(VERBS, 6)
                for verb in verbs:
                    name = f"{verb}_{obj}" if ns not in ("devops",) or obj != "pull_request" else f"{verb}_repo_pull_request"
                    # namespace-prefix duplicates across namespaces to keep names unique,
                    # mirroring real servers that prefix by product area
                    if any(t["name"] == name for t in tools):
                        name = f"{ns}_{name}"
                    pretty = obj.replace("_", " ")
                    desc = (f"{VERB_PHRASE[verb]} {pretty} in the {ns} {sub.replace('_',' ')} "
                            f"area. Synthetic tool modelled on real {ns} APIs.")
                    props = {p: {"type": t, "description": d} for p, t, d in PARAMS[verb]}
                    if verb in ("create", "update") and rng.random() < 0.5:
                        props["tags"] = {"type": "array", "items": {"type": "string"},
                                         "description": "Tags to attach"}
                    schema = {"type": "object", "properties": props,
                              "required": [PARAMS[verb][0][0]]}
                    tools.append({
                        "id": f"{ns}/{sub}/{name}",
                        "name": name, "namespace_path": f"{ns}/{sub}",
                        "tags": sorted({ns, sub, verb, obj, pretty.split()[0]}),
                        "description": desc, "input_schema": schema,
                        "schema_tokens": schema_tokens(name, desc, schema),
                        "source": "synthetic"})
    by_ns = {}
    for t in tools:
        by_ns.setdefault(t["namespace_path"].split("/")[0], []).append(t)
    capped = []
    for ns in sorted(by_ns):
        group = by_ns[ns]
        step = len(group) / 20
        capped.extend(group[int(i * step)] for i in range(20))
    return capped

def github_tools(readme_path, commit):
    text = pathlib.Path(readme_path).read_text(encoding="utf-8")
    section = text.split("<!-- START AUTOMATED TOOLS -->")[1].split("<!-- END AUTOMATED TOOLS -->")[0]
    toolset = None
    tools, current = [], None
    for line in section.splitlines():
        m = re.search(r"</picture>\s*([^<]+)</summary>", line)
        if m:
            toolset = m.group(1).strip().lower().replace(" ", "_")
            continue
        m = re.match(r"- \*\*([a-z0-9_]+)\*\* - (.+)$", line)
        if m and toolset:
            current = {"name": m.group(1), "description": m.group(2).strip(),
                       "namespace_path": f"github/{toolset}", "_params": []}
            tools.append(current)
            continue
        m = re.match(r"\s+- `([a-z0-9_]+)`: (.+)$", line)
        if m and current is not None:
            current["_params"].append((m.group(1), m.group(2).strip()))
    out = []
    for t in tools:
        props, required = {}, []
        for pname, pdesc in t.pop("_params"):
            props[pname] = {"type": "string", "description": pdesc[:200]}
            if "required" in pdesc.lower():
                required.append(pname)
        schema = {"type": "object", "properties": props, "required": required}
        toolset = t["namespace_path"].split("/")[1]
        out.append({"id": f"{t['namespace_path']}/{t['name']}", **t, "tags": sorted({"github", toolset, t["name"].split("_")[0]}),
                    "input_schema": schema,
                    "schema_tokens": schema_tokens(t["name"], t["description"], schema),
                    "source": "github-mcp-server"})
    return out

PARAPHRASE = [
    "can you {phrase} for me", "I need to {phrase}", "please {phrase}",
    "help me {phrase}", "is there a way to {phrase}",
]
NO_TOOL = [
    "what is the capital of France?", "write a haiku about autumn leaves",
    "explain recursion like I am five", "what time is it in Tokyo right now?",
    "translate 'thank you' into Japanese", "who won the football match yesterday?",
    "give me a recipe for banana bread", "what is 17 percent of 240?",
    "summarise the plot of Hamlet", "how do I tie shoelaces?",
    "what is the weather like on Mars?", "tell me a joke about programmers",
    "how many moons does Jupiter have?", "what year did humans land on the moon?",
    "convert 5 miles to kilometres", "what is the square root of 144?",
    "who painted the Mona Lisa?", "how do I make a cup of tea?",
    "what does DNA stand for?", "name three primary colours",
]

def phrase_for(tool):
    name = tool["name"]
    for v in VERBS + ["merge", "fork", "star", "assign", "request"]:
        if name.startswith(v + "_"):
            return f"{v} the {name[len(v)+1:].replace('_', ' ')}"
    return f"use {name.replace('_', ' ')}"

def build_queries(syn, gh):
    rng = random.Random(SEED + 1)
    queries, n = [], 0
    def add(text, expected, kind, paths):
        nonlocal n
        n += 1
        queries.append({"id": f"q{n:04d}", "text": text, "expected_tools": expected,
                        "expected_namespace_paths": paths, "kind": kind})
    # direct: one per synthetic tool sampled + all github tools
    for t in rng.sample(syn, 320):
        add(f"{phrase_for(t)} in {t['namespace_path'].split('/')[0]}",
            [t["id"]], "direct", [t["namespace_path"]])
    for t in gh:
        add(phrase_for(t) + " on GitHub", [t["id"]], "direct", [t["namespace_path"]])
    # paraphrase adversarial: no namespace name, indirect wording
    for t in rng.sample(syn, 160):
        add(rng.choice(PARAPHRASE).format(phrase=phrase_for(t)),
            [t["id"]], "paraphrase", [t["namespace_path"]])
    for t in rng.sample(gh, 40):
        add(rng.choice(PARAPHRASE).format(phrase=phrase_for(t)),
            [t["id"]], "paraphrase", [t["namespace_path"]])
    # multi-namespace: pairs from different top namespaces
    made = 0
    while made < 60:
        a, b = rng.sample(syn, 2)
        if a["namespace_path"].split("/")[0] == b["namespace_path"].split("/")[0]:
            continue
        made += 1
        add(f"{phrase_for(a)} and then {phrase_for(b)}",
            [a["id"], b["id"]], "multi_namespace",
            [a["namespace_path"], b["namespace_path"]])
    for text in NO_TOOL:
        add(text, [], "no_tool", [])
    rng.shuffle(queries)
    cut = int(len(queries) * 0.7)
    return queries[:cut], queries[cut:]

def catalogue_doc(tools, **meta):
    return {**meta, "tool_count": len(tools),
            "flat_schema_tokens": sum(t["schema_tokens"] for t in tools),
            "token_method": "ceil(utf8_bytes(json(name+description+input_schema))/4) estimator",
            "tools": tools}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--github-readme", required=True)
    ap.add_argument("--github-commit", required=True)
    ap.add_argument("--captured-at", default="2026-12-20")
    args = ap.parse_args()
    syn, gh = synthetic_tools(), github_tools(args.github_readme, args.github_commit)
    dev, held = build_queries(syn, gh)
    data = ROOT / "data"
    data.mkdir(exist_ok=True)
    docs = {
        "synthetic_catalogue.json": catalogue_doc(syn, source="synthetic",
            seed=SEED, generated_by="scripts/generate_dataset.py",
            note="Synthetic tools modelled on real SaaS/API surfaces; not a real product."),
        "github_mcp_catalogue.json": catalogue_doc(gh, source="github/github-mcp-server",
            source_commit=args.github_commit, captured_at=args.captured_at,
            licence="MIT (GitHub) — tool names/descriptions/params captured from public README",
            note="Schema reconstructed from README parameter lists; token counts are estimates."),
        "queries_dev.json": {"split": "dev", "count": len(dev), "queries": dev},
        "queries_heldout.json": {"split": "heldout", "count": len(held), "queries": held},
    }
    for fname, doc in docs.items():
        (data / fname).write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
        print(fname, doc.get("tool_count", doc.get("count")),
              doc.get("flat_schema_tokens", ""))
    digest = hashlib.sha256((data / "synthetic_catalogue.json").read_bytes()).hexdigest()
    print("synthetic sha256", digest)
    return 0

if __name__ == "__main__":
    sys.exit(main())
