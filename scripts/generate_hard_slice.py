# Copyright 2026 Karan Gehlod / TheProdSDE
# SPDX-License-Identifier: Apache-2.0
"""Deterministic hard query slice generator (docs/hard-slice.md).

Reads only the two catalogues (never existing query splits, so
held-out queries cannot leak into construction) and writes
data/queries_hard_dev.json + data/queries_hard_heldout.json.
Kinds: no_name_word (zero token overlap with tool name and
namespace path, enforced mechanically), synonym_shift,
near_duplicate (real verb+object collisions, context clue decides),
ambiguous_abstain (correct behaviour is abstain/clarify).
"""
import hashlib
import json
import logging
import pathlib
import random
import re
import sys

SEED = 20261221
ROOT = pathlib.Path(__file__).resolve().parents[1]
log = logging.getLogger(__name__)

VERBS = {"list", "get", "create", "update", "delete", "search",
         "archive", "export"}

# Intent phrases that avoid the verb token itself.
VERB_INTENT = {
    "list": "show me every {goal}",
    "get": "pull up the details for the {goal}",
    "create": "set up a brand new {goal}",
    "update": "change the details on the {goal}",
    "delete": "permanently remove the {goal}",
    "search": "find me the {goal}",
    "archive": "put away for safekeeping the {goal}",
    "export": "download a copy of the {goal}",
}
VERB_SYNONYM = {
    "list": "show", "get": "pull up", "create": "add",
    "update": "modify", "delete": "remove", "search": "look up",
    "archive": "put away", "export": "download",
}

# Goal phrases per object: describe the thing without naming it.
# Must share no token with the object name (validated below).
OBJECT_GOAL = {
    "refund": "money-back case for a duplicated card transaction",
    "invoice": "bill a client still owes us for",
    "subscription": "recurring monthly arrangement a customer pays for",
    "coupon": "promo code that knocks money off at checkout",
    "employee": "person on our staff roster",
    "department": "team grouping in the company structure",
    "leave_request": "time-off ask from a staff member",
    "payslip": "monthly wage statement for a staff member",
    "ticket": "customer complaint case in the helpdesk queue",
    "customer": "buyer who has an account with us",
    "help_article": "self-service guide page for common questions",
    "meeting": "call booked with colleagues",
    "reminder": "nudge scheduled for later",
    "room": "bookable space for a group session",
    "availability": "free slots in someone's diary",
    "message": "note sent to a colleague",
    "thread": "chain of replies on one topic",
    "draft": "unfinished note not yet sent",
    "attachment": "file clipped onto a note",
    "channel": "group conversation space for a team",
    "member": "person who belongs to the workspace",
    "document": "written page the team collaborates on",
    "comment": "remark left in the margin",
    "template": "reusable starting layout",
    "spreadsheet": "grid of numbers and formulas",
    "chart": "visual plot of the numbers",
    "account": "company we sell to",
    "lead": "prospect who might buy",
    "deal": "sales opportunity in progress",
    "campaign": "outreach push to prospects",
    "charge": "card transaction taken from a buyer",
    "dispute": "chargeback fight with the card network",
    "payout": "money sent out to a seller",
    "balance": "funds currently sitting in the pot",
    "report": "summary of the numbers for leadership",
    "dashboard": "screen of headline metrics",
    "cohort": "group of users who joined together",
    "segment": "slice of the audience by behaviour",
    "product": "item we sell in the shop",
    "order": "purchase a shopper placed",
    "cart": "basket of items before checkout",
    "discount_code": "voucher shoppers type in for money off",
    "review": "shopper's star rating and opinion",
    "stock_level": "how many units are on the shelf",
    "warehouse": "depot where goods are stored",
    "supplier": "vendor we buy goods from",
    "purchase_order": "formal ask to a vendor for goods",
    "shipment": "parcel on its way to a buyer",
    "carrier": "delivery firm that moves parcels",
    "tracking_event": "scan update on a parcel's journey",
    "return_request": "buyer asking to send goods back",
    "flight_booking": "seat reserved on a plane",
    "hotel_booking": "room reserved for a trip",
    "expense_report": "claim for money spent on work trips",
    "receipt": "proof of purchase slip",
    "patient": "person receiving treatment",
    "appointment": "booked slot with a clinician",
    "prescription": "medicine a clinician ordered",
    "lab_result": "outcome of a blood test",
    "insurance_claim": "ask for the insurer to cover treatment",
    "course": "class learners work through",
    "lesson": "single teaching session in a class",
    "student": "learner enrolled with us",
    "quiz": "short test of knowledge",
    "certificate": "proof a learner finished",
    "candidate": "person applying for a role",
    "job_posting": "advert for an open role",
    "interview": "conversation with an applicant",
    "offer_letter": "written terms for a new hire to sign",
    "api_key": "secret token an integration authenticates with",
    "role": "bundle of permissions for a user",
    "audit_log": "trail of who did what and when",
    "vulnerability": "known weakness an attacker could exploit",
    "incident": "outage the on-call team is handling",
    "alert": "alarm firing from monitoring",
    "pipeline": "automated build-and-ship sequence",
    "deployment": "release pushed to production",
    "repository": "codebase hosted for the team",
    "branch": "line of work diverging from main",
    "virtual_machine": "rented server instance we run workloads on",
    "bucket": "container for blobs and uploads",
    "snapshot": "point-in-time copy of a disk",
    "table": "rows and columns holding our records",
    "backup": "safety copy we can restore from",
    "index": "structure that speeds up lookups",
    "migration": "schema change script",
    "post": "public update on our profile",
    "follower_list": "people who subscribe to our updates",
    "mention": "tag of our handle by someone else",
    "file": "stored item in shared drive",
    "folder": "container that organises stored items",
    "shared_link": "URL anyone can open to view an item",
    "access_request": "ask for permission to open something",
    "ad_campaign": "paid promotion running on a network",
    "audience": "group of people promotions target",
    "landing_page": "promotional destination visitors arrive on",
    "social_post": "update published to followers",
    "data_export": "bulk extract of our numbers",
    "quote": "price estimate sent to a prospect",
    "plan": "tier of service with set limits",
    "tax_rate": "percentage the government takes",
    "event": "happening on the diary",
    "resource": "bookable thing like a projector",
    "contact": "person in the address book",
    "label": "tag used to organise items",
    "filter": "rule that sorts incoming items automatically",
}

# Short object synonyms for synonym_shift (verb+object variant).
OBJECT_SYNONYM = {
    "invoice": "bill", "employee": "staff member",
    "ticket": "complaint case", "refund": "money-back case",
    "meeting": "call", "customer": "buyer", "order": "purchase",
    "product": "item for sale", "candidate": "applicant",
    "patient": "person in treatment", "student": "learner",
    "shipment": "parcel", "warehouse": "depot", "supplier": "vendor",
    "document": "written page", "message": "note",
    "subscription": "recurring arrangement", "coupon": "promo code",
    "dashboard": "metrics screen", "report": "numbers summary",
    "account": "company we sell to", "lead": "prospect",
    "deal": "sales opportunity", "alert": "alarm",
    "incident": "outage", "repository": "codebase",
    "branch": "work line", "backup": "safety copy",
    "table": "database rows", "role": "permission bundle",
    "vulnerability": "security weakness", "course": "class",
    "quiz": "short test", "receipt": "proof of purchase",
    "appointment": "clinician slot", "prescription": "ordered medicine",
    "payout": "seller payment", "charge": "card transaction",
    "folder": "organising container", "label": "organising tag",
    "contact": "address-book person", "comment": "margin remark",
}

# Near-duplicate: expected tool id -> query texts with a context clue.
# Confusables are computed from the real verb+object collision group.
NEAR_DUPLICATE_TEXTS = {
    "email/labels/list_label": [
        "list the labels I use to organise my inbox",
        "show my inbox labels"],
    "shipping/shipments/shipping_list_label": [
        "list the labels for parcels going out today",
        "show shipping labels for today's parcels"],
    "github/labels/list_label": [
        "list the labels in the GitHub repo",
        "show the repository labels on GitHub"],
    "email/labels/create_folder": [
        "create a folder to organise my inbox",
        "make a new inbox folder"],
    "files/storage/files_create_folder": [
        "create a folder in shared drive storage",
        "make a new folder for our stored files"],
    "email/labels/search_folder": [
        "search for a folder in my inbox",
        "find the inbox folder for receipts"],
    "files/storage/files_search_folder": [
        "search for a folder in shared drive",
        "find the storage folder with the contracts"],
    "crm/accounts/crm_delete_contact": [
        "delete the contact for that sales prospect",
        "remove the CRM contact we no longer sell to"],
    "email/contacts/delete_contact": [
        "delete the contact from my address book",
        "remove that person from my email contacts"],
    "crm/accounts/crm_export_contact": [
        "export the contact list for the sales team",
        "download CRM contacts for outreach"],
    "email/contacts/export_contact": [
        "export my address book contacts",
        "download my email contacts"],
    "crm/accounts/crm_get_contact": [
        "get the contact details for that sales prospect",
        "pull up the CRM contact for Acme"],
    "email/contacts/get_contact": [
        "get the contact from my address book",
        "pull up that person's email contact"],
    "chat/messages/chat_list_message": [
        "list the messages in the team chat channel",
        "show recent chat messages from the channel"],
    "email/messages/list_message": [
        "list the messages in my inbox",
        "show recent emails in my inbox"],
    "chat/messages/chat_update_message": [
        "update the message I sent in the team chat",
        "edit my chat message in the channel"],
    "email/messages/update_message": [
        "update the email message in my inbox",
        "edit that inbox message"],
    "chat/channels/chat_list_thread": [
        "list the threads in the team chat channel",
        "show chat threads from today"],
    "email/messages/list_thread": [
        "list the email threads in my inbox",
        "show inbox threads from this week"],
    "docs/documents/update_comment": [
        "update the comment on the document draft",
        "edit my margin comment on the doc"],
    "social/posts/social_update_comment": [
        "update the comment under the public post",
        "edit my comment on the social post"],
    "github/issues/get_label": [
        "get the label used on GitHub issues",
        "pull up the issue label in the repo"],
    "github/labels/get_label": [
        "get the label from the GitHub repo label settings",
        "pull up that repository label definition"],
}

# Ambiguous: (text, object token whose tools are the plausible set).
AMBIGUOUS = [
    ("delete it", None), ("show me the report", "report"),
    ("update the customer record", "customer"),
    ("open the thread", "thread"), ("export the data", None),
    ("archive the old one", None), ("close the ticket", "ticket"),
    ("who owns this account", "account"),
    ("send it to the team", None), ("fix the label", "label"),
    ("list the messages", "message"), ("get the contact", "contact"),
    ("create a folder for that", "folder"),
    ("search for the document", "document"),
    ("update the comment", "comment"),
    ("remove the duplicate", None), ("show the dashboard", "dashboard"),
    ("download the file", "file"), ("check the status", None),
    ("cancel the booking", "booking"), ("approve the request", "request"),
    ("find the event", "event"), ("share it with everyone", None),
    ("move it to the other one", None), ("get the details", None),
    ("list everything from yesterday", None),
    ("update the subscription", "subscription"),
    ("delete the old account", "account"),
    ("export the report", "report"), ("search the folder", "folder"),
    ("create the label", "label"), ("handle that request", "request"),
]


def tokens(text):
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def parse_name(tool):
    parts = tool["name"].split("_")
    if parts[0] in VERBS:
        return parts[0], "_".join(parts[1:])
    if len(parts) > 1 and parts[1] in VERBS:
        return parts[1], "_".join(parts[2:])
    return None, tool["name"]


def _query(qid, text, kind, expected, paths, behaviour, rationale,
           confusable=None):
    return {"id": qid, "text": text, "kind": kind,
            "expected_tools": expected,
            "expected_namespace_paths": paths,
            "expected_behaviour": behaviour,
            "confusable_tools": confusable or [],
            "rationale": rationale}


def _sample_spread(tools, count, rng, per_top_namespace=6):
    """Seeded sample spread across top-level namespaces."""
    shuffled = sorted(tools, key=lambda t: t["id"])
    rng.shuffle(shuffled)
    picked, counts = [], {}
    for tool in shuffled:
        top = tool["namespace_path"].split("/")[0]
        if counts.get(top, 0) >= per_top_namespace:
            continue
        picked.append(tool)
        counts[top] = counts.get(top, 0) + 1
        if len(picked) == count:
            return picked
    raise ValueError(f"only {len(picked)} eligible tools, need {count}")


def build_hard_queries(tools):
    """Build all hard queries (with 'split' field), deterministically."""
    tools = sorted(tools, key=lambda t: t["id"])
    by_id = {t["id"]: t for t in tools}
    rng = random.Random(SEED)
    queries = []
    counter = [0]

    def next_id():
        counter[0] += 1
        return f"hq{counter[0]:04d}"

    synthetic = [t for t in tools if t["source"] == "synthetic"]

    # --- no_name_word -------------------------------------------------
    eligible = []
    for tool in synthetic:
        verb, obj = parse_name(tool)
        if verb and obj in OBJECT_GOAL:
            text = VERB_INTENT[verb].format(goal=OBJECT_GOAL[obj])
            overlap = tokens(text) & (
                tokens(tool["name"].replace("_", " "))
                | tokens(tool["namespace_path"].replace("/", " ")))
            if overlap:
                raise ValueError(
                    f"goal phrase for {tool['id']} leaks {overlap}: {text}")
            eligible.append((tool, text))
    seen_texts = set()
    eligible = [(t, x) for t, x in eligible
                if not (x in seen_texts or seen_texts.add(x))]
    text_by_id = {t["id"]: x for t, x in eligible}
    for tool in _sample_spread([t for t, _ in eligible], 80, rng):
        text = text_by_id[tool["id"]]
        verb, obj = parse_name(tool)
        queries.append(_query(
            next_id(), text, "no_name_word", [tool["id"]],
            [tool["namespace_path"]], "route",
            f"Goal phrasing for {verb}_{obj} with zero token overlap "
            f"with the tool name or namespace path."))

    # --- synonym_shift ------------------------------------------------
    # Exclude objects containing a verb word (follower_list): the
    # retained object would leak a verb token into the query.
    eligible = [t for t in synthetic if parse_name(t)[0]
                and not (tokens(parse_name(t)[1].replace("_", " ")) & VERBS)]
    reserved = {q["text"] for q in queries}
    reserved |= {t for texts in NEAR_DUPLICATE_TEXTS.values() for t in texts}
    reserved |= {text for text, _ in AMBIGUOUS}
    pool = _sample_spread(eligible, 160, rng, per_top_namespace=12)
    picked = []
    for tool in pool:
        verb, obj = parse_name(tool)
        pretty = obj.replace("_", " ")
        variants = [f"{VERB_SYNONYM[verb]} the {pretty}"]
        if obj in OBJECT_SYNONYM:
            variants.insert(0, f"{VERB_SYNONYM[verb]} the "
                               f"{OBJECT_SYNONYM[obj]}")
        if any(v in reserved for v in variants):
            continue
        reserved.update(variants)
        picked.append(tool)
        if len(picked) == 80:
            break
    if len(picked) < 80:
        raise ValueError(f"only {len(picked)} synonym tools available")
    for i, tool in enumerate(picked):
        verb, obj = parse_name(tool)
        pretty = obj.replace("_", " ")
        if i % 2 == 0 and obj in OBJECT_SYNONYM:
            text = f"{VERB_SYNONYM[verb]} the {OBJECT_SYNONYM[obj]}"
            shift = "verb and object shifted"
        else:
            text = f"{VERB_SYNONYM[verb]} the {pretty}"
            shift = "verb shifted, object retained"
        if verb in tokens(text):
            raise ValueError(f"synonym query leaks verb: {text}")
        queries.append(_query(
            next_id(), text, "synonym_shift", [tool["id"]],
            [tool["namespace_path"]], "route",
            f"{shift}: '{VERB_SYNONYM[verb]}' stands in for '{verb}'."))

    # --- near_duplicate ----------------------------------------------
    groups = {}
    for tool in tools:
        verb, obj = parse_name(tool)
        if verb and obj:
            groups.setdefault((verb, obj), []).append(tool)
    for expected_id in sorted(NEAR_DUPLICATE_TEXTS):
        if expected_id not in by_id:
            raise ValueError(f"near-duplicate tool missing: {expected_id}")
        tool = by_id[expected_id]
        verb, obj = parse_name(tool)
        confusable = sorted(t["id"] for t in groups[(verb, obj)]
                            if t["id"] != expected_id)
        if not confusable:
            raise ValueError(f"no confusable sibling for {expected_id}")
        for text in NEAR_DUPLICATE_TEXTS[expected_id]:
            queries.append(_query(
                next_id(), text, "near_duplicate", [expected_id],
                [tool["namespace_path"]], "route",
                f"{verb}_{obj} exists in multiple namespaces; the "
                f"context clue selects {tool['namespace_path']}.",
                confusable=confusable))

    # --- ambiguous_abstain -------------------------------------------
    for text, obj_token in AMBIGUOUS:
        confusable = []
        if obj_token:
            confusable = sorted(
                t["id"] for t in tools
                if obj_token in tokens(t["name"].replace("_", " ")))[:8]
        queries.append(_query(
            next_id(), text, "ambiguous_abstain", [], [],
            "abstain_or_clarify",
            "Underspecified: no namespace, instance, or context clue "
            "distinguishes the plausible tools; routing would be a "
            "guess, so abstain or ask.",
            confusable=confusable))

    # --- stratified deterministic split ------------------------------
    by_kind = {}
    for q in queries:
        by_kind.setdefault(q["kind"], []).append(q)
    for kind, group in by_kind.items():
        ordered = sorted(
            group,
            key=lambda q: hashlib.sha256(
                f"{SEED}:{q['text']}".encode()).hexdigest())
        cut = round(len(ordered) * 0.7)
        for i, q in enumerate(ordered):
            q["split"] = "dev" if i < cut else "heldout"
    texts = [q["text"] for q in queries]
    if len(texts) != len(set(texts)):
        dupes = sorted({t for t in texts if texts.count(t) > 1})
        raise ValueError(f"duplicate hard query texts: {dupes}")
    log.info("hard slice: %d queries, kinds=%s",
             len(queries),
             {k: len(v) for k, v in sorted(by_kind.items())})
    return queries


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    tools = []
    for name in ("synthetic_catalogue.json", "github_mcp_catalogue.json"):
        tools += json.loads((ROOT / "data" / name).read_text(encoding="utf-8"))["tools"]
    queries = build_hard_queries(tools)
    for split, fname in (("dev", "queries_hard_dev.json"),
                         ("heldout", "queries_hard_heldout.json")):
        group = [q for q in queries if q["split"] == split]
        doc = {"split": split, "count": len(group),
               "generated_by": "scripts/generate_hard_slice.py",
               "seed": SEED, "queries": group}
        (ROOT / "data" / fname).write_text(
            json.dumps(doc, indent=1, sort_keys=True) + "\n")
        print(fname, len(group))
    return 0


if __name__ == "__main__":
    sys.exit(main())
