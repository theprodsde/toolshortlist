# Adding your tools

toolshortlist is a library, not a registry service: you hand it the
tools your agent already has, it builds an immutable `Catalogue`,
and a `Router` shortlists from that catalogue per query. There is
no server to register tools with and no `add()` method — to change
the tool set you build a new catalogue and router (see
[Adding a tool later](#adding-a-tool-later)).

Three constructors cover the shapes tools actually arrive in.
Every Python block on this page runs as-is against the package.

## 1. From MCP `tools/list` output — `Catalogue.from_mcp`

The common case: each MCP server returns a list of
`{name, description, inputSchema}` dicts. Pass the list, a
`{"tools": [...]}` response, or a `{server: [tools]}` mapping when
you have several servers. The server/namespace becomes part of the
tool id (`filesystem/list_directory`), which is what keeps
same-named tools from different servers distinct.

```python
from toolshortlist import Catalogue, Router

catalogue = Catalogue.from_mcp({
    "filesystem": [
        {"name": "list_directory",
         "description": "List the contents of a directory on disk.",
         "inputSchema": {"type": "object", "properties": {
             "path": {"type": "string",
                      "description": "Directory path to inspect"}}}},
        {"name": "read_file",
         "description": "Read the full contents of a text file.",
         "inputSchema": {"type": "object", "properties": {
             "path": {"type": "string", "description": "File path"}}}},
    ],
    "github": [
        {"name": "create_issue",
         "description": "Create a new issue in a GitHub repository.",
         "inputSchema": {"type": "object", "properties": {
             "repo": {"type": "string", "description": "Repository name"},
             "title": {"type": "string", "description": "Issue title"}}}},
    ],
})

print(len(catalogue), "tools;", catalogue.flat_tokens,
      "estimated schema tokens if all were loaded")
print(catalogue.ids)
# ('filesystem/list_directory', 'filesystem/read_file',
#  'github/create_issue')

router = Router(catalogue)
result = router.route("list the contents of a directory",
                      token_budget=1_500, top_k=20)
print(result.ids)
# ('filesystem/list_directory', 'filesystem/read_file')
# A shortlist, not a single pick: every plausible tool that fits
# the budget, ranked. Your model chooses among these schemas.
```

Accepted per-tool keys (first match wins):

| Field | Keys accepted | Notes |
|---|---|---|
| name | `name` | Required, must be a non-empty string |
| namespace | `server`, `namespace`, `namespace_path` | Falls back to the mapping key, then to `from_mcp(..., server="...")`, then `""` |
| schema | `inputSchema`, `input_schema`, `parameters`, `schema` | Must be a mapping; defaults to `{}` |
| id | `id` | Defaults to `namespace/name`, or just `name` with no namespace |
| description | `description` | Defaults to `""` — but see below, it is your main relevance signal |
| tags / aliases | `tags`, `aliases` | String or list of strings; indexed verbatim |
| token cost | `schema_tokens` | Overrides the estimate (see below) |
| entrypoint | `entrypoint`, `entrypoint_kind` | `entrypoint_kind` is `""`, `"discovery"` or `"search"` |

Not accepted: the nested OpenAI/Anthropic function shape
`{"type": "function", "function": {"name": ..., "parameters": ...}}`
raises `ValueError: tool entry without a string name`. Flatten it
to `{"name": ..., "description": ..., "parameters": ...}` first —
the flat `parameters` key is accepted as the schema.

## 2. From a JSON file — `Catalogue.from_json`

Any shape `from_mcp` accepts, read from a file path (or pass an
already-parsed object). This repo bundles a real 98-tool GitHub MCP
catalogue you can try immediately:

```python
from toolshortlist import Catalogue, Router

catalogue = Catalogue.from_json("data/github_mcp_catalogue.json")
router = Router(catalogue)
result = router.route("list open pull requests in a repository",
                      token_budget=1_500, top_k=5)
print(len(catalogue), "tools, flat ~", catalogue.flat_tokens,
      "tokens; shortlist ~", result.estimated_tokens)
for scored in result.tools:
    print(scored.rank, scored.tool.id, round(scored.score, 3))
```

Your own file can be as small as:

```json
{"tools": [
  {"name": "create_issue", "server": "github",
   "description": "Create a new issue in a GitHub repository.",
   "inputSchema": {"type": "object", "properties": {
       "repo": {"type": "string"}, "title": {"type": "string"}}}}
]}
```

## 3. From dicts or `Tool` objects — `Catalogue.from_tools`

Use this when tools come from your own code rather than a protocol.
Dicts go through the same key handling as above; `Tool` objects
give you the typed fields directly, including `aliases`, `tags`
and `entrypoint_kind`:

```python
from toolshortlist import Catalogue, Router, Tool

catalogue = Catalogue.from_tools([
    Tool(id="filesystem/list_directory", name="list_directory",
         namespace="filesystem",
         description="List the contents of a directory on disk.",
         input_schema={"type": "object", "properties": {
             "path": {"type": "string",
                      "description": "Directory path to inspect"}}},
         aliases=("browse folder",), tags=("files",),
         entrypoint_kind="discovery"),
    {"name": "create_issue", "server": "github",
     "description": "Create a new issue in a GitHub repository.",
     "inputSchema": {"type": "object", "properties": {
         "repo": {"type": "string"}, "title": {"type": "string"}}}},
    {"name": "send_message", "namespace": "slack",
     "description": "Send a message to a Slack channel.",
     "parameters": {"type": "object", "properties": {
         "channel": {"type": "string"}, "text": {"type": "string"}}}},
])

router = Router(catalogue)
# Aliases are indexed: the user's words need not match the name.
print(router.route("browse folder", token_budget=1_500).ids)
# ('filesystem/list_directory',)
```

## Writing tool entries that route well

Selection is text matching over what you supply (see
[how selection works](how-selection-works.md)), so entry quality is
the biggest lever you control:

- **Description first.** Write what the tool does in the words a
  user would use, in the first sentence. "List the contents of a
  directory" routes; "Filesystem operation" does not.
- **Describe parameters.** Parameter names and their `description`s
  are indexed too — they are often the discriminating words
  ("repository", "channel", "path").
- **Add `aliases`/`tags` for vocabulary gaps.** If users say
  "browse folder" and the tool is `list_directory`, an alias bridges
  it deterministically, no embedder needed. Keep them honest and
  few; they are indexed verbatim, not expanded.
- **Set a namespace per server.** It namespaces ids, feeds the
  optional namespace boost, and groups entrypoints. Two servers
  exposing `search` stay distinct as `github/search` and
  `slack/search`.
- **Mark entrypoints explicitly.** If a namespace has a
  list/browse orientation tool, set `entrypoint_kind="discovery"`
  (or `"search"` for a query entrypoint). It is never inferred from
  the name; it only matters for the opt-in cold/history boosts.
- **`schema_tokens` is an estimate.** By default it is
  `ceil(utf8_bytes/4)` over name+description+schema — a budgeting
  approximation, not your model's tokenizer. Supply your own count
  per tool if you have real tokenizer numbers; budgets then use
  yours.

## Adding a tool later

A `Catalogue` is immutable and a `Router` indexes it at
construction, so adding/removing tools means rebuilding both.
That is cheap for the BM25 default (index build is milliseconds at
hundreds of tools); with an embedder it re-embeds the catalogue,
so rebuild on catalogue change, not per query.

```python
from toolshortlist import Catalogue, Router

base = [{"name": "list_directory", "server": "filesystem",
         "description": "List the contents of a directory."}]
catalogue = Catalogue.from_mcp(base)

# Later: a new server connects. Rebuild from the full tool list.
catalogue = Catalogue.from_tools([
    *catalogue.tools,
    {"name": "read_file", "server": "filesystem",
     "description": "Read the full contents of a text file."},
])
router = Router(catalogue)
print(router.route("read a text file", top_k=1).ids)
# ('filesystem/read_file',)
```

## Errors you will actually hit

Bad input fails loudly at construction instead of silently
dropping tools:

| Input | Error |
|---|---|
| Empty tool list | `ValueError: catalogue must contain at least one tool` |
| Entry without a string `name` (incl. nested function shape) | `ValueError: tool entry without a string name: {...}` |
| Two tools resolving to the same id | `ValueError: duplicate tool id: 's/a'` — give them distinct namespaces or explicit `id`s |
| `entrypoint_kind="primary"` | `ValueError: entrypoint_kind must be '', 'discovery' or 'search'` |
| `Tool(id="", ...)` or empty `name` | `ValueError: Tool requires a non-empty id and name` |

Next: [how selection works](how-selection-works.md) ·
[run it in the terminal](run-in-terminal.md)
