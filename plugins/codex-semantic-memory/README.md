# codex-semantic-memory

Local semantic memory for [Codex](https://developers.openai.com/codex). The plugin talks to [logosdb-mcp-server](https://www.npmjs.com/package/logosdb-mcp-server) over stdio. Indexes and turn records stay on disk.

Requires **logosdb-mcp-server 1.4.12** (LogosDB 1.7.0 search filters, batch get, structure-aware indexing, and Codex workspace roots). A global binary older than 1.4.12 is ignored.

## What it indexes

`logosdb_index_file` is called with `chunking: "auto"` and `chunk_context: "header"`.

| File | Split |
|---|---|
| Code (`.ts`, `.py`, `.go`, `.rs`, …) | Function and class boundaries. A unit longer than about 50 lines becomes a sliding window with about 10 lines of overlap. |
| Markdown and RST | Headings. Small sections are merged. A long section falls back to paragraphs. |
| Other text | Paragraphs. A long paragraph breaks on a sentence when it can, with about 100 characters of overlap. |

Each stored row is labeled with the file path, line range, and the function, class, or heading when there is one. The embedded string gets the same facts in a short header. Details: [`mcp/README.md`](../../mcp/README.md#chunking-strategies).

Search can take `allow` and `deny` row-id lists (at most 4096) and `min_score`. `logosdb_search_batch` runs several queries at once. `logosdb_get_many` returns embeddings for up to 32 ids. The silent recall path does not set a score cutoff.

## Prerequisites

Node.js 18 or newer and `bash`. The `logosdb` native addon is compiled on install, so a C++ toolchain is needed (`build-essential` on Debian/Ubuntu, Xcode Command Line Tools on macOS).

Install the server once before the first Codex session:

```bash
npm install -g logosdb-mcp-server@1.4.12
logosdb-mcp-server --version   # 1.4.12
```

Without a global install the wrapper falls back to `npx logosdb-mcp-server@1.4.12`. The first run then downloads and compiles for about 20 seconds. Codex does not wait for plugin MCP servers before the first model request, so the LogosDB tools are missing from that first turn.

## Install in Codex

The catalog for this repo is [`.agents/plugins/marketplace.json`](../../.agents/plugins/marketplace.json).

From the repository root:

```bash
codex plugin marketplace add .
```

Or from GitHub:

```bash
codex plugin marketplace add jose-compu/logosdb
```

Restart Codex, then install **LogosDB Memory** from the marketplace named `logosdb`. To enable it for one trusted project, add this to `.codex/config.toml`:

```toml
[plugins."codex-semantic-memory@logosdb"]
enabled = true
```

A personal copy:

```bash
mkdir -p ~/.codex/plugins
cp -R plugins/codex-semantic-memory ~/.codex/plugins/codex-semantic-memory
```

Point `~/.agents/plugins/marketplace.json` at that directory with a `./` path relative to your home directory, then restart Codex.

Without the plugin, the same server can be registered directly:

```toml
[mcp_servers.logosdb]
command = "bash"
args = ["scripts/logosdb-mcp-wrap.sh"]
cwd = "/absolute/path/to/plugins/codex-semantic-memory"
```

`logosdb_index_file` only reads paths inside an index root. Codex starts plugin MCP servers with the plugin folder as working directory and does not pass the project path at launch. It sends the session workspace on every tool call (`_meta["x-codex-turn-metadata"].workspaces`), and the wrapper sets `LOGOSDB_TRUST_CLIENT_WORKSPACES=1` so the server accepts that workspace as a root. Relative paths resolve against it. When the wrapper runs from inside a project (the direct registration above with `cwd` set to the project), it also sets `LOGOSDB_INDEX_ROOT` to the git root of that directory. Set `LOGOSDB_INDEX_ROOT` yourself to override.

Codex passes only the environment variables listed in `.mcp.json` `env_vars` to the server: `CODEX_HOME`, `LOGOS_MEMORY_MODE`, `LOGOSDB_PATH`, `LOGOSDB_INDEX_ROOT`, `LOGOSDB_MCP_BIN`, and `LOGOSDB_TRUST_CLIENT_WORKSPACES`. Export them in the shell that starts Codex.

## Memory scope

`LOGOS_MEMORY_MODE` defaults to `global`.

| Mode | Behaviour |
|---|---|
| `global` | Turn records go to `codex-global`. Source files go to `codex-proj-<name>`. Search covers both. Database: `$CODEX_HOME/.logosdb` (default `~/.codex/.logosdb`). |
| `project` | Everything stays in `codex-proj-<name>`. Database: `<project>/.logosdb`. Under the Codex plugin the project is not known at launch, so set `LOGOSDB_INDEX_ROOT` (or `LOGOSDB_PATH`) as well; otherwise the global database is used. |

```bash
export LOGOS_MEMORY_MODE=project
```

`LOGOSDB_PATH`, when set, replaces that choice.

## Commands

| Command | Description |
|---|---|
| `/memory-recall <query>` | Search past memories |
| `/memory-remember <text>` | Store text |
| `/memory-index [path]` | Re-index with `chunking: "auto"` |
| `/memory-status` | Namespace, mode, vector counts |

Automatic indexing, recall, and turn storage stay silent. The rules are in `AGENTS.md` and `skills/semantic-memory/SKILL.md`.
