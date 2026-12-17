# Security Policy

## Supported Versions

We release security fixes for the latest minor of 1.x.

| Version | Supported          |
|---------| ------------------ |
| 1.13.x  | :white_check_mark: |
| 1.12.x  | :white_check_mark: |
| < 1.12  | :x:                |

## Reporting a Vulnerability

If you discover a security vulnerability in LogosDB, please report it responsibly:

**Email**: security@logosdb.dev (or the repository owner's contact if this is a fork)

Please include:
- Description of the vulnerability
- Steps to reproduce (if applicable)
- Potential impact assessment
- Suggested fix (if you have one)

We aim to:
- Acknowledge receipt within 48 hours
- Provide a timeline for a fix within 7 days
- Coordinate disclosure once a patch is available

## What to Report

Security issues include but are not limited to:

- Memory safety issues (buffer overflows, use-after-free)
- Injection vulnerabilities in CLI or MCP server
- Path traversal or file system issues
- Denial of service via malformed inputs
- Information disclosure via logs or error messages

## What NOT to Report

- General bugs (use [Issues](https://github.com/jose-compu/logosdb/issues) instead)
- Feature requests (use [Issues](https://github.com/jose-compu/logosdb/issues) instead)
- Performance issues (unless they constitute DoS)

## Threat model for embedders

1. `logosdb_open`, `export_ndjson`, `import_ndjson`, and `compact` are trusted. They are not confined to a directory. Only the MCP server confines `logosdb_index_file` (`process.cwd()`, `LOGOSDB_INDEX_ROOT`, and `LOGOSDB_TRUST_CLIENT_WORKSPACES`).
2. Two writers on one directory can corrupt the WAL and the index unless you opt in. `logosdb_options_set_exclusive` takes an exclusive filesystem lock on the database directory for the lifetime of the handle (default off). Optional per-row `max_text` via `logosdb_options_set_max_text` rejects oversize text before any write (default unlimited).
3. `logosdb_search_filtered` and `logosdb_search_batch` reject `k` above `LOGOSDB_FILTER_MAX_K` (4096). `logosdb_search_batch` rejects `n` above `LOGOSDB_SEARCH_BATCH_MAX_N` (65536). `logosdb_search` and `logosdb_search_ts_range` `top_k` stay uncapped until [#172](https://github.com/jose-compu/logosdb/issues/172). Open-time `ef_search`, `logosdb_set_ef_search`, and per-query `ef_search` on filters must be from 1 to `LOGOSDB_EF_SEARCH_MAX` (4096). An explicit `candidate_k` above `LOGOSDB_CANDIDATE_K_MAX` (100000) on timestamp search fails before the HNSW walk.
4. `max_capacity` is not stored. A process that reopens without passing it gets no cap. `logosdb_index_capacity` reports the grown slot count.

## Best Practices for Users

- Keep LogosDB updated to the latest version
- Run with minimal privileges
- Validate inputs when embedding LogosDB in larger systems
- Review MCP server configuration for your threat model

### MCP server (`logosdb-mcp-server`)

- **`logosdb_index_file`** only indexes paths under **`process.cwd()`** (or **`LOGOSDB_INDEX_ROOT`**
  if you set it to an absolute directory), and when **`LOGOSDB_TRUST_CLIENT_WORKSPACES=1`**, absolute
  directories from the client's `_meta["x-codex-turn-metadata"].workspaces` that exist on this machine.
  The client is trusted to name them. Relative paths resolve against that directory only when exactly
  one such root is accepted; otherwise they use `process.cwd()`. Symlinks that leave those roots are
  rejected after `realpath`.
- **Sizes**: indexed text and search queries are capped; per-file read size is capped (see
  `mcp/src/security.ts`). Tune `LOGOSDB_CHUNK_SIZE` within the documented clamp range.
- **Incremental file index** (`logosdb_index_file` with `incremental: true`): persists file path,
  mtime, size, chunk size, and row ids under **`LOGOSDB_PATH/_logosdb_mcp_manifests/`** (JSON). Do
  not point `LOGOSDB_PATH` at a world-writable directory if that leaks indexed paths across users.
- **Cloud embeddings**: outbound requests use a wall-clock timeout (`EMBEDDING_FETCH_TIMEOUT_MS`,
  bounded). Prefer local embeddings when you do not want network calls.

### Python integrations (`python/logosdb/`)

Bundled framework adapters share validation in `python/logosdb/_safety.py` (namespace
charset, text/metadata size and Unicode policy, confined paths for `vibe`, sanitized
HTTP errors for OpenAI/Anthropic/Cohere/Mistral). See
[docs/security-integrations.md](docs/security-integrations.md) for the per-module audit matrix.

## Disclosure Policy

We follow a coordinated disclosure approach:

1. Report received and acknowledged
2. Fix developed and tested
3. Patch released
4. Public disclosure after users have time to update

We appreciate responsible disclosure and will credit reporters (with permission) in release notes.