# Python integration security

Central validation for bundled adapters lives in `python/logosdb/_safety.py`,
aligned with `mcp/src/security.ts` and namespace rules in `mcp/src/store.ts`.

## Audit matrix

| Module | Shell / subprocess | Namespace / collection | Paths | Secrets | Network timeout | Text limits |
|--------|-------------------|------------------------|-------|---------|-----------------|-------------|
| `langchain.py` | N/A | N/A (single DB path) | N/A | N/A | N/A | `validate_user_text` on writes |
| `llamaindex.py` | N/A | N/A | N/A | N/A | N/A | on writes |
| `haystack.py` | N/A | N/A | N/A | N/A | N/A | on writes |
| `openai.py` | N/A | N/A | env API key | env only | 30s + sanitized HTTP errors | on add/search |
| `anthropic.py` | N/A | N/A | env | env | 30s + sanitized errors | on add/search |
| `cohere.py` | N/A | N/A | env | env | 30s + sanitized errors | on add/search |
| `mistral.py` | N/A | N/A | env | env | 30s + sanitized errors | on add/search |
| `huggingface.py` | N/A | N/A | N/A (local model) | N/A | N/A | on add/search |
| `mem0.py` | N/A | per-call collection name | `join_under_root` | N/A | N/A | on insert/update |
| `cognee.py` | N/A | label validated | N/A | N/A | N/A | on upsert |
| `crewai.py` | N/A | label validated | N/A | N/A | N/A | on add |
| `camel.py` | N/A | label validated | N/A | N/A | N/A | on add |
| `superlinked.py` | N/A | `index_name` validated | N/A | N/A | N/A | on upsert |
| `vibe.py` / `_vibe_cli.py` | N/A | MCP charset | `resolve_confined_path` | env Mistral key | via `mistral.py` | search query |
| `sizing.py` | N/A | N/A | read-only math | N/A | N/A | N/A |
| `__init__.py` / `__main__.py` | N/A | re-exports | N/A | N/A | N/A | N/A |

Legend: **N/A** = not applicable for this adapter surface; enforcement is in the column when named.

## Namespace / collection charset

`[a-zA-Z0-9_\-\.]+` — same as the MCP server. Violations raise `ValueError`.

## Text and metadata

- Indexed text and queries: NFC normalization, C0 control rejection (except TAB/LF/CR), bidi/invisible format rejection, max **512 KiB** characters.
- Timestamp/metadata strings: same normalization, max **32 KiB**.

## HTTP embedding providers

Outbound `requests` calls use a **30 second** timeout. Failed responses are turned into
`requests.HTTPError` messages that **redact** bearer tokens and common API key shapes
from response bodies so exceptions are safer to log.

## Related

- [SECURITY.md](../SECURITY.md) — threat model and MCP boundaries
- GitHub [#111](https://github.com/jose-compu/logosdb/issues/111) — integration audit tracking