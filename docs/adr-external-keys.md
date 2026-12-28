# ADR: Experimental External String Keys (`upsert_by_key`)

- Status: Experimental (shipped in v1.14.0, tracked in #143)
- Stability: On-disk sidecar format (`keys.jsonl`) may change before 2.0.0.

## Context

LogosDB assigns dense monotonically increasing `uint64_t` row ids. Before v1.14.0, `logosdb_update` always performed delete-then-put and returned a new row id, forcing callers such as `logos-ml` to maintain an out-of-band keymap file mapping external document or entity keys to current row ids.

## Decision

Add an optional sidecar file `{db_dir}/keys.jsonl` managed by `KeyStore`:

1. **Lazy creation**: `keys.jsonl` is only created on the first `logosdb_upsert_by_key` call. Existing databases without `keys.jsonl` open unchanged with zero overhead.
2. **Append-only JSONL log**:
   - Bind/rebind: `{"op":"set","key":"<utf8>","id":<u64>}`
   - Unbind: `{"op":"del","key":"<utf8>"}`
   - Each mutation is fsynced before returning.
3. **In-memory hash index**: On open, `keys.jsonl` is replayed into a bidirectional map (`key -> id` and `id -> key`). Any entry referencing an out-of-range or tombstoned row id is ignored.
4. **Slot reuse via `logosdb_replace`**: When `logosdb_upsert_by_key` is called for an existing live key, LogosDB overwrites the row in place using `logosdb_replace` (#170), keeping the same row id and avoiding extra `max_elements` consumption.
5. **Delete consistency**: `logosdb_delete_by_key` tombstones the row and appends a key deletion record. Calling `logosdb_delete(id)` on a keyed row also unbinds its key if `keys.jsonl` is active.

## Constraints

- Keys must be non-empty UTF-8 strings of at most 1024 bytes.
- Secondary indexes and SQL-like query operators are out of scope.
