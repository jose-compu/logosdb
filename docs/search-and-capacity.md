# Search filters, batch search, and capacity

This guide walks through id allow/deny lists, batch search padding, and HNSW slot capacity using the Python and Node bindings. The C API behavior is the reference; constants live in `include/logosdb/logosdb.h`.

## Limits (C core)

| Name | Value | Where it binds |
|---|---|---|
| `LOGOSDB_FILTER_MAX_K` | 4096 | `k` on `logosdb_search_filtered` and `logosdb_search_batch` |
| `LOGOSDB_SEARCH_BATCH_MAX_N` | 65536 | batch `n` (number of query vectors) |
| `LOGOSDB_EXACT_SCAN_MAX_IDS` | 4096 | allow list at or under this size uses the exact scan |
| `LOGOSDB_EXACT_SCAN_MAX_BYTES` | 10,000 KB | exact scan also when `n_allow * dim * 4` is within this |
| `LOGOSDB_EF_SEARCH_MAX` | 4096 | `logosdb_set_ef_search`, open-time `ef_search`, and per-query `ef_search` on `logosdb_id_filter_t` |
| `LOGOSDB_CANDIDATE_K_MAX` | 100000 | explicit `candidate_k` on `logosdb_search_ts_range_ex` |

The C API does **not** cap allow or deny array length at 4096. The MCP tools do (`MAX_ID_FILTER` in `mcp/src/index.ts`). An allow list larger than both exact-scan limits uses the HNSW walk once.

`logosdb_search` and `logosdb_search_ts_range` have **no** `k` cap ([#172](https://github.com/jose-compu/logosdb/issues/172) tracks adding one).

The default HNSW query beam (`ef_search`) is **1600** (was 50 before v1.10.0). Reopening an existing database picks up the new default; the value is not stored in the index file.

### Per-query and runtime `ef_search`

- **Runtime:** `logosdb_set_ef_search` / `db.set_ef_search` / `db.setEfSearch` updates the stored beam for subsequent searches. `stats()` / `stats.ef_search` reports the current value.
- **Per call:** set `ef_search` on `logosdb_id_filter_t` (0 = use the database value). Python: `search(..., ef_search=200)`; Node: `search(q, { k: 10, efSearch: 200 })`. The effective beam is restored after each search; a per-call value does not leak into the next query.
- **Bounds:** `ef_search` must be from **1** to `LOGOSDB_EF_SEARCH_MAX` (4096). Out-of-range values return an error (no clamping), including at `logosdb_open` / `DB()` construction.
- **Timestamp pool:** an explicit `candidate_k` above `LOGOSDB_CANDIDATE_K_MAX` (100000) fails before search. The C++ and Node default pool (`top_k × 10`) is clamped to 100000 when `top_k` is at or below that cap.
- **Exact scan:** when an allow list triggers the exact-scan path (see table above), search scores every allowed id and **does not** use the HNSW beam; per-query `ef_search` has no effect on that path.

## SearchHit.score

Per the public header ([#142](https://github.com/jose-compu/logosdb/issues/142)):

- **Cosine** — cosine similarity in \([-1, 1]\)
- **Inner product** — raw dot product (unbounded)
- **L2** — \(1 / (1 + \text{distance})\) in \((0, 1]\)

`min_score` compares against this same score. This document does not claim query latency.

## Missing batch slots

When a batch row has fewer than `k` hits (for example after `min_score` filtering), the C batch API writes `UINT64_MAX` for the id and a quiet NaN for the score. Python returns those values in the `uint64` and `float32` arrays. Node maps the id to `null` and the score to `NaN`.

## Capacity and compaction

- `max_elements` — initial HNSW slot count (default 1,000,000); doubles under the DB mutex when full.
- `max_capacity` — optional hard cap (`0` means no cap); **not** stored on disk.
- `index_capacity()` / `indexCapacity()` — current slot count (may be larger than `count()` because of tombstones and growth).
- `stats()` / `stats.index_capacity` — same value as `index_capacity()` without a second call; also reports `grow_events`, `max_capacity`, `tombstone_ratio`, and `compact_hint` (when `tombstone_ratio` > 0.3, compaction may reclaim space — nothing runs automatically).
- `update` marks the old id deleted and inserts a new row, so `count()` grows until `compact(src, dst)` copies only live rows.

## Runnable examples

`compact` is exported from `logosdb` (`from logosdb import compact`). `logosdb._core.compact` remains the same function.

Python:

```bash
python examples/search_and_capacity.py
```

Node:

```bash
node nodejs/examples/search_and_capacity.js
```

See also [Sizing guide](sizing.md) for disk and RAM estimates.