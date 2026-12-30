# Release milestones (historical)

Work is tracked in [open issues](https://github.com/jose-compu/logosdb/issues?q=is%3Aissue+is%3Aopen). **1.0.0** shipped on 2026-05-17; the public C API and supported language bindings follow [Semantic Versioning](https://semver.org/) on the `1.x` line:

| Bump | When |
|------|------|
| **Patch** (`1.0.Z`) | Bug fixes, security fixes, documentation, CI/build-only changes, and internal tooling that does **not** alter the supported contract of the public C API in [`include/logosdb/logosdb.h`](include/logosdb/logosdb.h) or the stable surface of language bindings. |
| **Minor** (`1.Y.z`) | Backward-compatible additions: new functions or options, new storage or index behaviors behind explicit settings, new integrations, new platforms, and additive file-format upgrades with automatic or guided migration. |
| **Major** (`2.0.0`) | Breaking changes to the public C API, on-disk format without a migration path, or binding contracts that cannot remain compatible. |

Target versions and issue assignment match **[GitHub milestones](https://github.com/jose-compu/logosdb/milestones)** (each open roadmap issue has exactly one milestone).

## Milestones → issues

Past releases are summarized in the [CHANGELOG](../CHANGELOG) and the [closed milestones](https://github.com/jose-compu/logosdb/milestones?state=closed).

### **SHIPPED**  [0.9.0](https://github.com/jose-compu/logosdb/milestone/8) — minor — throughput and scale

  * [#87](https://github.com/jose-compu/logosdb/issues/87) — Streaming NDJSON import/export (`logosdb_export_ndjson` / `logosdb_import_ndjson` in C / C++ / Python) with `chunk_size`, byte-offset `--checkpoint`, and `--resume`. Parquet output is a follow-up.
  * [#80](https://github.com/jose-compu/logosdb/issues/80) — Batch ingest v2: `logosdb_put_batch` is now chunked and WAL-aware (`LOGOSDB_BATCH_CHUNK_SIZE`, default 1024). Durability matches per-row `logosdb_put`; speed-up vs single put is workload-dependent (≈1.4× at dim=64 on the bench; HNSW per-row cost dominates at larger dims).

### **SHIPPED** [0.10.0](https://github.com/jose-compu/logosdb/milestone/9) — minor — search and metadata

  * [#85](https://github.com/jose-compu/logosdb/issues/85) — Hybrid retrieval mode: ANN score + lexical score fusion
  * [#84](https://github.com/jose-compu/logosdb/issues/84) — Filter API v2: structured metadata predicates beyond timestamp range

### **SHIPPED** [0.11.0](https://github.com/jose-compu/logosdb/milestone/10) — minor — multi-tenancy and tooling

  * [#86](https://github.com/jose-compu/logosdb/issues/86) — Multi-tenant namespaces: quota and isolation within one DB root
  * [#89](https://github.com/jose-compu/logosdb/issues/89) — Recall benchmarking utility for HNSW tuning

### **SHIPPED** [0.12.0](https://github.com/jose-compu/logosdb/milestone/11) — minor — integrations

  * [#78](https://github.com/jose-compu/logosdb/issues/78) — Feature: Codex plugin marketplace integration for LogosDB

### **SHIPPED** [1.0.0](https://github.com/jose-compu/logosdb/milestone/13) — first stable release

  * Smart chunking, UTF-8/NFC policy, path-hardening, and expanded security tests (#98, #108–#112). See [CHANGELOG](CHANGELOG) `1.0.0`.

### **SHIPPED** [1.0.1](https://github.com/jose-compu/logosdb/issues/116) — patch — release hygiene

  * [#116](https://github.com/jose-compu/logosdb/issues/116) — Sync `CHANGELOG`, version macros, package metadata, and post-1.0 docs.

### **SHIPPED** [1.10.0](https://github.com/jose-compu/logosdb/releases/tag/v1.10.0) — minor — search quality and tuning

  * [#209](https://github.com/jose-compu/logosdb/issues/209) — Default HNSW `ef_search` raised to **1600** after a 100k-vector recall sweep (recall@10 on the 100k fixture went from about 0.24 to 0.95).
  * [#197](https://github.com/jose-compu/logosdb/issues/197) runtime/per-query `ef_search`; [#198](https://github.com/jose-compu/logosdb/issues/198) stats capacity and compaction hint. `logosdb-mcp-server` **1.4.10**, Codex plugin **0.3.3**.

### **SHIPPED** [1.13.0](https://github.com/jose-compu/logosdb/releases/tag/v1.13.0) — minor — Framework adapters

  * [#123](https://github.com/jose-compu/logosdb/issues/123) VectorClient; [#125](https://github.com/jose-compu/logosdb/issues/125) LangChain; [#126](https://github.com/jose-compu/logosdb/issues/126) LlamaIndex; [#127](https://github.com/jose-compu/logosdb/issues/127) LangChain.js. `logosdb-mcp-server` **1.4.13**, Codex plugin **0.3.6**.

### **SHIPPED** [1.12.0](https://github.com/jose-compu/logosdb/releases/tag/v1.12.0) — minor — Neuralese memory

  * [#203](https://github.com/jose-compu/logosdb/issues/203) producer tag sidecar, vector-only rows, wide dims and fp16, MCP neuralese tools. `logosdb-mcp-server` **1.4.12**, Codex plugin **0.3.5**.

### **SHIPPED** [1.11.0](https://github.com/jose-compu/logosdb/releases/tag/v1.11.0) — minor — hardening

  * [#166](https://github.com/jose-compu/logosdb/issues/166) search caps; [#167](https://github.com/jose-compu/logosdb/issues/167) fuzz harnesses; [#168](https://github.com/jose-compu/logosdb/issues/168) `max_text` / exclusive flock; [#169](https://github.com/jose-compu/logosdb/issues/169) `random_seed`; [#111](https://github.com/jose-compu/logosdb/issues/111) Python adapter audit. `logosdb-mcp-server` **1.4.11**, Codex plugin **0.3.4**.

Unscheduled for now: identity and payload ([#170](https://github.com/jose-compu/logosdb/issues/170), [#143](https://github.com/jose-compu/logosdb/issues/143), [#171](https://github.com/jose-compu/logosdb/issues/171)) and the scheduled benchmark-regression CI job ([#199](https://github.com/jose-compu/logosdb/issues/199)) have no target version yet.

### **SHIPPED** [1.9.0](https://github.com/jose-compu/logosdb/releases/tag/v1.9.0) — minor — Faster filtered search

  * [#194](https://github.com/jose-compu/logosdb/issues/194) filtered batch bitmap; [#195](https://github.com/jose-compu/logosdb/issues/195) ASan/UBSan CI; [#196](https://github.com/jose-compu/logosdb/issues/196) crash-reopen tests; Python `compact` export; affected CI (`ci-ok`). Codex plugin **0.3.2**, `logosdb-mcp-server` **1.4.9**. npm carries the 1.8.1 Codex workspace fix that 1.8.1/1.4.8 never published.

### **SHIPPED** [1.8.1](https://github.com/jose-compu/logosdb/releases/tag/v1.8.1) — patch — Codex workspace index root

  * [#191](https://github.com/jose-compu/logosdb/issues/191) — MCP accepts Codex session workspaces as an index root when `LOGOSDB_TRUST_CLIENT_WORKSPACES=1`; Codex plugin **0.3.1** pins `logosdb-mcp-server` **1.4.8**. [#192](https://github.com/jose-compu/logosdb/issues/192), [#193](https://github.com/jose-compu/logosdb/issues/193) — SECURITY.md threat model and [search/capacity guide](docs/search-and-capacity.md). Version macros only; on-disk format unchanged.

### **SHIPPED** [1.8.0](https://github.com/jose-compu/logosdb/releases/tag/v1.8.0) — minor — auto-growing HNSW capacity

  * [#186](https://github.com/jose-compu/logosdb/issues/186) — Initial HNSW capacity doubles via `resizeIndex` under the DB mutex; optional `max_capacity`. [#165](https://github.com/jose-compu/logosdb/issues/165), [#140](https://github.com/jose-compu/logosdb/issues/140), [#137](https://github.com/jose-compu/logosdb/issues/137) — Python GIL release; Node `Float32Array` and Promise search/batch helpers. [#141](https://github.com/jose-compu/logosdb/issues/141) — `search_ts_range_ex` / `skip_empty_ts`. Ships with `logosdb-mcp-server` **1.4.7** (MCP search tools, smart chunking, Codex plugin).

### **SHIPPED** [1.7.0](https://github.com/jose-compu/logosdb/releases/tag/v1.7.0) — minor — search filters and batch

  * [#134](https://github.com/jose-compu/logosdb/issues/134), [#136](https://github.com/jose-compu/logosdb/issues/136), [#144](https://github.com/jose-compu/logosdb/issues/144) — `logosdb_search_filtered`, `logosdb_search_batch`, `logosdb_get_many` on the C core plus Python and Node. Ships with `logosdb-mcp-server` **1.4.6**.

Episodic memory pattern ([#136](https://github.com/jose-compu/logosdb/issues/136)): store visit counts in a sidecar keyed by row id, one database directory per discrete action, use `min_score` to decide update vs `put`, and replay with `search_batch`.

### **SHIPPED** [1.6.0](https://github.com/jose-compu/logosdb/releases/tag/v1.6.0) — minor — BreadBowl-Embed slots

  * Examples, helper, CPU SciFact benchmark script, and [docs/breadbowl-embed.md](docs/breadbowl-embed.md). Optional Python layout; no change to default MiniLM path. Ships with `logosdb-mcp-server` **1.4.5**.

### **SHIPPED** [1.5.1](https://github.com/jose-compu/logosdb/releases/tag/v1.5.1) — patch — search score ranges

  * [#142](https://github.com/jose-compu/logosdb/issues/142) — Document `SearchHit.score` range per distance metric (comments only). Ships with `logosdb-mcp-server` **1.4.4**.

### **SHIPPED** [1.5.0](https://github.com/jose-compu/logosdb/releases/tag/v1.5.0) — minor — live ids and bulk export

  * [#135](https://github.com/jose-compu/logosdb/issues/135) — `logosdb_live_ids`, Python `live_ids()`, Node `liveIds()`, `rawVectors()`, `exportNdjson()`. Ships with `logosdb-mcp-server` **1.4.4**.

### **SHIPPED** [1.4.0](https://github.com/jose-compu/logosdb/releases/tag/v1.4.0) — minor — storage dtype

  * [#139](https://github.com/jose-compu/logosdb/issues/139) — `dtype` option on Node and Python `DB` constructors (`DTYPE_FLOAT32` / `DTYPE_FLOAT16` / `DTYPE_INT8`). Reopening with the wrong dtype fails. Ships with `logosdb-mcp-server` **1.4.3**.

### **SHIPPED** [1.3.0](https://github.com/jose-compu/logosdb/releases/tag/v1.3.0) — minor — durability and compaction

  * [#138](https://github.com/jose-compu/logosdb/issues/138) — `sync()`, `stats()`, and `compact(src, dst)` on Python and Node.js bindings (C API unchanged). Ships with `logosdb-mcp-server` **1.4.2**.

### Open — platform / hardening (post-1.0)

  * [#10](https://github.com/jose-compu/logosdb/issues/10) — Windows support: abstract POSIX file I/O behind a portable layer
  * [#111](https://github.com/jose-compu/logosdb/issues/111) — Finish Python integration-adapter security audit (partially addressed in 1.0.0 for `vibe.py`)

## Stability (since 1.0.0)

As of **1.0.0**, the project commits to stable semver for the public C API and supported language bindings:

  * Breaking changes to `include/logosdb/logosdb.h` or on-disk layout require a future major version, with migration notes.
  * Tier-1 platforms for 1.x are **Linux and macOS**; Windows remains tracked in [#10](https://github.com/jose-compu/logosdb/issues/10).
  * Backup/restore and doctor tooling shipped in earlier 0.x releases; further hardening continues on the 1.x line.
  * Embedders: see the [threat model in SECURITY.md](../SECURITY.md#threat-model-for-embedders) for path confinement, multi-writer risk, search caps, and `max_capacity` persistence.

### **SHIPPED** 1.14.0 (2026-12-28) - minor - core identity and payload

  * [#170](https://github.com/jose-compu/logosdb/issues/170) - `logosdb_replace`: WAL-backed in-place overwrite keeping the same row id without consuming extra `max_elements` slots (C/C++, Python, Node.js).
  * [#143](https://github.com/jose-compu/logosdb/issues/143) - Experimental external string keys (`keys.jsonl`, `upsert_by_key`, `get_by_key`, `delete_by_key`) with slot reuse via `replace` and ADR in `docs/adr-external-keys.md`.
  * [#171](https://github.com/jose-compu/logosdb/issues/171) - Experimental optional `payload.bin` fixed records (`label`, `y`, `tag_bits`, `flags`) with durable temp+fsync+rename writes and integer-only HNSW hot-path filtering (`search_payload`).

### **SHIPPED** 1.15.0 (2026-12-29) - minor - HTTP data plane and benchmark gate

  * [#124](https://github.com/jose-compu/logosdb/issues/124) - `logosdb-http`: Pinecone-like upsert, query, fetch, delete and describe over `VectorClient` with OpenAPI, namespace isolation, a 127.0.0.1 default bind, and an API key required for non-loopback binds (Python). See `docs/http-service.md`.
  * [#199](https://github.com/jose-compu/logosdb/issues/199) - Benchmark gate tooling: `scripts/bench_compare.py` and `benchmarks/core/bench_thresholds.json` fail on a recall@10 drop above 0.01 or a slowdown above 25% against a CI baseline.

### **SHIPPED** 1.16.0 (2026-12-30) - minor - logos-ml 0.1.0 and model gate

  * [#173](https://github.com/jose-compu/logosdb/issues/173) - `logos-ml` 0.1.0 (Node ESM, in `logos-ml/`): workspace realpath jail and `flock` on `workspace.lock`, `manifest.json` pinning Hub revision and sha256, ONNX embedder (MiniLM default), JSON envelopes (8 KiB default cap), durable JSON keymap with a high-water scan. Node addon adds `lockFile(path)`.
  * [#200](https://github.com/jose-compu/logosdb/issues/200) - Model gate `logos-ml/bench/model_gate.py` and its CPU result `logos-ml/bench/model-gate.json`. MiniLM stays the default; BreadBowl is opt-in and measured only.
