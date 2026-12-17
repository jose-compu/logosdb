# LogosDB roadmap to 2.0.0

Design for classical ML on LogosDB (`logos-ml`) and the 1.x work around it. Status: approved. Last updated **2026-12-14** against `main` at **1.10.0** (`LOGOSDB_VERSION_STRING` in `include/logosdb/logosdb.h`, commit `885940f`). This document does not change the C API. Umbrella issue: [#182](https://github.com/jose-compu/logosdb/issues/182).

Semver is the README rule. A minor may add functions and additive files. A major is a C API break, an on-disk format with no migration, or a binding contract that cannot stay compatible. Nothing in the ML work requires 2.0.0. 2.0.0 is only the default-flip listed in section 6.

Targets are tracked as labels of the form `milestone: <version>`, because the GitHub connector cannot create Milestone objects. Real GitHub milestones exist only up to 0.13.0 and 1.0.0.

**Product rules.** MiniLM (`all-MiniLM-L6-v2` / `Xenova/all-MiniLM-L6-v2`) is the default embedder for local memory and for `logosdb-mcp-server`. BreadBowl-Embed is opt-in, Python only, never downloaded by default. Node `logos-ml` never uses BreadBowl through a Python bridge. Every performance or ML feature ships with a lightweight CPU benchmark (section 5).

## Status

| Version | Theme | Status | Date |
|---|---|---|---|
| [1.6.0](https://github.com/jose-compu/logosdb/releases/tag/v1.6.0) | BreadBowl-Embed 16 routing rows per passage (opt-in); SciFact script | shipped | 2026-11-25 |
| [1.7.0](https://github.com/jose-compu/logosdb/releases/tag/v1.7.0) | `search_filtered`, `search_batch`, `get_many`, `min_score` | shipped | 2026-11-26 |
| [1.8.0](https://github.com/jose-compu/logosdb/releases/tag/v1.8.0) | Auto-growing capacity, Node async and `Float32Array`, Python GIL, `skip_empty_ts` | shipped | 2026-11-27 |
| [1.8.1](https://github.com/jose-compu/logosdb/releases/tag/v1.8.1) | MCP Codex workspace root, `SECURITY.md`, search/capacity guide | shipped | 2026-12-08 |
| [1.9.0](https://github.com/jose-compu/logosdb/releases/tag/v1.9.0) | Filter bitmap once per batch, ASan/UBSan CI, crash reopen tests | shipped | 2026-12-13 |
| [1.10.0](https://github.com/jose-compu/logosdb/releases/tag/v1.10.0) | Default `ef_search` 1600, runtime and per-query `ef_search` (cap 4096), `stats_ex` | shipped | 2026-12-14 |
| 1.11.0 | Caps, fuzz, `max_text` / `flock`, HNSW seed, Python adapter audit | in progress | |
| 1.12.0 | Neuralese latent storage, `VectorClient`, framework adapters | planned | |
| Later | External keys, `replace`, `payload.bin`, benchmark-regression CI | unscheduled | |
| [2.0.0](https://github.com/jose-compu/logosdb/issues/172) | Four default flips (only if all accepted) | conditional | |
| `logos-ml` 0.1.0 to 0.9.0 | Classical ML library, CLI, model gate | not started | |

Order of work. The `logos-ml` track does not wait on 1.11 or 1.12: every core dependency it needs (`search_filtered`, `search_batch`, `get_many`, Python GIL release, Node async, `ef_search` tuning) is in **1.10.0**. **1.11.0** hardens search and bindings next. **1.12.0** adds integrations and Neuralese. Identity and payload stay in **Later** until crash tests and design sign-off. **2.0.0** is last and optional. [#124](https://github.com/jose-compu/logosdb/issues/124) (HTTP) is out of scope.

Shipped milestone notes also appear in [docs/release-milestones.md](release-milestones.md) and the [CHANGELOG](../CHANGELOG).

## 1. Executive summary

LogosDB stays an embedded HNSW store: one directory, one mutex, a vector, a text string, and a timestamp string. Classical ML is a client of that store.

**C/C++ core, additive. Shipped in 1.7.0.** Id allow/deny inside the vendored hnswlib walk, with an exact scan when the allow-set is small (up to 4,096 ids or 10,000 KB of float32). `search_batch`, `get_many`, and a `min_score` cut on the existing score. Issues [#134](https://github.com/jose-compu/logosdb/issues/134), [#136](https://github.com/jose-compu/logosdb/issues/136), and [#144](https://github.com/jose-compu/logosdb/issues/144). Caps on these entry points (`k` 4,096, batch `n` 65,536).

**Bindings. Shipped in 1.8.0.** Node promises through N-API `AsyncWorker` ([#137](https://github.com/jose-compu/logosdb/issues/137)). `Float32Array` in and out by one copy ([#140](https://github.com/jose-compu/logosdb/issues/140)). Python `search`, `search_batch`, and `get_many` release the GIL ([#165](https://github.com/jose-compu/logosdb/issues/165)). `skip_empty_ts` ([#141](https://github.com/jose-compu/logosdb/issues/141)). The index grows by itself: `max_elements` is initial capacity, it doubles under the DB mutex, and `max_capacity` is an optional hard cap ([#186](https://github.com/jose-compu/logosdb/issues/186)). The C API stays synchronous.

**Search quality. Shipped in 1.10.0.** Default HNSW `ef_search` is **1600** ([#209](https://github.com/jose-compu/logosdb/issues/209)). `logosdb_set_ef_search` and per-query `ef_search` on filtered search (cap **4096**) ([#197](https://github.com/jose-compu/logosdb/issues/197)). `stats()` / `logosdb_stats_ex` expose capacity, growth, tombstone ratio, and compact hint ([#198](https://github.com/jose-compu/logosdb/issues/198)).

**`logos-ml` in this repo.** Envelopes, keymap, workspace lock, spherical k-means, kNN-graph clustering, UMAP, HDBSCAN, c-TF-IDF, MMR, Platt scaling, and the Q table. Q-values stay in a sidecar file, which [#144](https://github.com/jose-compu/logosdb/issues/144) already assumes.

**Models.**

- **MiniLM (`all-MiniLM-L6-v2`) is the recommended default** for local memory on both runtimes. It is also the default of `logosdb-mcp-server`. Another ONNX embedder replaces it only if the gate in section 5.2 says it wins by the stated margins.
- **BreadBowl-Embed is opt-in.** It is never downloaded by default and never a dependency of a default install. It is Python only, and a user turns it on by naming it in the workspace manifest. It keeps the 1.6.0 layout: HNSW over 16 routing vectors per passage (256-d), then rerank with the stored value vectors. The gate records its numbers so users can choose; a pass does not make it the default.
- **Node `logos-ml` does not use BreadBowl** unless a verified ONNX export runs in Transformers.js / `onnxruntime-node` and matches Python outputs on a fixed fixture (section 3.7). There is no Python bridge and no subprocess backend.

**Not in the core.** JSON parsed on the HNSW hot path, a recommend operator, UMAP, HDBSCAN, ONNX, and a Q-update. Qdrant’s recommend API is a query in front of the same index ([Explore](https://qdrant.tech/documentation/search/explore/)). BERTopic is a pipeline on embeddings, not a database ([algorithm](https://maartengr.github.io/BERTopic/algorithm/algorithm.html)). sqlite-vec hid in-extension k-means behind a compile flag ([sqlite-vec#277](https://github.com/asg017/sqlite-vec/pull/277)).

Shipped since the original plan was written against 1.2.0: `sync` / `stats` / `compact` (1.3.0), `dtype` (1.4.0), `live_ids` / `raw_vectors` / Node `exportNdjson` (1.5.0), score-range comments (1.5.1), BreadBowl slot layout (1.6.0), search primitives (1.7.0), auto-growing capacity and binding work (1.8.0), MCP workspace and docs (1.8.1), filter bitmap and sanitizers (1.9.0), `ef_search` tuning and `stats_ex` (1.10.0). Node `rawVectors()` still allocates, decodes, and copies. `logosdb_raw_vectors` returns the float32 mmap pointer only; float16/int8 returns null and the decode API copies.

## 2. Placement

| Capability | Where | Format / ABI | Issue |
|---|---|---|---|
| Id allow/deny during HNSW, exact scan if the allow-set is small | Core, then both bindings | Additive. `vectors.bin` v2 unchanged | [#134](https://github.com/jose-compu/logosdb/issues/134), shipped 1.7.0 |
| `search_batch` (ids + scores, no text) | Core; serial under the existing mutex | Additive | [#136](https://github.com/jose-compu/logosdb/issues/136), shipped 1.7.0 |
| `min_score`, `get_many` | Core | Additive | [#144](https://github.com/jose-compu/logosdb/issues/144), shipped 1.7.0 |
| Node async search / putBatch / searchBatch | Node binding | Sync methods remain | [#137](https://github.com/jose-compu/logosdb/issues/137), shipped 1.8.0 |
| `Float32Array` / NumPy, one copy | Bindings | No mmap view | [#140](https://github.com/jose-compu/logosdb/issues/140), shipped 1.8.0 |
| GIL release on search | Python binding | None | [#165](https://github.com/jose-compu/logosdb/issues/165), shipped 1.8.0 |
| Auto-growing HNSW capacity | Core | `max_capacity` optional cap | [#186](https://github.com/jose-compu/logosdb/issues/186), shipped 1.8.0 |
| Empty-timestamp skip, default off | Core flag | Default-on is a 2.0 behavior change | [#141](https://github.com/jose-compu/logosdb/issues/141), shipped 1.8.0 |
| Allow bitmap once per batch | Core | None | [#194](https://github.com/jose-compu/logosdb/issues/194), shipped 1.9.0 |
| ASan/UBSan on tests | CI | None | [#195](https://github.com/jose-compu/logosdb/issues/195), shipped 1.9.0 |
| Kill-and-reopen durability | Tests | None | [#196](https://github.com/jose-compu/logosdb/issues/196), shipped 1.9.0 |
| Runtime and per-query `ef_search` (cap 4096) | Core + bindings | Default 1600 not stored in index | [#197](https://github.com/jose-compu/logosdb/issues/197), shipped 1.10.0 |
| `stats_ex`, capacity and compact hint | Core + bindings | Additive fields | [#198](https://github.com/jose-compu/logosdb/issues/198), shipped 1.10.0 |
| Caps on `k`, `candidate_k`, `ef_search` on new APIs | Core + bindings | Old `search` capped in 2.0 | [#166](https://github.com/jose-compu/logosdb/issues/166), 1.11.0 |
| Fuzz NDJSON, metadata lines, filters, truncated header | Tests | None | [#167](https://github.com/jose-compu/logosdb/issues/167), 1.11.0 |
| Optional `max_text` and exclusive `flock`, default off | Core | Lock default flip in 2.0 | [#168](https://github.com/jose-compu/logosdb/issues/168), 1.11.0 |
| HNSW `random_seed`, default 100 | Core | Default unchanged | [#169](https://github.com/jose-compu/logosdb/issues/169), 1.11.0 |
| External string key | Experimental `keys.bin`; until then a library keymap | New file | [#143](https://github.com/jose-compu/logosdb/issues/143), Later |
| In-place replace, same id | New `logosdb_replace` | `update` stays delete+put until 2.0 | [#170](https://github.com/jose-compu/logosdb/issues/170), Later |
| Typed label / `y` / tag bits | Optional `payload.bin` | New file | [#171](https://github.com/jose-compu/logosdb/issues/171), Later |
| Neuralese latent rows (no text, producer tag) | Core + bindings | Wide vectors, fp16 option | [#203](https://github.com/jose-compu/logosdb/issues/203), 1.12.0 |
| JSON envelope, c-TF-IDF, MMR, Platt, RRF | `logos-ml` | Beside the DBs | `logos-ml` 0.1–0.6 |
| Spherical k-means | `logos-ml` native addon, not `logosdb.h` | None in the DB | `logos-ml` 0.3.0 |
| kNN graph | `search_batch` in core; union-find in the library | None | [#136](https://github.com/jose-compu/logosdb/issues/136) |
| UMAP, HDBSCAN | `logos-ml`. Python extras may call umap-learn and hdbscan | None | `logos-ml` 0.4.0 |
| ONNX MiniLM (default) / bge / e5 and a small cross-encoder | Node `logos-ml` and Python `logos-ml` | Manifest sha256 | `logos-ml` 0.1.0, [#200](https://github.com/jose-compu/logosdb/issues/200) |
| BreadBowl-Embed v1.3 | Python `logos-ml` only, opt-in, never downloaded by default | Optional extra. Not a Node dependency | `logos-ml` 0.9.0 |
| Q table | `logos-ml` `qtable.f32` | Sidecar | `logos-ml` 0.8.0 |
| HTTP | Out of scope | — | [#124](https://github.com/jose-compu/logosdb/issues/124) |

## 3. Designs

### 3.1 Filtered search

`HnswIndex::search` calls `searchKnn(query, k)` and drops the `BaseFilterFunctor*` the vendored algorithm already accepts (`third_party/hnswlib/hnswlib/hnswalg.h`). The filter runs when a candidate enters the result heap. Rejected nodes still expand the walk. Upper layers are unfiltered. USearch documents the same routing behavior, and a Python predicate re-enters the GIL ([filtered search](https://www.unum.cloud/docs/usearch/python/filtered-search.md)). hnswlib tells Python callers to set `num_threads=1` with a Python filter ([example](https://github.com/nmslib/hnswlib/blob/master/examples/python/example_filter.py)).

Qdrant’s planner exact-scans a small match set (default `full_scan_threshold` 10,000 KB) and otherwise walks the graph ([Filtering](https://qdrant.tech/documentation/search-design/vector-search-filtering/)). LanceDB can exact-scan a very selective HNSW mask ([vector search](https://docs.lancedb.com/oss/v0-41-0/search/vector-search)). FAISS checks an `IDSelector` while scanning; `IDSelectorBatch` is O(1) ([search parameters](https://github.com/facebookresearch/faiss/wiki/Setting-search-parameters-for-one-query)). LogosDB does not fork hnswlib to add payload edges. The functor is O(1) and does not call JS or Python.

```c
typedef struct logosdb_id_filter_t {
    const uint64_t* allow;   /* NULL = all live ids */
    size_t n_allow;
    const uint64_t* deny;
    size_t n_deny;
    float min_score;         /* NaN = no cut. Uses SearchHit.score */
    int skip_empty_ts;       /* 0 or 1 */
    const char* ts_from;     /* NULL or ISO-8601 */
    const char* ts_to;
} logosdb_id_filter_t;

logosdb_search_result_t* logosdb_search_filtered(
    logosdb_t* db, const float* query, int dim, int top_k,
    const logosdb_id_filter_t* f, char** errptr);
```

Shipped in 1.7.0. The core builds a bitmap sized to the current index capacity from allow minus deny minus tombstones. **1.9.0** ([#194](https://github.com/jose-compu/logosdb/issues/194)) builds that bitmap once per `search_batch`, not once per row. If `n_allow` is at most 4,096 or the allow-set’s float32 bytes are at most 10,000 KB, score those rows exactly and skip HNSW. That byte budget is Qdrant’s published default, used here as the starting constant, then measured (section 5). Timestamp and `min_score` apply to both paths. `min_score` uses the public score: cosine and IP are `1 - hnsw_distance`, L2 is `1 / (1 + distance)`. Empty timestamps still pass unless `skip_empty_ts` is set. That matches today’s `logosdb_search_ts_range` loop.

`search` and `search_ts_range` stay. A selective filter may return fewer than `k`. Callers raise `ef_search`. There is no adaptive over-fetch loop in the core.

Node: `allow` / `deny` are `BigUint64Array`. Python: `np.uint64` arrays. The binding copies the ids, then releases the GIL or runs an `AsyncWorker`. No callable crosses the walk.

Security: reject a null `allow` with `n_allow > 0`, ids `>= count()`, and `k` above the new-API cap (`LOGOSDB_FILTER_MAX_K`, 4,096). The bitmap is `capacity / 8` bytes. Capacity doubles at runtime since 1.8.0, so the bitmap grows with it. Do not parse JSON in the functor. MCP tag filters stay a post-filter over a `[tags:{…}]` text suffix ([#84](https://github.com/jose-compu/logosdb/issues/84)); they are the wrong tool for an exclude-set.

### 3.2 `search_batch`, async, and the GIL

Every public call takes `db->mu` (`src/logosdb.cpp`), including search. hnswlib allows concurrent `knn_query` with other `knn_query` and forbids it beside `add_items` (vendored README). The LogosDB mutex is stricter. An `AsyncWorker` unblocks libuv. It does not parallelize two operations on one `DB`.

```c
/* queries: n * dim floats. out_ids, out_scores: n * k, row-major.
   Missing slots: id UINT64_MAX, score NaN. No text. */
int logosdb_search_batch(logosdb_t* db, const float* queries, int n, int dim,
                         int k, const logosdb_id_filter_t* f,
                         uint64_t* out_ids, float* out_scores, char** errptr);
```

Hold `db->mu` for the whole batch. Inside it, `std::thread` may call const `searchKnn`. Cap `n` at 65,536 and `k` at 4,096 on this function only. `logosdb_get_many` copies float32 embeddings for a caller id list under one lock.

Node copies `Float32Array` bytes on the main thread, then `AsyncWorker::Execute` ([node-addon-api](https://github.com/nodejs/node-addon-api/blob/main/doc/async_worker.md)). Python copies under the GIL, releases it for the C call, and returns NumPy arrays the binding owns.

Security: reject non-finite queries. Do not release the mutex mid-batch. The caps are the DoS bound for the new APIs. Old `logosdb_search` stays uncapped until 2.0.0.

### 3.3 Buffers

`logosdb_raw_vectors` for float32 points at the mmap. Append can remap. A JS or NumPy view of that pointer is a use-after-unmap. [#140](https://github.com/jose-compu/logosdb/issues/140) requires views to be safe across close and compact. Ship one `memcpy` each way. Keep `number[]`. `rawVectors()` / `raw_vectors()` stay copies, including float16/int8 dequantize.

Node `SearchHit.id` stays a Number, exact through 2^53. Default `maxElements` is 1,000,000. Filter ids are `BigUint64Array`.

### 3.4 Keys, replace, payload

A row is a vector, text, and a timestamp (`src/metadata.h`). `meta.jsonl` is loaded entirely into memory. Keep document JSON in the library, capped at 8 KiB by default and 64 KiB hard, enforced in `logos-ml` so existing databases still open. Optional core `max_text` in 1.9.0 defaults to unlimited.

`logos-ml` keeps `keymap.<store>.json` (temp file, fsync, rename, high-water scan) until [#143](https://github.com/jose-compu/logosdb/issues/143) has a durable `keys.bin`. `logosdb_update` stays delete-then-put and returns a new id. New `logosdb_replace` overwrites the vector slot and the hnswlib element for the same label and does not consume `maxElements`. Create-time `allow_replace_deleted` is false today.

Optional `payload.bin` in 1.10.0: fixed records `(u32 label, f32 y, u64 tag_bits, u8 flags)` indexed by row id. The functor compares integers. Absent file means no payload predicate. 1.5 readers ignore the extra file.

### 3.5 k-means and the kNN graph

FAISS k-means is a C++ `Clustering` object in the library ([wiki](https://github.com/facebookresearch/faiss/wiki/K%E2%80%90means-clustering)). scikit-learn `KMeans` is Cython ([clustering](https://scikit-learn.org/stable/modules/clustering.html#k-means)). Neither lives in the point store. Spherical k-means belongs in a `logos-ml` addon, seeded, not in `logosdb.h`. A JS Lloyd loop is acceptable under the row cap the bench records. The kNN graph is `search_batch` with `k = 10` (11 for leave-one-out), then union-find in the library. Cluster ids go to `clusters/<run>.assign.json`, not through `update`.

### 3.6 HDBSCAN and UMAP

BERTopic’s default pipeline is embed, UMAP, HDBSCAN, then c-TF-IDF, and each stage is replaceable ([algorithm](https://maartengr.github.io/BERTopic/algorithm/algorithm.html)). The hdbscan maintainer had no C++ port to recommend ([hdbscan#403](https://github.com/scikit-learn-contrib/hdbscan/issues/403)). Keep UMAP and HDBSCAN in `logos-ml` for the small band (`umap-js`, `hdbscan-ts`). Above the measured cutoff, use the kNN graph. The Python package may depend on `umap-learn` and `hdbscan` as extras. Assignment after fit is search on the topics store. c-TF-IDF and phrase MMR stay in the library. The required bench does not install BERTopic (section 5).

### 3.7 Embeddings and the model gate

Inference stays outside the core. The README already says the caller supplies floats.

**Node path.** Transformers.js runs ONNX Runtime ([transformers.js](https://github.com/huggingface/transformers.js)). The Node library loads only ONNX. Candidates, skipped when no ONNX file is published:

- `Xenova/all-MiniLM-L6-v2` (384-d)
- `Xenova/bge-small-en-v1.5` (384-d)
- `Xenova/multilingual-e5-small` (384-d, with `query:` / `passage:` prefixes)
- Rerankers: `Xenova/ms-marco-MiniLM-L-6-v2`, and an ONNX build of `BAAI/bge-reranker-base` if one is published

Pin the Hub revision and the sha256 of each ONNX file in `manifest.json`. Open fails on mismatch. Quantized weights are the default. Batches of 32. Mean pool, L2 normalize. Stores opened for these models are `DIST_COSINE`, one row per passage. Chunk long text in the library. The cache key is sha256 of `model_revision || text`.

**Python path.** BreadBowl-Embed v1.3 is the preferred default only after the gate in section 5. Facts from the toolkit, not from a logos-ml run ([README](https://github.com/BreadBowlAI/breadbowl-embed), [model card](https://huggingface.co/dotproductx/breadbowl-embed-v1.3)):

- Weights: `dotproductx/breadbowl-embed-v1.3`, tag `v1.3.0`, step 5152. Safetensors. The loader checks manifest checksums. No pickle.
- Install: Python ≥ 3.12, `torch>=2.11,<2.15`, Transformers, Hugging Face Hub, safetensors, NumPy. `pip install breadbowl-embed` is documented as working once the package is on PyPI; until then the install is from the git repository. The toolkit’s own package version at the time of this writing is 0.2.0.
- Each passage is 16 routing slots and 16 value slots, each 256-d (`[items, 16, 256]`). Routing slots are L2-normalized. Value slots are raw. Normalizing values before the readout changes the model.
- `model.score` returns `routing`, `value`, and `combined = 0.75 * routing + 0.25 * value`. Routing temperature 0.02, value-attention temperature 0.1.
- Document token cap 384. Query token cap 128, including the instruction. Default `batch_size=1` so encodings do not depend on batch neighbors. CPU is the default device. CUDA is not validated by the toolkit.
- Float32 slot storage is 32,768 bytes per passage; float16 is 16,384; int8 is 8,256. A float32 copy of the routing slots is 16 KiB per passage.

The vendor’s GPU figures (a whole query at 43 ms, rerank 2.9 ms, on one RTX 5090 over 8.8 million passages) are in the [v1.3 post](https://breadbowl.ai/blog/breadbowl-embed-v1-3/). They are not the CPU gate and they are not logos-ml results.

If Python selects BreadBowl, the LogosDB store is dim 256, `DIST_COSINE`, **16 routing rows per passage**. Value slots live in a safetensors sidecar keyed by passage id. They are not written into HNSW and they are not L2-normalized. A query encodes to 16 routing slots, `search_batch` runs those 16 queries, and `model.score` reranks the shortlist. `maxElements` counts slots. One workspace binds one model. Opening a 384-d ONNX store with a 256-d BreadBowl manifest fails.

**ONNX compatibility test, which is the only way BreadBowl may enter Node.** A fixed 8-text fixture, Python float32, `batch_size=1`, against the ONNX session in `onnxruntime-node`. Max absolute difference on `routing` and on `value` ≤ 1e-4, and the argsort of `combined` matches. The measured max absolute difference is written by the test. Until that test exists and passes, Node must not load BreadBowl, must not spawn Python, and must not call the hosted HTTP SDK for local inference.

CLIP for images stays a separate workspace and a separate manifest. It is not BreadBowl.

### 3.8 Q-learning

State cells are append-only rows. Q and visit counts are `qtable.f32` (header, then `Q[id][a]` and `N[id][a]`), updated by temp file, fsync, and rename. They do not call `update()`. The online step uses `search_filtered` with `k = 8` and `min_score`. The Bellman update and ε / UCB stay in the library (MFEC, [arXiv:1606.04460](https://arxiv.org/abs/1606.04460); NEC, [arXiv:1703.01988](https://arxiv.org/abs/1703.01988)). `sweep()` is `search_batch` over the transition log. The policy RNG is seeded and stored in the agent manifest. The acceptance bench is a coordinate gridworld and does not load an embedding model (section 5).

### 3.9 What the libraries call

```ts
await db.search(vec, { k: 15, allow: ids, minScore: 0.4 });
await db.searchBatch(matrix, { k: 10 });
await db.getMany(ids);
```

```python
hits = db.search(q, k=15, allow=ids, min_score=0.4)  # GIL released
ids, scores = db.search_batch(Q, k=10)
vecs = db.get_many(ids)
```

Recommend is a decayed profile vector, a deny-set of seen ids, and MMR in the library. Qdrant’s `average_vector` strategy is that same shape ([Explore](https://qdrant.tech/documentation/search/explore/)). On the Python BreadBowl path the profile is 16 routing slots plus value slots, and the deny-set is passage ids expanded to their 16 row ids.

## 4. Security

`logosdb_open` does not confine paths. It creates the directory it is given. MCP confines `logosdb_index_file`; the core does not. `export_ndjson`, `import_ndjson`, and `compact` take caller paths. `logos-ml` `realpath`s the workspace, rejects a symlink that escapes it, and holds `flock` on `workspace.lock`. Core exclusive lock stays opt-in until 2.0.0, because two processes can open one directory today.

There is no inter-process lock in the core. Two writers can corrupt the WAL and the index. HNSW stores a copy of each vector and `vectors.bin` stores another. The existing fuzzer parses JSON with a 256 KiB cap (`tools/fuzz_jsonl_metadata.cpp`) and does not feed the WAL, `meta.jsonl`, or NDJSON import.

| Threat | Stop |
|---|---|
| Huge `k` or batch `n` | Caps on the new APIs only: `k ≤ 4096`, `n ≤ 65536`, `candidate_k ≤ 100000`, `ef_search ≤ 4096` |
| Id filter past `count()` | Reject before the bitmap. Bitmap size is `max_elements` |
| Host callback inside the walk | Not offered |
| JSON envelope in C | Parsed in the library into a known schema |
| Multi-GB text in `meta.jsonl` | Library cap. Optional core `max_text`, default unlimited |
| Path escape | Library realpath jail. Core paths are trusted |
| Two processes | Library `flock`. Core `logosdb_options_set_exclusive`, default off |
| Crash mid-write | WAL plus `sync` for the DB. Keymap, manifest, Q table, and value sidecar use temp + fsync + rename |
| `update` filling `maxElements` | Library avoids `update` for cluster ids and Q. `replace` and `compact` are the tools |
| Model supply chain | Manifest sha256. ONNX Runtime with custom ops disabled if the loaded API allows it. BreadBowl safetensors only. No pickle ([pickle](https://docs.python.org/3/library/pickle.html)) |
| Non-determinism | hnswlib seed stays 100. k-means and ε use a stored seed. BreadBowl encode bench uses `batch_size=1` |
| Mmap use-after-free | Bindings copy |
| Node loading BreadBowl by shelling out | Forbidden. The Node package has no Python dependency for inference |

Fuzz targets for 1.9.0: one NDJSON line, one `meta.jsonl` line, a `logosdb_id_filter_t` with random ids, and a truncated `vectors.bin` header. Keep the 256 KiB cap.

## 5. Benchmarks and the model-selection gate

Every classical ML capability ships with a lightweight CPU bench. Small public data. A few minutes, not a GPU suite. The bench writes a JSON file. **No number is checked in until that run exists.** Thresholds below are pass/fail rules, not measurements. Vendor GPU timings are not accepted as results.

The 100k run from the original plan is optional (`--full`) and is not required to close an issue.

### 5.1 Shared fixtures

| Bench | Data | Baseline | Metrics |
|---|---|---|---|
| Classifier | scikit-learn `fetch_20newsgroups`, categories `alt.atheism`, `comp.graphics`, `sci.med`, `soc.religion.christian`, `remove=('headers','footers','quotes')`, at most 400 documents per class, `train_test_split` `test_size=0.25`, `random_state=42` | `TfidfVectorizer(max_features=20000)` + `LogisticRegression`, and `NearestCentroid` | accuracy, macro-F1, wall time |
| Clustering | the same texts, `k=4` | `KMeans(n_init=10, random_state=42)` on L2-normalized TF-IDF | ARI, NMI, wall time |
| Topics | the same texts | `NMF(n_components=10, random_state=42)` on TF-IDF, top-10 terms; plus TF-IDF + `KMeans(k=10)` + c-TF-IDF as the lightweight BERTopic-style control. Full BERTopic is not required | document-level NPMI of the top-10 terms, topic diversity (unique terms / `10 * n_topics`), wall time |
| Recommender | GroupLens MovieLens 100K, official `u1.base` / `u1.test`. Item text is the title in `u.item` | popularity by training support; item-item cosine `NearestNeighbors` `k=20` | Recall@10, NDCG@10, wall time |
| Scoring | STS Benchmark **development** split (public labels, 1,500 pairs). Anomaly: hold out `sci.med`, equal samples of the other three categories | STS: TF-IDF cosine Spearman. Anomaly: `IsolationForest(random_state=42)` on TF-IDF | Spearman, AUROC, wall time |
| Q-learning | deterministic 5×5 grid in the bench. Start `(0,0)`, goal `(4,4)`, one blocked cell, step −1, goal +10, max 50 steps. No embedding model | tabular Q, `α=0.1`, `γ=0.95`, `ε=0.1`, seed 0, 200 train episodes | mean return over 20 greedy eval episodes; episodes until eval return is within 1.0 of tabular |
| Core search | synthetic: 10,000 L2-normalized float32 vectors, dim 128, seed 42, 100 queries. Ground truth is brute force | the same index, unfiltered vs filtered | recall@10, p50, p95 |

Each ML bench must finish in under 10 minutes on CPU after the model files are cached. The core bench must finish in under 5 minutes. The gridworld must finish in seconds. Download time is reported separately and is not part of the compute limit.

Core acceptance, from the run, not from this document:

- Unfiltered recall@10 and p50/p95.
- Allow-set at 10% of ids and at 1% of ids: recall@10 and p50/p95.
- Exact-scan branch versus brute force of the allow-set: recall 1.0 and scores within 1 ulp of the public score.
- `search_batch` of 100 queries versus 100 `search` calls: both wall times.
- `get_many` of 100 ids versus 100 `get` calls: both wall times.
- `min_score` above every hit returns zero rows.

### 5.2 Model-selection gate

Run once, on CPU, and write `bench/model-gate.json` ([#200](https://github.com/jose-compu/logosdb/issues/200)). Candidates that have no ONNX file are skipped, not bridged through Python.

**Speed fixture.** 64 passages of about 128 tokens and 32 queries, one process.

- BreadBowl passage encode uses `batch_size=1` and float32. ONNX embedders use batch 32.
- Record p50, p95, and passages/sec for each embedder.
- **Speed fail:** BreadBowl passage-encode p50 is greater than 10× the fastest ONNX embedder’s p50 on that fixture.
- Rerank 100 candidate pairs. Record p50 for BreadBowl `model.score` and for each ONNX cross-encoder.
- **Rerank speed fail:** BreadBowl `model.score` p50 is greater than the fastest ONNX cross-encoder’s p50.

**Quality.** Run section 5.1 with each speed-eligible embedder. BreadBowl’s single-vector reduction, used only for classifier, clustering, topics, and STS, is the mean of the 16 L2-normalized routing slots, then L2-normalized again. Recommender and any retrieval number use the real 16-slot search plus `model.score`, not the mean. Record every metric. Do not invent one.

**Quality fail** if BreadBowl is worse than the best alternative by more than:

| Metric | Absolute margin |
|---|---|
| Classifier macro-F1 | 0.02 |
| Clustering ARI | 0.02 |
| Topics NPMI | 0.02 |
| Recommender NDCG@10 | 0.01 |
| STS-B Spearman | 0.02 |
| Anomaly AUROC | 0.02 |
| Reranked NDCG@10 vs best cross-encoder | 0.01, and the reranked list must be at least the unreranked list |

**Who becomes the default.**

1. Node always takes an ONNX embedder and an ONNX reranker. BreadBowl is not eligible on Node unless the ONNX match test in section 3.7 has passed. That test has not passed, because no ONNX export ships with v1.3.
2. The default embedder on Node and Python is MiniLM. Another ONNX candidate replaces it only if it beats MiniLM by more than 0.02 absolute on each of macro-F1, ARI, and Spearman in the same run.
3. The reranker is the ONNX cross-encoder with the higher NDCG@10, or none if both rerankers fail to beat the unreranked list. BreadBowl `model.score` is available only with the BreadBowl extra.
4. BreadBowl stays an optional Python extra with its flags recorded. It is not imported by the Node package and not downloaded by default.

The manifest records `runtime: "onnx"` or `runtime: "breadbowl"`, the Hub repo, the revision, and the sha256 copied from the downloaded manifest. The Node open path rejects `runtime: "breadbowl"`.

## 6. Versioned roadmap

Issue titles below are the filing list. Existing issues are linked and must not be duplicated. Labels: `core`, `nodejs`, `python`, `logos-ml`, `security`, `testing`, `build/ci`, `performance`, `benchmark`, or `breaking` as named, plus `milestone: <version>`. Shipped milestones are short and link their release.

### 1.6.0, shipped 2026-11-25: BreadBowl-Embed slots (opt-in)

[Release v1.6.0](https://github.com/jose-compu/logosdb/releases/tag/v1.6.0). Optional 16 routing rows per passage (256-d), SciFact benchmark script, [docs/breadbowl-embed.md](breadbowl-embed.md). Default embedder path stays MiniLM.

### 1.7.0, shipped 2026-11-26: search primitives

[Release v1.7.0](https://github.com/jose-compu/logosdb/releases/tag/v1.7.0). Closes [#134](https://github.com/jose-compu/logosdb/issues/134), [#136](https://github.com/jose-compu/logosdb/issues/136), [#144](https://github.com/jose-compu/logosdb/issues/144). Results: `benchmarks/core/results/search_primitives.json`.

### 1.8.0, shipped 2026-11-27: bindings and auto-growing capacity

[Release v1.8.0](https://github.com/jose-compu/logosdb/releases/tag/v1.8.0). Closes [#186](https://github.com/jose-compu/logosdb/issues/186), [#165](https://github.com/jose-compu/logosdb/issues/165), [#140](https://github.com/jose-compu/logosdb/issues/140), [#137](https://github.com/jose-compu/logosdb/issues/137), [#141](https://github.com/jose-compu/logosdb/issues/141). Ships with `logosdb-mcp-server` 1.4.7.

### 1.8.1, shipped 2026-12-08: MCP and docs

[Release v1.8.1](https://github.com/jose-compu/logosdb/releases/tag/v1.8.1). Closes [#192](https://github.com/jose-compu/logosdb/issues/192), [#193](https://github.com/jose-compu/logosdb/issues/193). MCP Codex workspace root [#191](https://github.com/jose-compu/logosdb/issues/191) ships in `logosdb-mcp-server` 1.4.9 (npm); no core on-disk change.

### 1.9.0, shipped 2026-12-13: faster filtered search and verification

[Release v1.9.0](https://github.com/jose-compu/logosdb/releases/tag/v1.9.0). Closes [#194](https://github.com/jose-compu/logosdb/issues/194), [#195](https://github.com/jose-compu/logosdb/issues/195), [#196](https://github.com/jose-compu/logosdb/issues/196). Result: `benchmarks/core/results/filter_bitmap.json`. `logosdb-mcp-server` 1.4.9.

### 1.10.0, shipped 2026-12-14: search quality and tuning

[Release v1.10.0](https://github.com/jose-compu/logosdb/releases/tag/v1.10.0). Closes [#197](https://github.com/jose-compu/logosdb/issues/197) (runtime and per-query `ef_search`, cap 4096), [#198](https://github.com/jose-compu/logosdb/issues/198) (`logosdb_stats_ex`, capacity and compact hint), [#209](https://github.com/jose-compu/logosdb/issues/209) (default `ef_search` **1600** after 100k recall sweep). `logosdb-mcp-server` 1.4.10.

### 1.11.0, in progress: hardening

Label: `milestone: 1.11.0`.

**[#166](https://github.com/jose-compu/logosdb/issues/166): cap `candidate_k` and `ef_search` on the new search APIs (and any remaining uncapped paths besides legacy `search`).**

**[#167](https://github.com/jose-compu/logosdb/issues/167): fuzz NDJSON, `meta.jsonl` lines, filter structs, and a truncated storage header.**

**[#168](https://github.com/jose-compu/logosdb/issues/168): optional `max_text` and exclusive `flock`, both default off.**

**[#169](https://github.com/jose-compu/logosdb/issues/169): expose HNSW `random_seed`, default 100, without changing the constructor default.**

**[#111](https://github.com/jose-compu/logosdb/issues/111): finish the Python integration-adapter security audit.**

### 1.12.0, planned: platform and integrations

Label: `milestone: 1.12.0`.

**[#203](https://github.com/jose-compu/logosdb/issues/203): Neuralese memory storage for model latent vectors without text.**

**[#123](https://github.com/jose-compu/logosdb/issues/123): Python `VectorClient` (upsert, query, fetch, delete, stats).**

**[#125](https://github.com/jose-compu/logosdb/issues/125): LangChain adapter with persisted ids and metadata.**

**[#126](https://github.com/jose-compu/logosdb/issues/126): LlamaIndex adapter with `get()` and filters.**

**[#127](https://github.com/jose-compu/logosdb/issues/127): LangChain.js `VectorStore`.**

### Later (unscheduled)

No `milestone:` label yet. Target after 1.11.0 hardening unless reprioritized.

**[#143](https://github.com/jose-compu/logosdb/issues/143): durable external-key sidecar `keys.bin`.**

**[#170](https://github.com/jose-compu/logosdb/issues/170): `logosdb_replace` overwrites one id in place.**

**[#171](https://github.com/jose-compu/logosdb/issues/171): optional `payload.bin` for label, `y`, and tag bits.**

**[#199](https://github.com/jose-compu/logosdb/issues/199): scheduled benchmark run that fails on a regression of the core search numbers.**

### 2.0.0, conditional: default flips and in-place `update`

Ship **2.0.0** only if all four behavior changes in [#172](https://github.com/jose-compu/logosdb/issues/172) are accepted. Otherwise stop at 1.12.x.

**Core vs bindings.** Breaking changes live in `include/logosdb/logosdb.h` and the on-disk contract. Bindings follow the C API. `logos-ml` stays a separate library and CLI in this repo until a future split.

**Planned breaks (all four required).**

1. `logosdb_search` and `logosdb_search_ts_range` reject `k` above `LOGOSDB_FILTER_MAX_K` (4,096).
2. Timestamp range search skips empty timestamps by default (today opt-in via `skip_empty_ts`).
3. `logosdb_open` takes an exclusive filesystem lock by default (today opt-in).
4. `logosdb_update` overwrites in place and returns the same id (today delete+put). Migration: `logosdb_update_new_id` keeps today’s behavior; `compact` can rewrite a directory.

**Exit criteria.** No open **Later** issue blocks a flip that depends on it (`keys.bin` / `replace` are not required for the four defaults). Lightweight benchmarks in section 5 still pass. README and `SECURITY.md` document migration. A 2.0.0 release note lists every default change.

Label: `milestone: 2.0.0`. Label: `breaking`.

### `logos-ml` (this repository, label `logos-ml`)

**[#200](https://github.com/jose-compu/logosdb/issues/200): model gate script (`bench/model-gate.json`); MiniLM default, BreadBowl opt-in measured only.** Milestone: `logos-ml 0.1.0`.

**[#173](https://github.com/jose-compu/logosdb/issues/173): workspace, manifest, ONNX embedder, envelope, keymap, lock (Node ESM).** Milestone: `logos-ml 0.1.0`.

**[#174](https://github.com/jose-compu/logosdb/issues/174): classifier.** Milestone: `logos-ml 0.2.0`.

**[#175](https://github.com/jose-compu/logosdb/issues/175): clustering (spherical k-means, kNN graph).** Milestone: `logos-ml 0.3.0`.

**[#176](https://github.com/jose-compu/logosdb/issues/176): topics (c-TF-IDF, MMR; UMAP/HDBSCAN under the row cap).** Milestone: `logos-ml 0.4.0`.

**[#177](https://github.com/jose-compu/logosdb/issues/177): recommender (decayed profile, deny-set, MMR).** Milestone: `logos-ml 0.5.0`.

**[#178](https://github.com/jose-compu/logosdb/issues/178): scoring.** Milestone: `logos-ml 0.6.0`.

**[#179](https://github.com/jose-compu/logosdb/issues/179): CLI and lightweight `eval` bench.** Milestone: `logos-ml 0.7.0`.

**[#180](https://github.com/jose-compu/logosdb/issues/180): Q-learning agent and `qtable.f32` sidecar.** Milestone: `logos-ml 0.8.0`.

**[#181](https://github.com/jose-compu/logosdb/issues/181): Python package with the same algorithms on NumPy.** Milestone: `logos-ml 0.9.0 (Python)`.

Every `logos-ml` milestone ships the section 5.1 bench for that capability. Node publishes without Python or BreadBowl dependencies.

### Unsorted

Open issues with no `milestone:` label (not in a version section above).

**[#182](https://github.com/jose-compu/logosdb/issues/182): umbrella tracking issue for this roadmap.**

**[#186](https://github.com/jose-compu/logosdb/issues/186): auto-grow HNSW capacity (shipped in 1.8.0; issue still open).**

**[#137](https://github.com/jose-compu/logosdb/issues/137), [#140](https://github.com/jose-compu/logosdb/issues/140), [#141](https://github.com/jose-compu/logosdb/issues/141), [#165](https://github.com/jose-compu/logosdb/issues/165): shipped in 1.8.0; GitHub issues still open with `milestone: 1.8.0`.**

**[#124](https://github.com/jose-compu/logosdb/issues/124): HTTP data plane (out of scope for this roadmap).**

**[#122](https://github.com/jose-compu/logosdb/issues/122): fetch-by-id (`logosdb_get`) documentation gap.**

**[#133](https://github.com/jose-compu/logosdb/issues/133): post-1.2.0 logos-ml API / Node gaps.**

**[#113](https://github.com/jose-compu/logosdb/issues/113), [#114](https://github.com/jose-compu/logosdb/issues/114): collaboration requests.**

**[#115](https://github.com/jose-compu/logosdb/issues/115), [#116](https://github.com/jose-compu/logosdb/issues/116): release hygiene for older 1.x tags.**

**[#118](https://github.com/jose-compu/logosdb/issues/118), [#119](https://github.com/jose-compu/logosdb/issues/119): documentation FAQs and examples index.**

[#124](https://github.com/jose-compu/logosdb/issues/124) stays out of scoped work until library and CLI land. Library and CLI come first.

## 7. Open questions only the owner can answer

1. Production languages. The benches are English. A multilingual corpus selects `multilingual-e5-small` as an ONNX candidate, not as an unmeasured default.
2. Corpus size and whether passages are long enough to hit BreadBowl’s 384-token cap. That sizes `maxElements` (×16 if Python selects BreadBowl).
3. Whether 2.0.0 should flip the four defaults in section 6.
4. Whether `logosdb_replace` and `keys.bin` should exist in core, or the library keymap is enough permanently.
5. Reward and action set for the first text Q agent. The gridworld acceptance test does not need that answer.
6. Whether a later BreadBowl ONNX export is in scope. Until the section 3.7 match test passes, Node does not wait on it.

## 8. Answers to the original plan’s questions

**MiniLM versus multilingual-e5.** MiniLM is the default. The gate in section 5.2 replaces it only on a measured win by the stated margins. bge-small and e5-small are the candidates. English benches do not by themselves select e5.

**BreadBowl.** Opt-in on Python only, never downloaded by default. Not a Node backend. The published toolkit has no ONNX runtime, so the native-compatibility test is unmet.

**Corpus size.** Unknown. kNN-graph through `search_batch` is the large path. UMAP+HDBSCAN is the small path. The cutoff is whatever the bench records.

**Library and CLI, or HTTP.** Library and CLI. [#124](https://github.com/jose-compu/logosdb/issues/124) stays a later product decision.

**TypeScript or JS.** TypeScript for the Node library and the CLI, compiled to ESM.

**Native APIs first, or ship on workarounds.** Done. 1.7.0 through 1.10.0 shipped the search, binding, and tuning APIs `logos-ml` needs. `logos-ml` 0.3 (kNN graph) and Python BreadBowl retrieval can start on native APIs. 1.11.0 hardening runs in parallel and does not block them. The classifier does not need BreadBowl.

**First Q environment.** The 5×5 gridworld against tabular Q. MIND clicks are a later offline eval, not the acceptance bench.

## Sources

- Vendored hnswlib filter and batch search: `third_party/hnswlib/hnswlib/hnswalg.h`, [Python filter example](https://github.com/nmslib/hnswlib/blob/master/examples/python/example_filter.py)
- [USearch filtered search](https://www.unum.cloud/docs/usearch/python/filtered-search.md), [USearch](https://unum-cloud.github.io/USearch/)
- [Qdrant filtering](https://qdrant.tech/documentation/search-design/vector-search-filtering/), [Qdrant explore](https://qdrant.tech/documentation/search/explore/)
- [LanceDB vector search](https://docs.lancedb.com/oss/v0-41-0/search/vector-search), [Milvus filtered search](https://milvus.io/docs/filtered-search.md)
- [FAISS search parameters](https://github.com/facebookresearch/faiss/wiki/Setting-search-parameters-for-one-query), [FAISS k-means](https://github.com/facebookresearch/faiss/wiki/K%E2%80%90means-clustering)
- [scikit-learn k-means](https://scikit-learn.org/stable/modules/clustering.html#k-means), [20 newsgroups loader](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_20newsgroups.html)
- [BERTopic algorithm](https://maartengr.github.io/BERTopic/algorithm/algorithm.html), [hdbscan#403](https://github.com/scikit-learn-contrib/hdbscan/issues/403)
- [transformers.js](https://github.com/huggingface/transformers.js), [node-addon-api AsyncWorker](https://github.com/nodejs/node-addon-api/blob/main/doc/async_worker.md)
- [BreadBowl-Embed README](https://github.com/BreadBowlAI/breadbowl-embed), [v1.3 model card](https://huggingface.co/dotproductx/breadbowl-embed-v1.3), [v1.3 post](https://breadbowl.ai/blog/breadbowl-embed-v1-3/)
- [sqlite-vec#277](https://github.com/asg017/sqlite-vec/pull/277)
- MovieLens 100K: [GroupLens](https://grouplens.org/datasets/movielens/100k/)
- STS Benchmark development labels: [SemEval-2017 STS](https://aclanthology.org/S17-2001/)
- [Python pickle](https://docs.python.org/3/library/pickle.html)
