#ifndef LOGOSDB_H
#define LOGOSDB_H

#include <stddef.h>
#include <stdint.h>

#define LOGOSDB_VERSION_MAJOR 1
#define LOGOSDB_VERSION_MINOR 14
#define LOGOSDB_VERSION_PATCH 0
#define LOGOSDB_VERSION_STRING "1.14.0"

/* Distance metrics for vector similarity search */
#define LOGOSDB_DIST_IP 0     /* Inner product (default, requires L2-normalized vectors) */
#define LOGOSDB_DIST_COSINE 1 /* Cosine similarity (auto-normalizes vectors) */
#define LOGOSDB_DIST_L2 2     /* Euclidean distance (L2 space) */

/* Storage data types for reduced-precision vector storage */
#define LOGOSDB_DTYPE_FLOAT32 0 /* 4 bytes per dimension (default) */
#define LOGOSDB_DTYPE_FLOAT16 1 /* 2 bytes per dimension, ~50% smaller */
#define LOGOSDB_DTYPE_INT8 2    /* 1 byte per dimension, ~75% smaller */

#ifdef __cplusplus
extern "C"
{
#endif

    /* ── Opaque handles ────────────────────────────────────────────────── */

    typedef struct logosdb_t logosdb_t;
    typedef struct logosdb_options_t logosdb_options_t;
    typedef struct logosdb_search_result_t logosdb_search_result_t;
    typedef struct logosdb_row_t logosdb_row_t;

    /* ── Options ───────────────────────────────────────────────────────── */

    logosdb_options_t* logosdb_options_create(void);
    void logosdb_options_destroy(logosdb_options_t* opts);

    void logosdb_options_set_dim(logosdb_options_t* opts, int dim);
    void logosdb_options_set_max_elements(logosdb_options_t* opts, size_t n);

    /* 0 = no hard cap (default). A positive value is the maximum HNSW slot count.
     * On a new database, max_elements must be <= max_capacity when max_capacity > 0.
     * Not stored. Pass it again on every open. */
    void logosdb_options_set_max_capacity(logosdb_options_t* opts, size_t n);

    void logosdb_options_set_ef_construction(logosdb_options_t* opts, int ef);
    void logosdb_options_set_M(logosdb_options_t* opts, int M);
    void logosdb_options_set_ef_search(logosdb_options_t* opts, int ef);

    /* Set distance metric for vector similarity.
     *   metric: one of LOGOSDB_DIST_IP, LOGOSDB_DIST_COSINE, or LOGOSDB_DIST_L2
     *           (default is LOGOSDB_DIST_IP)
     *
     * For LOGOSDB_DIST_IP: vectors must be L2-normalized by caller.
     * For LOGOSDB_DIST_COSINE: vectors are automatically L2-normalized on put/search.
     * For LOGOSDB_DIST_L2: Euclidean distance is used (lower is more similar).
     *
     * The distance metric is persisted in the index file and must match on reopen.
     * Returns 0 on success, -1 on invalid metric. */
    int logosdb_options_set_distance(logosdb_options_t* opts, int metric);

    /* Set storage data type for reduced-precision vector storage.
     *   dtype: one of LOGOSDB_DTYPE_FLOAT32, LOGOSDB_DTYPE_FLOAT16, or LOGOSDB_DTYPE_INT8
     *          (default is LOGOSDB_DTYPE_FLOAT32)
     *
     * This affects how vectors are stored on disk:
     * - FLOAT32: Full precision, 4 bytes per dimension
     * - FLOAT16: Half precision, 2 bytes per dimension (~50% smaller)
     * - INT8:    8-bit quantized, 1 byte per dimension (~75% smaller)
     *
     * Vectors are always dequantized to float32 for HNSW search.
     * The dtype is persisted in the storage file and must match on reopen.
     * Returns 0 on success, -1 on invalid dtype. */
    int logosdb_options_set_dtype(logosdb_options_t* opts, int dtype);

    /* Maximum stored text bytes per row. 0 = unlimited (default). Not persisted;
     * pass the same value on every open. Oversize puts/updates/batch rows fail
     * before any write for that row. */
    void logosdb_options_set_max_text(logosdb_options_t* opts, size_t max_bytes);

    /* When non-zero, take an exclusive filesystem lock on the database directory
     * for the lifetime of the handle (default off). A second opener with this
     * option set fails with a clear error. No lock when off (current behavior). */
    void logosdb_options_set_exclusive(logosdb_options_t* opts, int exclusive);

    /* HNSW graph construction RNG seed (default 100, hnswlib default). Not persisted;
     * pass the same value when creating a new index. Ignored when loading an existing
     * index from disk. Affects index topology only, not the public score formula. */
    void logosdb_options_set_random_seed(logosdb_options_t* opts, size_t seed);

    typedef struct logosdb_producer_t
    {
        const char* model_id;
        const char* point;
        int dim;
        int dtype; /* LOGOSDB_DTYPE_FLOAT32 or LOGOSDB_DTYPE_FLOAT16 */
    } logosdb_producer_t;

    /* Optional Neuralese producer tag written as `{db_dir}/producer.json` when a database is
     * created with a producer (v=1 JSON: model_id, point, dim, dtype). Absence means a pre-1.12.0
     * database; existing directories without this file open unchanged. */
    int logosdb_options_set_producer(logosdb_options_t* opts, const logosdb_producer_t* producer);
    /* NULL clears. Returns 0, or -1 if dtype/lengths are illegal. Copies the strings. */

    int logosdb_producer_get(const logosdb_t* db,
                             char* model_id,
                             size_t model_id_cap,
                             char* point,
                             size_t point_cap,
                             int* dim,
                             int* dtype);
    /* 0 = no tag, 1 = written, -1 = buffer too small or null db. */

    int
    logosdb_check_producer(const logosdb_t* db, const logosdb_producer_t* producer, char** errptr);
    /* 0 match, -1 mismatch (*errptr allocated). */

    /* ── Lifecycle ─────────────────────────────────────────────────────── */

    logosdb_t* logosdb_open(const char* path, const logosdb_options_t* opts, char** errptr);
    void logosdb_close(logosdb_t* db);

    /* Flush WAL, persist index, and fsync vector + metadata stores (point-in-time
     * durability for file-level backup). Holds the database mutex while flushing.
     * Returns 0 on success, -1 on error (*errptr allocated on failure). */
    int logosdb_sync(logosdb_t* db, char** errptr);

    /* ── Observability (#82) ───────────────────────────────────────────── */

    typedef struct logosdb_stats_t
    {
        uint64_t rows_total;
        uint64_t rows_live;
        uint64_t tombstones;
        uint64_t index_elements;
        uint64_t wal_pending;
        int distance_metric;
        int storage_dtype;
        uint64_t put_success;
        uint64_t put_failed;
        uint64_t put_batch_success;
        uint64_t put_batch_failed;
        uint64_t search_success;
        uint64_t search_failed;
        uint64_t search_ts_success;
        uint64_t search_ts_failed;
        uint64_t delete_success;
        uint64_t delete_failed;
        uint64_t update_success;
        uint64_t update_failed;
        uint64_t sync_calls;
        uint64_t index_capacity;
        uint64_t max_capacity; /* 0 = none; open-time option, not stored */
        uint64_t grow_events;
        uint64_t last_grow_ms;
        double tombstone_ratio; /* tombstones / rows_total, 0 when rows_total is 0 */
        int compact_hint;       /* 1 when tombstone_ratio > 0.3 */
        int ef_search;          /* stored beam, not a per-query override */
    } logosdb_stats_t;

    /* 1.9.0 callers: pass this to logosdb_stats_ex to avoid writing capacity fields. */
#define LOGOSDB_STATS_V1_BYTES ((size_t)offsetof(logosdb_stats_t, index_capacity))
    /* Alias for LOGOSDB_STATS_V1_BYTES. */
#define LOGOSDB_STATS_V0_BYTES LOGOSDB_STATS_V1_BYTES

    /* Snapshot counters and store health into *out. Only writes fields that fit in out_bytes.
     * Returns 0 on success, -1 if db or out is NULL or out_bytes is 0. */
    int logosdb_stats_ex(const logosdb_t* db, logosdb_stats_t* out, size_t out_bytes);

    /* Snapshot counters and store health fields into *out (unchanged if db or out is NULL). */
    void logosdb_stats(const logosdb_t* db, logosdb_stats_t* out);

    /* ── Compaction (#81) ─────────────────────────────────────────────── */

    /* Copy live rows from src_path into an empty dst_path database (same dim, distance,
     * dtype as src). Rebuilds dense vector/metadata/index files; tombstones are dropped.
     * Returns 0 on success, -1 on error (*errptr set). dst_path must be missing or empty. */
    int logosdb_compact(const char* src_path, const char* dst_path, char** errptr);

    /* ── Write ─────────────────────────────────────────────────────────── */

    uint64_t logosdb_put(logosdb_t* db,
                         const float* embedding,
                         int dim,
                         const char* text,
                         const char* timestamp,
                         char** errptr);

    /* Batch insert of N vectors. More efficient than N separate logosdb_put calls.
     *   embeddings: flattened (n x dim) float array
     *   texts, timestamps: arrays of n pointers (may be NULL)
     *   out_ids: pre-allocated array of size n to receive assigned row ids
     *
     * Returns 0 on success, -1 on error (partial insert may have occurred).
     * On error, *errptr is set to a newly-allocated message that the caller
     * must free(). */
    int logosdb_put_batch(logosdb_t* db,
                          const float* embeddings,
                          int n,
                          int dim,
                          const char* const* texts,
                          const char* const* timestamps,
                          uint64_t* out_ids,
                          char** errptr);

    /* Mark the row with the given id as deleted. The vector bytes remain on
     * disk but the row is excluded from search results and future `raw_vectors`
     * bulk views (logosdb_count_live reflects live rows only).
     *
     * Returns 0 on success, -1 on error (id out of range, already deleted,
     * db not open). On error `*errptr` is set to a newly-allocated message
     * that the caller must free(). */
    int logosdb_delete(logosdb_t* db, uint64_t id, char** errptr);

    /* Replace the row with the given id. This is implemented as a
     * delete-then-put, so the returned id is NEW (not the original `id`).
     * Callers must update any stored references.
     *
     * Returns the new id on success, UINT64_MAX on error. */
    uint64_t logosdb_update(logosdb_t* db,
                            uint64_t id,
                            const float* embedding,
                            int dim,
                            const char* text,
                            const char* timestamp,
                            char** errptr);

    /* Overwrite one existing live row id in place (vector slot + HNSW element
     * for the same label) without consuming an extra max_elements slot or
     * increasing count(). Crash-safe via WAL + sync.
     * Rejects tombstoned or out-of-range ids.
     * If text is NULL, preserves existing text; if timestamp is NULL, preserves
     * existing timestamp. Pass "" to clear a field.
     * Returns 0 on success, -1 on error (*errptr allocated on failure). */
    int logosdb_replace(logosdb_t* db,
                        uint64_t id,
                        const float* embedding,
                        int dim,
                        const char* text,
                        const char* timestamp,
                        char** errptr);

    /* ── Experimental: external string keys (#143) ───────────────────────
     * Experimental API: on-disk sidecar format (keys.jsonl) may change
     * before 2.0.0. Absent file means old databases open unchanged. */

    /* Insert or update a row by external string key.
     * If key already maps to a live row id, updates that row in place via
     * replace semantics (reusing the slot without consuming max_elements).
     * Otherwise inserts a new row and binds key -> new_id.
     * Key must be non-NULL, non-empty, and <= 1024 bytes.
     * Returns the row id on success, UINT64_MAX on error. */
    uint64_t logosdb_upsert_by_key(logosdb_t* db,
                                   const char* key,
                                   const float* embedding,
                                   int dim,
                                   const char* text,
                                   const char* timestamp,
                                   char** errptr);

    /* Resolve an external key to its live row id.
     * Returns 1 if found (*out_id set), 0 if not found, -1 on error. */
    int logosdb_get_id_by_key(logosdb_t* db, const char* key, uint64_t* out_id, char** errptr);

    /* Fetch a live row by external string key.
     * Returns owned logosdb_row_t* (free with logosdb_row_free), or NULL on
     * not-found / error (*errptr set). */
    logosdb_row_t* logosdb_get_by_key(logosdb_t* db, const char* key, char** errptr);

    /* Delete a live row by external string key and unbind the key.
     * Returns 0 on success, -1 on error (key not found, null db, etc.). */
    int logosdb_delete_by_key(logosdb_t* db, const char* key, char** errptr);

    /* ── Experimental: optional payload.bin (#171) ───────────────────────
     * Fixed per-row record (label, y, tag_bits, flags) indexed by row id.
     * Absent payload.bin means no payload predicate and old databases open unchanged. */

#define LOGOSDB_PAYLOAD_FLAG_PRESENT 0x01u

    typedef struct logosdb_payload_t
    {
        uint32_t label;
        float y;
        uint64_t tag_bits;
        uint8_t flags;
        uint8_t reserved[7];
    } logosdb_payload_t;

    /* Set payload for an existing live row id (bounds-checked, durable write).
     * Sets LOGOSDB_PAYLOAD_FLAG_PRESENT in flags automatically.
     * Returns 0 on success, -1 on error. */
    int logosdb_set_payload(logosdb_t* db,
                            uint64_t id,
                            const logosdb_payload_t* payload,
                            char** errptr);

    /* Batch set payloads with a single durable temp + fsync + rename. */
    int logosdb_set_payload_batch(logosdb_t* db,
                                  const uint64_t* ids,
                                  const logosdb_payload_t* payloads,
                                  size_t n,
                                  char** errptr);

    /* Get payload for an existing live row id.
     * Returns 1 if payload is present (*out filled), 0 if no payload is set
     * (or payload.bin is absent), -1 on error (null db/out, out-of-range, deleted). */
    int logosdb_get_payload(logosdb_t* db, uint64_t id, logosdb_payload_t* out, char** errptr);

    /* Integer-only payload filter predicate for HNSW hot path (no JSON parsing). */
    typedef struct logosdb_payload_filter_t
    {
        int has_label; /* 1 to require payload.label == label */
        uint32_t label;
        uint64_t tag_bits_all;  /* require (payload.tag_bits & tag_bits_all) == tag_bits_all */
        uint64_t tag_bits_any;  /* if non-zero, require (payload.tag_bits & tag_bits_any) != 0 */
        uint64_t tag_bits_none; /* require (payload.tag_bits & tag_bits_none) == 0 */
        int ef_search;          /* 0 = database value; otherwise 1..LOGOSDB_EF_SEARCH_MAX */
    } logosdb_payload_filter_t;

    void logosdb_payload_filter_init(logosdb_payload_filter_t* f);

    /* Search with integer-only payload predicate directly on the HNSW hot path.
     * If payload.bin is absent and a predicate is active, returns 0 hits without failing.
     * If f is NULL or has no active constraints, behaves like logosdb_search. */
    logosdb_search_result_t* logosdb_search_payload(logosdb_t* db,
                                                    const float* query,
                                                    int dim,
                                                    int top_k,
                                                    const logosdb_payload_filter_t* f,
                                                    char** errptr);

    /* Fetch a live row by id (#122). Returns an owned result that the caller
     * must free with logosdb_row_free(). On error returns NULL and sets
     * *errptr (null db, id out of range, or tombstoned).
     *
     * The embedding pointer from logosdb_row_embedding() is dim float32 values
     * owned by the result (dequantized if storage dtype is float16/int8).
     * Text and timestamp pointers are NULL when the stored field is empty. */
    logosdb_row_t* logosdb_get(logosdb_t* db, uint64_t id, char** errptr);

    uint64_t logosdb_row_id(const logosdb_row_t* r);
    int logosdb_row_dim(const logosdb_row_t* r);
    const float* logosdb_row_embedding(const logosdb_row_t* r);
    const char* logosdb_row_text(const logosdb_row_t* r);
    const char* logosdb_row_timestamp(const logosdb_row_t* r);
    void logosdb_row_free(logosdb_row_t* r);

    /* ── Search ────────────────────────────────────────────────────────── */

    logosdb_search_result_t*
    logosdb_search(logosdb_t* db, const float* query, int dim, int top_k, char** errptr);

    /* Search with timestamp range filter.
     *   ts_from_iso8601: optional start timestamp (inclusive), NULL for no lower bound
     *   ts_to_iso8601:   optional end timestamp (inclusive), NULL for no upper bound
     *   candidate_k:     internal multiplier for post-filtering (e.g., 10x top_k)
     *
     * Returns top_k results that match both the vector similarity and timestamp range.
     * Uses post-filtering: fetches candidate_k results internally, filters by timestamp,
     * then returns the top_k that pass. Higher candidate_k improves recall but costs more.
     *
     * Timestamp format: ISO 8601 strings (e.g., "2025-01-01T00:00:00Z").
     * Comparison is lexicographic (string compare), which works correctly for ISO 8601.
     */
    logosdb_search_result_t* logosdb_search_ts_range(logosdb_t* db,
                                                     const float* query,
                                                     int dim,
                                                     int top_k,
                                                     const char* ts_from_iso8601,
                                                     const char* ts_to_iso8601,
                                                     int candidate_k,
                                                     char** errptr);

    logosdb_search_result_t* logosdb_search_ts_range_ex(logosdb_t* db,
                                                        const float* query,
                                                        int dim,
                                                        int top_k,
                                                        const char* ts_from_iso8601,
                                                        const char* ts_to_iso8601,
                                                        int candidate_k,
                                                        int skip_empty_ts,
                                                        char** errptr);

    /* Current HNSW slot capacity (after any growth). 0 if db is NULL. */
    size_t logosdb_index_capacity(const logosdb_t* db);

    /* Runtime HNSW query beam (1..LOGOSDB_EF_SEARCH_MAX). Not stored in the index file. */
    int logosdb_set_ef_search(logosdb_t* db, int ef, char** errptr);

#define LOGOSDB_EF_SEARCH_MAX 4096
#define LOGOSDB_FILTER_MAX_K 4096
#define LOGOSDB_CANDIDATE_K_MAX 100000
#define LOGOSDB_SEARCH_BATCH_MAX_N 65536
#define LOGOSDB_EXACT_SCAN_MAX_IDS 4096
#define LOGOSDB_EXACT_SCAN_MAX_BYTES (10000u * 1024u) /* 10,000 KB */

    typedef struct logosdb_id_filter_t
    {
        const uint64_t* allow; /* NULL and n_allow == 0: every live id */
        size_t n_allow;
        const uint64_t* deny; /* NULL and n_deny == 0: deny nothing */
        size_t n_deny;
        float min_score;     /* NaN: no cut. Compared to SearchHit.score */
        int skip_empty_ts;   /* 0 or 1. 0 matches today's ts filter */
        const char* ts_from; /* NULL or ISO-8601, inclusive */
        const char* ts_to;
        int ef_search; /* 0 = database value; otherwise 1..LOGOSDB_EF_SEARCH_MAX */
    } logosdb_id_filter_t;

    void logosdb_id_filter_init(logosdb_id_filter_t* f);

    logosdb_search_result_t* logosdb_search_filtered(logosdb_t* db,
                                                     const float* query,
                                                     int dim,
                                                     int top_k,
                                                     const logosdb_id_filter_t* f,
                                                     char** errptr);

    int logosdb_search_batch(logosdb_t* db,
                             const float* queries,
                             int n,
                             int dim,
                             int k,
                             const logosdb_id_filter_t* f,
                             uint64_t* out_ids,
                             float* out_scores,
                             char** errptr);

    int logosdb_get_many(
        logosdb_t* db, const uint64_t* ids, size_t n, float* out, size_t out_cap, char** errptr);

    int logosdb_result_count(const logosdb_search_result_t* r);
    uint64_t logosdb_result_id(const logosdb_search_result_t* r, int i);
    float logosdb_result_score(const logosdb_search_result_t* r, int i);
    const char* logosdb_result_text(const logosdb_search_result_t* r, int i);
    const char* logosdb_result_timestamp(const logosdb_search_result_t* r, int i);
    void logosdb_result_free(logosdb_search_result_t* r);

    /* ── Info ──────────────────────────────────────────────────────────── */

    /* Total row count, including rows that have been marked deleted. */
    size_t logosdb_count(logosdb_t* db);

    /* Live row count: total rows minus rows marked deleted. */
    size_t logosdb_count_live(logosdb_t* db);

    /* Write live row ids into `out_ids` (length `cap`). On success sets
     * `*n_out` to the number written (≤ cap). Tombstoned rows are omitted.
     * If `cap` is smaller than the live count, returns -1 and sets `*n_out` to
     * the required capacity. Pass `out_ids == NULL` and `cap == 0` to query
     * `*n_out` only. Takes the same mutex as search and export. */
    int logosdb_live_ids(logosdb_t* db, uint64_t* out_ids, size_t cap, size_t* n_out);

    int logosdb_dim(logosdb_t* db);

    /* ── Bulk read (for tensor construction) ───────────────────────────── */

    const float* logosdb_raw_vectors(logosdb_t* db, size_t* n_rows, int* dim);

    /* Copy every stored row as float32 into `out` (`out_cap` floats).
     * Includes tombstone slots (decode either way). For float32 storage this
     * mirrors the mmap matrix; for float16/int8 each row is dequantized.
     * Returns 0 on success, -1 if `out` is too small (*n_out set to required
     * float count). Pass `out == NULL` and `out_cap == 0` to query size. */
    int
    logosdb_raw_vectors_decode(logosdb_t* db, float* out, size_t out_cap, size_t* n_rows, int* dim);

    /* ── Streaming import/export (#87) ─────────────────────────────────── */

    /* Stream live rows in [start_id, end_id_exclusive) to `out_path` as NDJSON,
     * one row per line:
     *   {"id":N,"vector":"<base64 float32 little-endian>","text":"...","timestamp":"..."}
     * Tombstoned rows are skipped. Pass end_id_exclusive == 0 to mean
     * "until vectors.n_rows()". Memory use is O(dim) per row.
     * Returns 0 on success, -1 on error (*errptr set). */
    int logosdb_export_ndjson(logosdb_t* db,
                              const char* out_path,
                              uint64_t start_id,
                              uint64_t end_id_exclusive,
                              char** errptr);

    /* Stream NDJSON from `in_path` into `db` with chunked, WAL-aware put_batch.
     *   chunk_size:    rows per batch (<=0 means default 1024). Bounds memory.
     *   checkpoint_path: optional file the importer rewrites after every flushed
     *                    chunk with {"byte_offset":N,"rows_imported":M,"sha1":...}.
     *                    Pass NULL to disable.
     *   resume:        if non-zero and `checkpoint_path` exists with a valid
     *                  byte_offset, the importer fseek()s past it before
     *                  reading. Use 0 for "always import from the start".
     * Returns 0 on success, -1 on error (*errptr set). Lines that fail to parse
     * are reported via *errptr and abort the import (any earlier chunks remain
     * durable in the WAL/store). */
    int logosdb_import_ndjson(logosdb_t* db,
                              const char* in_path,
                              int chunk_size,
                              const char* checkpoint_path,
                              int resume,
                              char** errptr);

    /* ── Vector utilities ──────────────────────────────────────────────── */

    /* Normalize `vec` in-place using L2 (Euclidean) norm.
     *   vec: pointer to float array (will be modified in place)
     *   dim: number of elements in vec
     *
     * Returns 0 on success, -1 if the input has zero norm (cannot normalize).
     * On zero norm, vec is left unchanged.
     *
     * Example:
     *   float vec[128] = { ... };
     *   if (logosdb_l2_normalize(vec, 128) == 0) {
     *       logosdb_put(db, vec, 128, "text", NULL, &err);
     *   }
     */
    int logosdb_l2_normalize(float* vec, int dim);

#ifdef __cplusplus
} /* extern "C" */
#endif

/* ── C++ convenience wrapper ───────────────────────────────────────── */

#ifdef __cplusplus
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace logosdb
{

struct Producer
{
    std::string model_id;
    std::string point;
    int dim = 0;
    int dtype = LOGOSDB_DTYPE_FLOAT32;
};

struct Options
{
    int dim = 0;
    size_t max_elements = 1000000;
    size_t max_capacity = 0;
    int ef_construction = 200;
    int M = 16;
    int ef_search = 1600;              /* 1 .. LOGOSDB_EF_SEARCH_MAX; out-of-range fails at open */
    int distance = LOGOSDB_DIST_IP;    /* IP, COSINE, or L2 */
    int dtype = LOGOSDB_DTYPE_FLOAT32; /* FLOAT32, FLOAT16, or INT8 */
    size_t max_text = 0;               /* 0 = unlimited */
    int exclusive = 0;                 /* non-zero = exclusive directory lock */
    size_t random_seed = 100;          /* HNSW construction seed (create only) */
    bool has_producer = false;
    Producer producer;
};

/* score: COSINE [-1,1], IP raw dot product, L2 = 1/(1+distance) in (0,1] */
struct SearchHit
{
    uint64_t id;
    float score;
    std::string text;
    std::string timestamp;
};

struct Row
{
    uint64_t id = 0;
    std::vector<float> embedding;
    std::string text;
    std::string timestamp;
};

class DB
{
  public:
    explicit DB(const std::string& path, const Options& opts = {})
    {
        logosdb_options_t* o = logosdb_options_create();
        if (opts.dim > 0)
            logosdb_options_set_dim(o, opts.dim);
        if (opts.max_elements > 0)
            logosdb_options_set_max_elements(o, opts.max_elements);
        if (opts.max_capacity > 0)
            logosdb_options_set_max_capacity(o, opts.max_capacity);
        if (opts.ef_construction > 0)
            logosdb_options_set_ef_construction(o, opts.ef_construction);
        if (opts.M > 0)
            logosdb_options_set_M(o, opts.M);
        if (opts.ef_search > 0)
            logosdb_options_set_ef_search(o, opts.ef_search);
        logosdb_options_set_distance(o, opts.distance);
        logosdb_options_set_dtype(o, opts.dtype);
        if (opts.max_text > 0)
            logosdb_options_set_max_text(o, opts.max_text);
        if (opts.exclusive)
            logosdb_options_set_exclusive(o, opts.exclusive);
        logosdb_options_set_random_seed(o, opts.random_seed);
        if (opts.has_producer)
        {
            logosdb_producer_t p{};
            p.model_id = opts.producer.model_id.c_str();
            p.point = opts.producer.point.c_str();
            p.dim = opts.producer.dim;
            p.dtype = opts.producer.dtype;
            if (logosdb_options_set_producer(o, &p) != 0)
            {
                logosdb_options_destroy(o);
                throw std::runtime_error("logosdb_options_set_producer: invalid producer fields");
            }
        }
        char* err = nullptr;
        db_ = logosdb_open(path.c_str(), o, &err);
        logosdb_options_destroy(o);
        if (err)
        {
            std::string msg(err);
            free(err);
            throw std::runtime_error("logosdb_open: " + msg);
        }
    }

    ~DB()
    {
        if (db_)
            logosdb_close(db_);
    }

    DB(const DB&) = delete;
    DB& operator=(const DB&) = delete;
    DB(DB&& o) noexcept
        : db_(o.db_)
    {
        o.db_ = nullptr;
    }
    DB& operator=(DB&& o) noexcept
    {
        if (this != &o)
        {
            if (db_)
                logosdb_close(db_);
            db_ = o.db_;
            o.db_ = nullptr;
        }
        return *this;
    }

    /* Flush all on-disk state (WAL, HNSW index, vectors, metadata) under the DB lock. */
    void sync()
    {
        char* err = nullptr;
        if (logosdb_sync(db_, &err) != 0)
        {
            std::string msg = err ? err : "unknown";
            free(err);
            throw std::runtime_error("logosdb_sync: " + msg);
        }
    }

    logosdb_stats_t get_stats() const
    {
        logosdb_stats_t s{};
        logosdb_stats(db_, &s);
        return s;
    }

    uint64_t put(const std::vector<float>& embedding,
                 const std::string& text = {},
                 const std::string& timestamp = {})
    {
        char* err = nullptr;
        uint64_t id = logosdb_put(db_,
                                  embedding.data(),
                                  (int)embedding.size(),
                                  text.empty() ? nullptr : text.c_str(),
                                  timestamp.empty() ? nullptr : timestamp.c_str(),
                                  &err);
        if (err)
        {
            std::string msg(err);
            free(err);
            throw std::runtime_error("logosdb_put: " + msg);
        }
        return id;
    }

    /* Batch insert of n vectors. 'embeddings' must contain n*dim floats.
     * Returns vector of assigned row ids. Throws on error. */
    std::vector<uint64_t> put_batch(const std::vector<float>& embeddings,
                                    int n,
                                    const std::vector<std::string>& texts = {},
                                    const std::vector<std::string>& timestamps = {})
    {
        if (n <= 0)
            return {};
        if ((int)embeddings.size() < n * dim())
        {
            throw std::runtime_error("put_batch: embeddings size too small");
        }
        std::vector<uint64_t> ids(n);
        std::vector<const char*> text_ptrs;
        std::vector<const char*> ts_ptrs;
        if (!texts.empty())
        {
            text_ptrs.reserve(n);
            for (int i = 0; i < n; ++i)
            {
                text_ptrs.push_back(i < (int)texts.size() && !texts[i].empty() ? texts[i].c_str()
                                                                               : nullptr);
            }
        }
        if (!timestamps.empty())
        {
            ts_ptrs.reserve(n);
            for (int i = 0; i < n; ++i)
            {
                ts_ptrs.push_back(i < (int)timestamps.size() && !timestamps[i].empty()
                                      ? timestamps[i].c_str()
                                      : nullptr);
            }
        }
        char* err = nullptr;
        int rc = logosdb_put_batch(db_,
                                   embeddings.data(),
                                   n,
                                   dim(),
                                   texts.empty() ? nullptr : text_ptrs.data(),
                                   timestamps.empty() ? nullptr : ts_ptrs.data(),
                                   ids.data(),
                                   &err);
        if (rc != 0)
        {
            std::string msg = err ? err : "unknown";
            free(err);
            throw std::runtime_error("logosdb_put_batch: " + msg);
        }
        return ids;
    }

    void del(uint64_t id)
    {
        char* err = nullptr;
        int rc = logosdb_delete(db_, id, &err);
        if (rc != 0)
        {
            std::string msg = err ? err : "unknown";
            free(err);
            throw std::runtime_error("logosdb_delete: " + msg);
        }
    }

    uint64_t update(uint64_t id,
                    const std::vector<float>& embedding,
                    const std::string& text = {},
                    const std::string& timestamp = {})
    {
        char* err = nullptr;
        uint64_t new_id = logosdb_update(db_,
                                         id,
                                         embedding.data(),
                                         (int)embedding.size(),
                                         text.empty() ? nullptr : text.c_str(),
                                         timestamp.empty() ? nullptr : timestamp.c_str(),
                                         &err);
        if (err)
        {
            std::string msg(err);
            free(err);
            throw std::runtime_error("logosdb_update: " + msg);
        }
        return new_id;
    }

    /* Fetch a live row by id. Throws if the id is out of range or tombstoned. */
    void replace(uint64_t id,
                 const std::vector<float>& embedding,
                 const std::string* text = nullptr,
                 const std::string* timestamp = nullptr)
    {
        char* err = nullptr;
        int rc = logosdb_replace(db_,
                                 id,
                                 embedding.data(),
                                 (int)embedding.size(),
                                 text ? text->c_str() : nullptr,
                                 timestamp ? timestamp->c_str() : nullptr,
                                 &err);
        if (rc != 0)
        {
            std::string msg = err ? err : "unknown";
            free(err);
            throw std::runtime_error("logosdb_replace: " + msg);
        }
    }

    uint64_t upsert_by_key(const std::string& key,
                           const std::vector<float>& embedding,
                           const std::string& text = {},
                           const std::string& timestamp = {})
    {
        char* err = nullptr;
        uint64_t id = logosdb_upsert_by_key(db_,
                                            key.c_str(),
                                            embedding.data(),
                                            (int)embedding.size(),
                                            text.empty() ? nullptr : text.c_str(),
                                            timestamp.empty() ? nullptr : timestamp.c_str(),
                                            &err);
        if (err)
        {
            std::string msg(err);
            free(err);
            throw std::runtime_error("logosdb_upsert_by_key: " + msg);
        }
        return id;
    }

    bool get_id_by_key(const std::string& key, uint64_t& out_id) const
    {
        char* err = nullptr;
        int rc = logosdb_get_id_by_key(db_, key.c_str(), &out_id, &err);
        if (rc < 0)
        {
            std::string msg = err ? err : "unknown";
            free(err);
            throw std::runtime_error("logosdb_get_id_by_key: " + msg);
        }
        return rc == 1;
    }

    Row get_by_key(const std::string& key) const
    {
        char* err = nullptr;
        logosdb_row_t* r = logosdb_get_by_key(db_, key.c_str(), &err);
        if (!r)
        {
            std::string msg = err ? err : "unknown";
            free(err);
            throw std::runtime_error("logosdb_get_by_key: " + msg);
        }
        Row row;
        row.id = logosdb_row_id(r);
        int d = logosdb_row_dim(r);
        const float* emb = logosdb_row_embedding(r);
        if (emb && d > 0)
            row.embedding.assign(emb, emb + d);
        const char* t = logosdb_row_text(r);
        const char* ts = logosdb_row_timestamp(r);
        row.text = t ? t : "";
        row.timestamp = ts ? ts : "";
        logosdb_row_free(r);
        return row;
    }

    void delete_by_key(const std::string& key)
    {
        char* err = nullptr;
        if (logosdb_delete_by_key(db_, key.c_str(), &err) != 0)
        {
            std::string msg = err ? err : "unknown";
            free(err);
            throw std::runtime_error("logosdb_delete_by_key: " + msg);
        }
    }

    void set_payload_batch(const std::vector<uint64_t>& ids,
                           const std::vector<logosdb_payload_t>& payloads)
    {
        if (ids.size() != payloads.size())
            throw std::runtime_error("logosdb_set_payload_batch: ids and payloads size mismatch");
        if (ids.empty())
            return;
        char* err = nullptr;
        if (logosdb_set_payload_batch(db_, ids.data(), payloads.data(), ids.size(), &err) != 0)
        {
            std::string msg = err ? err : "unknown";
            free(err);
            throw std::runtime_error("logosdb_set_payload_batch: " + msg);
        }
    }

    void set_payload(uint64_t id, const logosdb_payload_t& payload)
    {
        char* err = nullptr;
        if (logosdb_set_payload(db_, id, &payload, &err) != 0)
        {
            std::string msg = err ? err : "unknown";
            free(err);
            throw std::runtime_error("logosdb_set_payload: " + msg);
        }
    }

    bool get_payload(uint64_t id, logosdb_payload_t& out) const
    {
        char* err = nullptr;
        int rc = logosdb_get_payload(db_, id, &out, &err);
        if (rc < 0)
        {
            std::string msg = err ? err : "unknown";
            free(err);
            throw std::runtime_error("logosdb_get_payload: " + msg);
        }
        return rc == 1;
    }

    std::vector<SearchHit> search_payload(const std::vector<float>& query,
                                          int top_k,
                                          const logosdb_payload_filter_t& filter) const
    {
        char* err = nullptr;
        logosdb_search_result_t* r =
            logosdb_search_payload(db_, query.data(), (int)query.size(), top_k, &filter, &err);
        if (err)
        {
            std::string msg(err);
            free(err);
            throw std::runtime_error("logosdb_search_payload: " + msg);
        }
        std::vector<SearchHit> hits;
        int n = logosdb_result_count(r);
        hits.reserve(n);
        for (int i = 0; i < n; ++i)
        {
            const char* t = logosdb_result_text(r, i);
            const char* ts = logosdb_result_timestamp(r, i);
            hits.push_back(
                {logosdb_result_id(r, i), logosdb_result_score(r, i), t ? t : "", ts ? ts : ""});
        }
        logosdb_result_free(r);
        return hits;
    }

    Row get(uint64_t id)
    {
        char* err = nullptr;
        logosdb_row_t* r = logosdb_get(db_, id, &err);
        if (!r)
        {
            std::string msg = err ? err : "unknown";
            free(err);
            throw std::runtime_error("logosdb_get: " + msg);
        }
        Row out;
        out.id = logosdb_row_id(r);
        int d = logosdb_row_dim(r);
        const float* emb = logosdb_row_embedding(r);
        if (emb && d > 0)
            out.embedding.assign(emb, emb + d);
        const char* t = logosdb_row_text(r);
        if (t)
            out.text = t;
        const char* ts = logosdb_row_timestamp(r);
        if (ts)
            out.timestamp = ts;
        logosdb_row_free(r);
        return out;
    }

    std::vector<SearchHit> search(const std::vector<float>& query, int top_k)
    {
        char* err = nullptr;
        logosdb_search_result_t* r =
            logosdb_search(db_, query.data(), (int)query.size(), top_k, &err);
        if (err)
        {
            std::string msg(err);
            free(err);
            throw std::runtime_error("logosdb_search: " + msg);
        }
        std::vector<SearchHit> hits;
        int n = logosdb_result_count(r);
        hits.reserve(n);
        for (int i = 0; i < n; ++i)
        {
            SearchHit h;
            h.id = logosdb_result_id(r, i);
            h.score = logosdb_result_score(r, i);
            const char* t = logosdb_result_text(r, i);
            if (t)
                h.text = t;
            const char* ts = logosdb_result_timestamp(r, i);
            if (ts)
                h.timestamp = ts;
            hits.push_back(std::move(h));
        }
        logosdb_result_free(r);
        return hits;
    }

    /* Search with timestamp range filter.
     *   ts_from: optional start timestamp (inclusive), empty for no lower bound
     *   ts_to:   optional end timestamp (inclusive), empty for no upper bound
     *   candidate_k: internal multiplier for post-filtering (default 10x top_k)
     *
     * Timestamp format: ISO 8601 strings (e.g., "2025-01-01T00:00:00Z").
     */
    size_t index_capacity() const { return logosdb_index_capacity(db_); }

    void set_ef_search(int ef);

    std::vector<SearchHit> search_ts_range(const std::vector<float>& query,
                                           int top_k,
                                           const std::string& ts_from,
                                           const std::string& ts_to,
                                           int candidate_k = 0,
                                           bool skip_empty_ts = false)
    {
        char* err = nullptr;
        if (candidate_k > LOGOSDB_CANDIDATE_K_MAX)
            throw std::runtime_error("candidate_k exceeds LOGOSDB_CANDIDATE_K_MAX");
        int ck;
        if (candidate_k > 0)
        {
            ck = candidate_k;
        }
        else
        {
            ck = top_k * 10;
            if (top_k <= LOGOSDB_CANDIDATE_K_MAX)
            {
                if (ck > LOGOSDB_CANDIDATE_K_MAX)
                    ck = LOGOSDB_CANDIDATE_K_MAX;
            }
            else
            {
                ck = top_k;
            }
        }
        logosdb_search_result_t* r =
            logosdb_search_ts_range_ex(db_,
                                       query.data(),
                                       (int)query.size(),
                                       top_k,
                                       ts_from.empty() ? nullptr : ts_from.c_str(),
                                       ts_to.empty() ? nullptr : ts_to.c_str(),
                                       ck,
                                       skip_empty_ts ? 1 : 0,
                                       &err);
        if (err)
        {
            std::string msg(err);
            free(err);
            throw std::runtime_error("logosdb_search_ts_range: " + msg);
        }
        std::vector<SearchHit> hits;
        int n = logosdb_result_count(r);
        hits.reserve(n);
        for (int i = 0; i < n; ++i)
        {
            SearchHit h;
            h.id = logosdb_result_id(r, i);
            h.score = logosdb_result_score(r, i);
            const char* t = logosdb_result_text(r, i);
            if (t)
                h.text = t;
            const char* ts = logosdb_result_timestamp(r, i);
            if (ts)
                h.timestamp = ts;
            hits.push_back(std::move(h));
        }
        logosdb_result_free(r);
        return hits;
    }

    std::vector<SearchHit>
    search_filtered(const std::vector<float>& query, int top_k, const logosdb_id_filter_t& f);

    struct SearchBatchResult
    {
        std::vector<uint64_t> ids;
        std::vector<float> scores;
    };
    SearchBatchResult search_batch(const std::vector<float>& queries_flat,
                                   int n,
                                   int k,
                                   const logosdb_id_filter_t& f);

    std::vector<float> get_many(const std::vector<uint64_t>& ids);

    size_t count() const { return logosdb_count(db_); }
    size_t count_live() const { return logosdb_count_live(db_); }
    int dim() const { return logosdb_dim(db_); }

    std::optional<Producer> producer() const
    {
        char model[257];
        char point[129];
        int d = 0;
        int dt = 0;
        const int rc =
            logosdb_producer_get(db_, model, sizeof(model), point, sizeof(point), &d, &dt);
        if (rc == 0)
            return std::nullopt;
        if (rc < 0)
            throw std::runtime_error("logosdb_producer_get failed");
        Producer p;
        p.model_id = model;
        p.point = point;
        p.dim = d;
        p.dtype = dt;
        return p;
    }

    void check_producer(const Producer& expected)
    {
        logosdb_producer_t p{};
        p.model_id = expected.model_id.c_str();
        p.point = expected.point.c_str();
        p.dim = expected.dim;
        p.dtype = expected.dtype;
        char* err = nullptr;
        if (logosdb_check_producer(db_, &p, &err) != 0)
        {
            std::string msg = err ? err : "producer mismatch";
            free(err);
            throw std::runtime_error(msg);
        }
        free(err);
    }

    /* Ids of rows that are still in the index (tombstones omitted). */
    std::vector<uint64_t> live_ids() const
    {
        size_t n_live = count_live();
        if (n_live == 0)
            return {};
        std::vector<uint64_t> ids(n_live);
        size_t n_out = 0;
        if (logosdb_live_ids(db_, ids.data(), ids.size(), &n_out) != 0)
        {
            ids.resize(n_out);
            if (logosdb_live_ids(db_, ids.data(), ids.size(), &n_out) != 0)
                throw std::runtime_error("logosdb_live_ids failed");
        }
        ids.resize(n_out);
        return ids;
    }

    /* Streaming NDJSON export of live rows in [start_id, end_id_exclusive) to `out_path`.
     * Pass end_id_exclusive == 0 to export until count(). */
    void
    export_ndjson(const std::string& out_path, uint64_t start_id = 0, uint64_t end_id_exclusive = 0)
    {
        char* err = nullptr;
        if (logosdb_export_ndjson(db_, out_path.c_str(), start_id, end_id_exclusive, &err) != 0)
        {
            std::string msg = err ? err : "unknown";
            free(err);
            throw std::runtime_error("logosdb_export_ndjson: " + msg);
        }
    }

    /* Streaming NDJSON import with chunked, WAL-aware put_batch. Optional
     * checkpoint file lets a later call resume after a crash or restart. */
    void import_ndjson(const std::string& in_path,
                       int chunk_size = 1024,
                       const std::string& checkpoint_path = {},
                       bool resume = false)
    {
        char* err = nullptr;
        if (logosdb_import_ndjson(db_,
                                  in_path.c_str(),
                                  chunk_size,
                                  checkpoint_path.empty() ? nullptr : checkpoint_path.c_str(),
                                  resume ? 1 : 0,
                                  &err) != 0)
        {
            std::string msg = err ? err : "unknown";
            free(err);
            throw std::runtime_error("logosdb_import_ndjson: " + msg);
        }
    }

    /* Every stored row as float32 (n_rows × dim), including tombstone slots. */
    std::vector<float> raw_vectors(size_t& n_rows, int& d) const
    {
        const float* raw = logosdb_raw_vectors(db_, &n_rows, &d);
        if (raw)
            return std::vector<float>(raw, raw + n_rows * static_cast<size_t>(d));

        size_t nr = 0;
        int dim_out = 0;
        if (logosdb_raw_vectors_decode(db_, nullptr, 0, &nr, &dim_out) != 0 || nr == 0 ||
            dim_out <= 0)
            return {};

        const size_t nfloats = nr * static_cast<size_t>(dim_out);
        std::vector<float> result(nfloats);
        if (logosdb_raw_vectors_decode(db_, result.data(), result.size(), &nr, &dim_out) != 0)
            return {};
        n_rows = nr;
        d = dim_out;
        return result;
    }

    logosdb_t* handle() { return db_; }

  private:
    logosdb_t* db_ = nullptr;
};

/** Copy live rows from `src_path` into empty `dst_path` (same layout as a new DB; tombstones
 * omitted). */
inline void compact(const std::string& src_path, const std::string& dst_path)
{
    char* err = nullptr;
    if (logosdb_compact(src_path.c_str(), dst_path.c_str(), &err) != 0)
    {
        std::string msg = err ? err : "unknown";
        free(err);
        throw std::runtime_error("logosdb_compact: " + msg);
    }
    free(err);
}

}  // namespace logosdb

/* L2-normalization helpers for C++
 *
 * These functions simplify preparing vectors for use with LOGOSDB_DIST_IP
 * (inner product distance), which requires L2-normalized vectors.
 *
 * Example:
 *   std::vector<float> vec = load_some_vector();  // unnormalized
 *   if (logosdb::l2_normalize(vec)) {
 *       db.put(vec, "text", "2025-04-28T10:00:00Z");
 *   }
 *
 * Or use l2_normalized() to get a normalized copy:
 *   auto normalized = logosdb::l2_normalized(vec);
 *   db.put(normalized, "text");
 */
namespace logosdb
{

/* Normalize `v` in-place using L2 norm.
 * Returns true on success, false if the vector has zero norm.
 * On zero norm, v is left unchanged. */
bool l2_normalize(std::vector<float>& v);

/* Return an L2-normalized copy of `v`.
 * The input `v` is not modified.
 * Returns a zero vector if input has zero norm (caller should check). */
std::vector<float> l2_normalized(std::vector<float> v);

}  // namespace logosdb

#endif

#endif  // LOGOSDB_H
