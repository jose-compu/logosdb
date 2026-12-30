/**
 * LogosDB - Fast semantic vector database (HNSW + mmap)
 * Node.js bindings
 */

'use strict';

const bindings = require('bindings')('logosdb');

/**
 * Search result hit
 * @typedef {Object} SearchHit
 * @property {number} id - Row ID
 * @property {number} score - Metric-specific (cosine [-1,1], IP dot product, L2 in (0,1])
 * @property {string|null} text - Associated text
 * @property {string|null} timestamp - ISO 8601 timestamp
 */

/**
 * Fetched live row
 * @typedef {Object} Row
 * @property {number} id - Row ID
 * @property {number[]} embedding - Float32 embedding vector
 * @property {string|null} text - Associated text
 * @property {string|null} timestamp - ISO 8601 timestamp
 */

/**
 * LogosDB database instance
 *
 * @example
 * const { DB } = require('logosdb');
 *
 * const db = new DB('/tmp/mydb', { dim: 128 });
 *
 * // Insert with embedding
 * const id = db.put(embedding, 'My text', '2025-01-01T00:00:00Z');
 *
 * // Search
 * const hits = db.search(queryEmbedding, 5);
 * console.log(hits[0].text, hits[0].score);
 */
class DB {
  /**
   * Create a new LogosDB instance
   * @param {string} path - Database directory path
   * @param {Object} [options] - Database options
   * @param {number} [options.dim=128] - Vector dimension
   * @param {number} [options.maxElements=1000000] - Maximum capacity
   * @param {number} [options.efConstruction=200] - HNSW construction parameter
   * @param {number} [options.M=16] - HNSW M parameter
   * @param {number} [options.efSearch=1600] - HNSW search parameter (1..4096; out-of-range throws)
   * @param {number} [options.distance=DIST_IP] - Distance metric (DIST_IP, DIST_COSINE, DIST_L2)
   * @param {number} [options.dtype=DTYPE_FLOAT32] - On-disk storage (DTYPE_FLOAT32, DTYPE_FLOAT16, DTYPE_INT8)
   * @param {number} [options.maxText=0] - Max stored text bytes per row (0 = unlimited)
   * @param {boolean} [options.exclusive=false] - Exclusive directory lock
   */
  constructor(path, options = {}) {
    this._db = new bindings.DB(path, options);
    this._closed = false;
  }

  /**
   * Insert a vector with optional text and timestamp
   * @param {number[]} embedding - Float vector
   * @param {string} [text] - Optional text metadata
   * @param {string} [timestamp] - Optional ISO 8601 timestamp
   * @returns {number} Assigned row ID
   */
  put(embedding, text, timestamp) {
    this._checkClosed();
    assertDim(embedding, this.dim(), 'put');
    return this._db.put(embedding, text, timestamp);
  }

  /**
   * Fetch a live row by id
   * @param {number} id - Row ID
   * @returns {Row} Row with embedding, text, and timestamp
   */
  get(id) {
    this._checkClosed();
    return this._db.get(id);
  }

  /**
   * Search for similar vectors
   * @param {number[]} queryEmbedding - Query vector
   * @param {number} [topK=10] - Number of results
   * @returns {SearchHit[]} Search results
   */
  search(queryEmbedding, topKOrOptions = 10) {
    this._checkClosed();
    assertDim(queryEmbedding, this.dim(), 'search');
    if (typeof topKOrOptions === 'number') {
      return this._db.search(queryEmbedding, topKOrOptions);
    }
    if (typeof topKOrOptions === 'object' && topKOrOptions !== null) {
      return this._db.searchFiltered(queryEmbedding, topKOrOptions);
    }
    throw new TypeError('search second argument must be a number or filter options object');
  }

  searchBatch(queries, k, filter) {
    this._checkClosed();
    return this._db.searchBatch(queries, k, filter || {});
  }

  /**
   * Set the stored HNSW query beam (1..4096).
   * @param {number} ef
   */
  setEfSearch(ef) {
    this._checkClosed();
    this._db.setEfSearch(ef);
  }

  producer() {
    this._checkClosed();
    return this._db.producer();
  }

  checkProducer(producer) {
    this._checkClosed();
    this._db.checkProducer(producer);
  }

  getMany(ids) {
    this._checkClosed();
    const flat = this._db.getMany(ids);
    const dim = this.dim();
    const rows = [];
    for (let i = 0; i < ids.length; i++) {
      const start = i * dim;
      rows.push(Array.from(flat.subarray(start, start + dim)));
    }
    return rows;
  }

  putBatch(embeddings, n, texts, timestamps) {
    this._checkClosed();
    return this._db.putBatch(embeddings, n, texts, timestamps);
  }

  putBatchAsync(embeddings, n, texts, timestamps) {
    this._checkClosed();
    return this._db.putBatchAsync(embeddings, n, texts, timestamps);
  }

  searchAsync(queryEmbedding, topKOrOptions = 10) {
    this._checkClosed();
    assertDim(queryEmbedding, this.dim(), 'searchAsync');
    return this._db.searchAsync(queryEmbedding, topKOrOptions);
  }

  searchBatchAsync(queries, k, filter) {
    this._checkClosed();
    return this._db.searchBatchAsync(queries, k, filter);
  }

  indexCapacity() {
    this._checkClosed();
    return this._db.indexCapacity();
  }

  /**
   * Search with timestamp range filter
   * @param {number[]} queryEmbedding - Query vector
   * @param {Object} options - Search options
   * @param {number} [options.topK=10] - Number of results
   * @param {string} [options.tsFrom] - Start timestamp (inclusive)
   * @param {string} [options.tsTo] - End timestamp (inclusive)
   * @param {number} [options.candidateK] - Internal candidate multiplier
   * @returns {SearchHit[]} Search results
   */
  searchTsRange(queryEmbedding, options = {}) {
    this._checkClosed();
    return this._db.searchTsRange(queryEmbedding, options);
  }

  /**
   * Update an existing row (marks old as deleted, creates new)
   * @param {number} id - Row ID to update
   * @param {number[]} embedding - New embedding
   * @param {string} [text] - New text
   * @param {string} [timestamp] - New timestamp
   * @returns {number} New row ID
   */
  update(id, embedding, text, timestamp) {
    this._checkClosed();
    assertDim(embedding, this.dim(), 'update');
    return this._db.update(id, embedding, text, timestamp);
  }

  /**
   * Overwrite an existing live row id in place without consuming a new maxElements slot.
   */
  replace(id, embedding, text, timestamp) {
    this._checkClosed();
    assertDim(embedding, this.dim(), 'replace');
    return this._db.replace(id, embedding, text, timestamp);
  }

  /**
   * Experimental: insert or update a row by external string key (reuses slot on update).
   */
  upsertByKey(key, embedding, text, timestamp) {
    this._checkClosed();
    assertDim(embedding, this.dim(), 'upsertByKey');
    return this._db.upsertByKey(key, embedding, text, timestamp);
  }

  /**
   * Experimental: resolve an external string key to its live row id, or null.
   */
  getIdByKey(key) {
    this._checkClosed();
    return this._db.getIdByKey(key);
  }

  /**
   * Experimental: fetch a live row by external string key.
   */
  getByKey(key) {
    this._checkClosed();
    return this._db.getByKey(key);
  }

  /**
   * Experimental: delete a live row by external string key.
   */
  deleteByKey(key) {
    this._checkClosed();
    return this._db.deleteByKey(key);
  }

  /**
   * Experimental: set fixed payload record (label, y, tagBits, flags) for a live row id.
   */
  setPayload(id, payload) {
    this._checkClosed();
    return this._db.setPayload(id, payload);
  }

  /**
   * Experimental: get payload record for a live row id, or null if not set.
   */
  getPayload(id) {
    this._checkClosed();
    return this._db.getPayload(id);
  }

  /**
   * Experimental: HNSW search filtered by integer payload predicates (label, tagBits).
   */
  searchPayload(queryEmbedding, options = {}) {
    this._checkClosed();
    assertDim(queryEmbedding, this.dim(), 'searchPayload');
    return this._db.searchPayload(queryEmbedding, options);
  }

  /**
   * Delete a row by ID
   * @param {number} id - Row ID to delete
   */
  delete(id) {
    this._checkClosed();
    this._db.delete(id);
  }

  /**
   * Get total row count (including deleted)
   * @returns {number}
   */
  count() {
    this._checkClosed();
    return this._db.count();
  }

  /**
   * Get live row count (excluding deleted)
   * @returns {number}
   */
  countLive() {
    this._checkClosed();
    return this._db.countLive();
  }

  /**
   * Ids of rows still in the index (deleted rows omitted).
   * @returns {number[]}
   */
  liveIds() {
    this._checkClosed();
    return this._db.liveIds();
  }

  /**
   * All stored vectors decoded to float32 (length count() × dim()).
   * @returns {Float32Array}
   */
  rawVectors() {
    this._checkClosed();
    return this._db.rawVectors();
  }

  /**
   * Stream live rows to an NDJSON file.
   * @param {string} outPath - Output file path
   * @param {Object} [options]
   * @param {number} [options.startId=0]
   * @param {number} [options.endIdExclusive=0] - 0 means until count()
   */
  exportNdjson(outPath, options = {}) {
    this._checkClosed();
    this._db.exportNdjson(outPath, options);
  }

  /**
   * Flush WAL, persist HNSW index, and fsync vector + metadata stores.
   */
  sync() {
    this._checkClosed();
    this._db.sync();
  }

  /**
   * Operation counters and store health fields (same keys as Python `DB.stats()`).
   * @returns {import('../types').DbStats}
   */
  stats() {
    this._checkClosed();
    return this._db.stats();
  }

  /**
   * Get vector dimension
   * @returns {number}
   */
  dim() {
    return this._db.dim();
  }

  /**
   * Close the database
   */
  close() {
    if (!this._closed) {
      this._db.close();
      this._closed = true;
    }
  }

  _checkClosed() {
    if (this._closed) {
      throw new Error('Database is closed');
    }
  }
}

/**
 * Inner product distance (default, requires L2-normalized vectors)
 * @constant {number}
 */
const DIST_IP = bindings.DIST_IP;

/**
 * Cosine similarity (auto-normalizes vectors)
 * @constant {number}
 */
const DIST_COSINE = bindings.DIST_COSINE;

/**
 * Euclidean distance (L2 space)
 * @constant {number}
 */
const DIST_L2 = bindings.DIST_L2;

/** @constant {number} */
const DTYPE_FLOAT32 = bindings.DTYPE_FLOAT32;

/** @constant {number} */
const DTYPE_FLOAT16 = bindings.DTYPE_FLOAT16;

/** @constant {number} */
const DTYPE_INT8 = bindings.DTYPE_INT8;

/**
 * Library version string
 * @constant {string}
 */
const VERSION = bindings.VERSION;

/**
 * L2-normalize a vector in place-safe fashion (returns a new array).
 * Required for DIST_IP; DIST_COSINE already normalizes internally.
 * @param {number[]} embedding
 * @returns {number[]}
 */
function normalizeL2(embedding) {
  if (!Array.isArray(embedding) || embedding.length === 0) {
    throw new Error('normalizeL2: embedding must be a non-empty number array');
  }
  let sum = 0;
  for (const value of embedding) {
    if (typeof value !== 'number' || !Number.isFinite(value)) {
      throw new Error('normalizeL2: embedding must contain finite numbers');
    }
    sum += value * value;
  }
  const norm = Math.sqrt(sum);
  if (!(norm > 0)) {
    throw new Error('normalizeL2: zero-length vector');
  }
  return embedding.map((value) => value / norm);
}

/**
 * Copy live rows from `src` database directory into `dst` (drops tombstones).
 * `dst` must be missing or empty.
 * @param {string} src
 * @param {string} dst
 */
function compact(src, dst) {
  bindings.compact(src, dst);
}

/**
 * Take a non-blocking exclusive advisory lock on `path` (POSIX flock, Windows LockFileEx).
 * The file is created when missing (mode 0600). Throws when another holder has it.
 * Call release() when done; the lock is also dropped when the process exits.
 * @param {string} path
 * @returns {{ path: string, held: boolean, release(): void }}
 */
function lockFile(path) {
  if (typeof path !== 'string' || path.length === 0) {
    throw new TypeError('lockFile: path must be a non-empty string');
  }
  return new bindings.FileLock(path);
}

function assertDim(embedding, dim, op) {
  const isArray = Array.isArray(embedding);
  const isF32 =
    ArrayBuffer.isView(embedding) &&
    embedding.constructor &&
    embedding.constructor.name === 'Float32Array';
  if (!isArray && !isF32) {
    throw new Error(`${op}: embedding must be a number array or Float32Array`);
  }
  if (embedding.length !== dim) {
    throw new Error(
      `${op}: vector dimension ${embedding.length} does not match database dim ${dim}`
    );
  }
}

module.exports = {
  DB,
  DIST_IP,
  DIST_COSINE,
  DIST_L2,
  DTYPE_FLOAT32,
  DTYPE_FLOAT16,
  DTYPE_INT8,
  VERSION,
  normalizeL2,
  compact,
  lockFile,
};
