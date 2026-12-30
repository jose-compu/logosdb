#LogosDB - Node.js Bindings

Fast semantic vector database (HNSW + mmap) for Node.js. Zero-copy memory-mapped storage with local-only deployment.

## Features

- **Memory-efficient**: Uses mmap() — RAM scales with queries, not data size
- **Fast**: HNSW approximate nearest neighbor (O(log n) queries)
- **Local-only**: No cloud dependencies, data never leaves your machine
- **TypeScript support**: Full type definitions included
- **Cross-platform**: Linux, macOS, Windows (x64, arm64)

## Installation

```bash
npm install logosdb
```

Prebuilt binaries may be attached to GitHub releases as **N-API** tarballs (`napi-v8-*`). The install script runs **`prebuild-install`** from the maintained **`@mmomtchev/prebuild-install`** fork (not the deprecated `prebuild-install@7` package) with **`--runtime napi --target 8`**. If no binary matches, npm falls back to **`node-gyp rebuild`** using vendored C++ under **`deps/core/`** (requires Python + a C++17 toolchain; no CMake for this addon).

## Publishing (maintainers)

Run **`npm publish` from this directory** (`nodejs/` in the git repo), not from the repository root. The root `package.json` is a **private** workspace (`logosdb-workspace`) for the MCP subpackage;
publishing there hits `EPRIVATE` and can pack the wrong tree.

        **`prepublishOnly`**runs **`npm run vendor -
    core`**,
    which refreshes **`deps /
            core /`**from the monorepo parent(`../ include `, `../ src`, `../ third_party / ...`)
                so the published tarball stays self
        - contained.Maintainer prebuild tarballs : **`npm run native : prebuild`* *
              (not `prebuild` — that name is reserved as an npm lifecycle hook and
               would run before every `npm run build`)
                  .

```bash cd nodejs npm publish
```

              ##Quick Start

```javascript const {DB, DIST_COSINE} = require('logosdb');

// Create database
const db = new DB('/tmp/mydb', {
    dim: 384,              // Vector dimension
    distance: DIST_COSINE  // Auto-normalizes vectors
});

// Insert documents with embeddings
const embedding = [0.1, 0.2, /* ... 384 floats ... */];
const id = db.put(embedding, 'My document text', '2025-01-01T00:00:00Z');

// Search
const query = [0.15, 0.25, /* ... */];
const hits = db.search(query, 5);

for (const hit of hits)
{
    console.log(`${hit.score.toFixed(4)} $ { hit.text }`);
}

// Close
db.close();
```

    The Node binding only stores vectors; it does **not** embed text. For **local embeddings** in your own app, use `@xenova/transformers`, call OpenAI/Voyage, etc., and pass `float` arrays whose length matches `dim`. The **`logosdb-mcp-server`** package bundles Transformers.js as the default embedding backend — see [`mcp/README.md`](../mcp/README.md).

## API

### `new DB(path, options)`

Create a new database instance.

**Options:**
- `dim` (number): Vector dimension (default: 128)
- `maxElements` (number): Maximum capacity (default: 1,000,000)
- `efConstruction` (number): HNSW build quality (default: 200)
- `M` (number): HNSW graph degree (default: 16)
- `efSearch` (number): HNSW search width (default: 50)
- `distance` (number): Distance metric (`DIST_IP`, `DIST_COSINE`, `DIST_L2`)
- `dtype` (number): On-disk storage (`DTYPE_FLOAT32`, `DTYPE_FLOAT16`, `DTYPE_INT8`; default `DTYPE_FLOAT32`). Must match when reopening.

### `db.put(embedding, text?, timestamp?)`

Insert a vector. Returns the assigned row ID.

### `db.search(queryEmbedding, topK?)`

Search for similar vectors. Returns array of `SearchHit` objects.

### `db.searchTsRange(queryEmbedding, options)`

Search with timestamp filter.

**Options:**
- `topK` (number): Number of results
- `tsFrom` (string): Start timestamp (ISO 8601)
- `tsTo` (string): End timestamp (ISO 8601)
- `candidateK` (number): Internal multiplier for filtering

### `db.update(id, embedding, text?, timestamp?)`

Update a row (marks old as deleted, creates new). Returns new ID.

### `db.delete(id)`

Delete a row by ID.

### `db.count()` / `db.countLive()`

Get total/live row counts.

### `db.liveIds()` / `db.rawVectors()` / `db.exportNdjson(path, options?)`

`liveIds()` returns ids of rows still in the index (tombstones omitted). `rawVectors()` returns a `Float32Array` of length `count() × dim()` with every stored row decoded to float32 (including float16/int8 stores). `exportNdjson(path)` writes live rows to NDJSON;
optional `
{
    startId, endIdExclusive
}` bound the id range (`endIdExclusive` 0 means until `count()`).

### `db.sync()` / `db.stats()`

`sync()` flushes the WAL, persists the HNSW index, and fsyncs vector and metadata files (point-in-time durability for backups). `stats()` returns operation counters and store health fields with the same keys as Python `DB.stats()`.

### `compact(src, dst)`

Module-level helper (not a method on `DB`). Copies **live** rows from `src` into an empty `dst` directory and drops tombstones. Close any open handles on `src` first.

### `lockFile(path)`

Take a non-blocking exclusive lock on `path` (POSIX `flock`, Windows `LockFileEx`), creating the file when missing. Throws when another holder has it. Returns `{ path, held, release() }`; the lock also drops when the process exits. logos-ml uses it for `workspace.lock`.

### `db.close()`

Close the database.

## Storage dtype

- `DTYPE_FLOAT32` (0): default, 4 bytes per dimension
- `DTYPE_FLOAT16` (1): ~half the disk footprint;
small accuracy cost - `DTYPE_INT8` (2)
    : ~quarter size;
per - vector scale; search quality may differ from float32

Search still uses float32 internally (vectors are dequantized on read). Pass the same `dtype` when reopening a database.

## Distance Metrics

- `DIST_IP` (0): Inner product (default, requires L2-normalized vectors)
- `DIST_COSINE` (1): Cosine similarity (auto-normalizes)
- `DIST_L2` (2): Euclidean distance

`SearchHit.score` follows the metric: cosine similarity in [-1, 1], inner product as the raw dot product, L2 as `1 / (1 + distance)` in (0, 1] (higher when closer).

`normalizeL2(embedding)` returns a new unit vector for `DIST_IP`. `put` / `search` / `update` throw if the vector length does not match `db.dim()`.

## Memory Model

LogosDB uses memory-mapped files:

| Dataset | Disk | Typical Query RAM |
|---------|------|-------------------|
| 100K × 384-dim | 153 MB | <20 MB |
| 1M × 384-dim | 1.5 GB | <100 MB |
| 10M × 384-dim | 15 GB | <200 MB |

RAM scales with query patterns, not dataset size.

## TypeScript

```typescript
import { DB, SearchHit, DIST_COSINE } from 'logosdb';

const db = new DB('/tmp/mydb', {dim: 384, distance: DIST_COSINE});
const hits : SearchHit[] = db.search(embedding, 5);
```

    ##Building from source

        From a **full monorepo **checkout,
    regenerate vendored core C++(same step as publish)
    :

```bash cd nodejs npm run vendor -
      core npm install npm run build
```

          Requirements : Python usable by
                         *
                         *node
      - gyp * *(often 3.10–3.13),
    C++ 17(Clang / GCC / MSVC).The Node addon does * * not **use CMake.

## BreadBowl-Embed routing rows (1.6.0)

BreadBowl-Embed v1.3 stores **16 unit routing vectors per passage** (256 dimensions, inner product / `DIST_IP`). Each LogosDB row is one slot; row `text` is compact JSON: `{"passage_id":"<id>","slot":0}` through slot 15. Value vectors for reranking live in a separate safetensors cache; reranking is `model.score()` in the Python example.

```javascript
const { DB, DIST_IP } = require('logosdb');

const SLOTS = 16;
const DIM = 256;

const db = new DB('/data/scifact-routing', {
  dim: DIM,
  distance: DIST_IP,
  efSearch: 512,
  maxElements: passageCount * SLOTS,
});

function slotText(passageId, slot) {
  return JSON.stringify({ passage_id: String(passageId), slot: Number(slot) });
}

// Insert 16 slots per passage (vectors must come from the encoder; see examples/node/breadbowl_slots.js).
```

Node does not run the PyTorch encoder. Use `examples/python/breadbowl_embed_demo.py` for encode, index, slot search, and `model.score()` rerank.

## LangChain.js

Optional peer dependency `@langchain/core`. Install when using the adapter:

```bash
npm install logosdb @langchain/core
```

```javascript
const { LogosDBVectorStore } = require('logosdb/langchain');
```

                                                             ##License

                                                             MIT — see[LICENSE](../ LICENSE)

                                                                 ##Links

        - GitHub : https :                     // github.com/jose-compu/logosdb
                            -Issues : https :  // github.com/jose-compu/logosdb/issues
                                               -Python bindings : `pip install logosdb`
