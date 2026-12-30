[![LogosDB MCP server](https://mcprush.com/badge/logosdb-mcp/card.svg)](https://mcprush.com/to/logosdb-mcp?ref=badge)

[![LogosDB v1.16.0 release banner](assets/banners/linkedin-v1.16.0.png)](https://github.com/jose-compu/logosdb/releases/tag/v1.16.0)

[![CI](https://github.com/jose-compu/logosdb/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/jose-compu/logosdb/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/logosdb.svg)](https://pypi.org/project/logosdb/)
[![npm](https://img.shields.io/npm/v/logosdb.svg)](https://www.npmjs.com/package/logosdb)

LogosDB is an embedded vector database for agent memory and RAG. The C++ core stores vectors in mmap-backed files and searches them with HNSW (hnswlib). Python and Node bindings wrap the same on-disk format. The [`logosdb-mcp-server`](mcp/README.md) package adds a local MCP server for Claude Code, Codex, and other MCP clients.

## Packages (release 1.16.0)

| Package | Version | Install |
|---------|---------|---------|
| [logosdb](https://pypi.org/project/logosdb/) (Python / PyPI) | 1.16.0 | `pip install logosdb==1.16.0` |
| [logosdb](https://www.npmjs.com/package/logosdb) (Node.js) | 1.16.0 | `npm install logosdb@1.16.0` |
| [logosdb-mcp-server](https://www.npmjs.com/package/logosdb-mcp-server) | 1.4.16 | `npm install logosdb-mcp-server@1.4.16` |
| [n8n-nodes-logosdb](https://www.npmjs.com/package/n8n-nodes-logosdb) | 1.1.0 | `npm install n8n-nodes-logosdb@1.1.0` |

See [CONTRIBUTING.md](CONTRIBUTING.md) to build the C++ library from source.

**Releases:** [GitHub releases](https://github.com/jose-compu/logosdb/releases) and [CHANGELOG](CHANGELOG).

## Framework adapters (1.13.0)

Python optional extras and Node subpath wrap the same on-disk vector DB with caller ids and metadata tags. Usage details: [docs/framework-adapters.md](docs/framework-adapters.md).

```bash
pip install 'logosdb[langchain]'
```

```bash
pip install 'logosdb[llama-index]'
```

```bash
npm install logosdb @langchain/core
```

## Features

- HNSW ANN search with cosine, inner product, or L2; optional timestamp and id filters, batch search, and hybrid lexical fusion.
- Optional **Neuralese producer** tag (`producer.json`: model id, layer point, dim, dtype) on create/open; vector-only rows with null or empty text (1.12.0).
- Wide embedding dims **2048 / 4096 / 8192** and fp16 at 4096; MCP `put_vectors` / `query_vectors` without an embedder (1.12.0).
- Default HNSW `ef_search` is **1600** (tunable at runtime and per query, max **4096** via `logosdb_set_ef_search`); open and per-query search caps enforce documented limits (1.11.0).
- Optional `max_text`, directory `exclusive` flock (`logosdb.lock`), and HNSW `random_seed` on new indexes (1.11.0).
- `stats()` and `logosdb_stats_ex` expose row counts, `ef_search`, `index_capacity`, `grow_events`, `tombstone_ratio`, and `compact_hint`.
- `sync()`, `compact`, and optional float16/int8 storage dtypes on Python and Node.
- Thread-safe API on one open handle; single-writer per database directory.
- LangChain, LlamaIndex, and other Python adapters; MCP tools for index/search over project files.
- Optional Pinecone-like HTTP data plane (`logosdb-http`): upsert, query, fetch, delete, describe, OpenAPI; localhost by default, API key for remote binds (1.15.0).
- `lockFile(path)` in the Node addon: non-blocking exclusive file lock (`flock` / `LockFileEx`), used by logos-ml for its workspace lock (1.16.0).

Local embeddings for examples and the MCP server use **MiniLM** (`sentence-transformers/all-MiniLM-L6-v2` in Python, `Xenova/all-MiniLM-L6-v2` in Node unless `TRANSFORMERS_MODEL` is set). **BreadBowl-Embed** is optional, Python only. See [docs/breadbowl-embed.md](docs/breadbowl-embed.md).

## Benchmark (in-repo fixture)

100k vectors, 128 dimensions, cosine, unfiltered search, `ef_search=1600` (see [docs/benchmarks.md](docs/benchmarks.md) and `benchmarks/core/results/filter_bitmap.json`):

| Metric | Value |
|--------|-------|
| recall@10 | 0.954 |
| p50 search latency | ~2.3 ms |

## Python quickstart

Vectors are supplied by the caller (embedding step not included except in the optional MiniLM example below).

```bash
pip install logosdb==1.12.0
```

```python
import shutil
import numpy as np
import logosdb

path = "/tmp/logosdb-readme-python"
shutil.rmtree(path, ignore_errors=True)

db = logosdb.DB(path, dim=8, distance=logosdb.DIST_COSINE)
vec = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8], dtype=np.float32)
row_id = db.put(vec, text="hello", timestamp="2026-01-01T00:00:00Z")

db.set_ef_search(1600)
hits = db.search(vec, top_k=1)
stats = db.stats()
assert stats["ef_search"] == 1600 and stats["rows_live"] == 1 and hits[0].id == row_id
print(f"score={hits[0].score:.4f} rows_live={stats['rows_live']}")
```

Optional local MiniLM (downloads model weights on first run):

```bash
pip install logosdb==1.12.0 sentence-transformers
```

```python
import shutil
import logosdb
from sentence_transformers import SentenceTransformer

path = "/tmp/logosdb-readme-minilm"
shutil.rmtree(path, ignore_errors=True)

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
dim = model.get_embedding_dimension()

db = logosdb.DB(path, dim=dim, distance=logosdb.DIST_COSINE)
text = "Retry with exponential backoff reduces transient failures."
db.put(model.encode(text).astype("float32"), text=text, timestamp="2026-05-06T09:00:00Z")

query = model.encode("How do retries affect failures?").astype("float32")
hit = db.search(query, top_k=1)[0]
print(hit.text)
```

More Python APIs (batch NDJSON, `compact`, integrations): [examples/python/](examples/python/) and [python/logosdb/_core.pyi](python/logosdb/_core.pyi).

## Node quickstart

```bash
npm install logosdb@1.12.0
```

```javascript
const fs = require('fs');
const { DB, DIST_COSINE } = require('logosdb');

const path = '/tmp/logosdb-readme-node';
fs.rmSync(path, { recursive: true, force: true });

const db = new DB(path, { dim: 8, distance: DIST_COSINE });
const vec = new Float32Array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]);
const id = db.put(vec, 'hello', '2026-01-01T00:00:00Z');

db.setEfSearch(1600);
const hits = db.search(vec, 1);
const stats = db.stats();
if (stats.ef_search !== 1600 || stats.rows_live !== 1 || hits[0].id !== id) {
  throw new Error('unexpected stats or hits');
}
console.log(`score=${hits[0].score.toFixed(4)} rows_live=${stats.rows_live}`);
db.close();
```

Details: [nodejs/README.md](nodejs/README.md).

## MCP server

[`logosdb-mcp-server`](mcp/README.md) indexes files and text into namespaced databases on disk. Configure `.claude/mcp.json` (this repo ships an example) or run:

```bash
npm install logosdb-mcp-server@1.4.16
```

Setup, tools, chunking, and embedding providers are documented in [mcp/README.md](mcp/README.md). Codex users: [plugins/codex-semantic-memory](plugins/codex-semantic-memory/README.md).

## HTTP service

LogosDB is embedded first. When a tool cannot load the library (remote n8n, another language, a separate container), `logosdb-http` serves one root over a Pinecone-like JSON API:

```bash
logosdb-http --root ./vectors --dim 384          # binds 127.0.0.1:8080
LOGOSDB_HTTP_API_KEY=... logosdb-http --root ./vectors --dim 384 --host 0.0.0.0
```

Routes: `POST /vectors/upsert`, `POST /query`, `POST /vectors/fetch`, `POST /vectors/delete`, `GET /describe`, `GET /openapi.json`. Namespaces are isolated. Binding outside localhost requires an API key (`Api-Key` header).

**Single writer:** one server process owns the root directory; do not open the same root from another process while it runs.

Details, options, and curl examples: [docs/http-service.md](docs/http-service.md).

## logos-ml (0.1.0, in this repository)

[`logos-ml/`](logos-ml/README.md) is the classical-ML layer on LogosDB (Node ESM). 0.1.0 ships the workspace, a manifest that pins the model by Hub revision and sha256, an ONNX embedder (MiniLM by default), JSON envelopes, a JSON keymap and a workspace lock. The model gate (`logos-ml/bench/model_gate.py`) measured the ONNX candidates on CPU and kept MiniLM as the default. BreadBowl-Embed stays opt-in and Python only. logos-ml is not on npm yet.

## Roadmap

### **SHIPPED** [1.16.0](https://github.com/jose-compu/logosdb/releases/tag/v1.16.0) - minor - logos-ml 0.1.0 and model gate

  * [#173](https://github.com/jose-compu/logosdb/issues/173) `logos-ml` 0.1.0 workspace, pinned ONNX embedder, envelopes, keymap and lock; [#200](https://github.com/jose-compu/logosdb/issues/200) model gate (MiniLM stays default, BreadBowl opt-in). `logosdb-mcp-server` **1.4.16**, Codex plugin **0.3.9**.

### **SHIPPED** [1.15.0](https://github.com/jose-compu/logosdb/releases/tag/v1.15.0) - minor - HTTP data plane and benchmark gate

  * [#124](https://github.com/jose-compu/logosdb/issues/124) `logosdb-http` Pinecone-like REST over `VectorClient`; [#199](https://github.com/jose-compu/logosdb/issues/199) benchmark regression gate. `logosdb-mcp-server` **1.4.15**, Codex plugin **0.3.8**.

### **SHIPPED** [1.14.0](https://github.com/jose-compu/logosdb/releases/tag/v1.14.0) - minor - Core identity and payload

  * [#170](https://github.com/jose-compu/logosdb/issues/170) `logosdb_replace`; [#143](https://github.com/jose-compu/logosdb/issues/143) external string keys (experimental); [#171](https://github.com/jose-compu/logosdb/issues/171) `payload.bin` integer filters (experimental). `logosdb-mcp-server` **1.4.14**, Codex plugin **0.3.7**.

### **SHIPPED** [1.13.0](https://github.com/jose-compu/logosdb/releases/tag/v1.13.0) — minor — Framework adapters

  * [#123](https://github.com/jose-compu/logosdb/issues/123) VectorClient; [#125](https://github.com/jose-compu/logosdb/issues/125) LangChain; [#126](https://github.com/jose-compu/logosdb/issues/126) LlamaIndex; [#127](https://github.com/jose-compu/logosdb/issues/127) LangChain.js. `logosdb-mcp-server` **1.4.13**, Codex plugin **0.3.6**.

### **SHIPPED** [1.12.0](https://github.com/jose-compu/logosdb/releases/tag/v1.12.0) — minor — Neuralese memory

  * [#203](https://github.com/jose-compu/logosdb/issues/203) optional `producer.json` sidecar, wide-dimension vectors, MCP neuralese put/query. `logosdb-mcp-server` **1.4.12**, Codex plugin **0.3.5**.

### **SHIPPED** [1.11.0](https://github.com/jose-compu/logosdb/releases/tag/v1.11.0) — minor — hardening

  * [#166](https://github.com/jose-compu/logosdb/issues/166) search caps; [#167](https://github.com/jose-compu/logosdb/issues/167) fuzz harnesses; [#168](https://github.com/jose-compu/logosdb/issues/168) `max_text` / exclusive flock; [#169](https://github.com/jose-compu/logosdb/issues/169) `random_seed`; [#111](https://github.com/jose-compu/logosdb/issues/111) Python adapter audit. `logosdb-mcp-server` **1.4.11**, Codex plugin **0.3.4**.

Open work: [issues](https://github.com/jose-compu/logosdb/issues?q=is%3Aissue+is%3Aopen).

Shipped milestone notes: [docs/release-milestones.md](docs/release-milestones.md). Classical ML and the path to 2.0.0: [docs/roadmap-2.0.md](docs/roadmap-2.0.md).

## Documentation

| Topic | Doc |
|-------|-----|
| Search filters, `ef_search`, capacity | [docs/search-and-capacity.md](docs/search-and-capacity.md) |
| Disk and RAM sizing | [docs/sizing.md](docs/sizing.md) |
| On-prem RAG patterns | [docs/rag-on-prem.md](docs/rag-on-prem.md) |
| BreadBowl-Embed slots | [docs/breadbowl-embed.md](docs/breadbowl-embed.md) |
| logos-ml workspace and model gate | [logos-ml/README.md](logos-ml/README.md) |
| Benchmarks and VectorDB Bench | [docs/benchmarks.md](docs/benchmarks.md) |
| HTTP service (Pinecone-like REST) | [docs/http-service.md](docs/http-service.md) |
| C/C++ API | [include/logosdb/logosdb.h](include/logosdb/logosdb.h), [docs/api-examples.md](docs/api-examples.md) |
| Security | [SECURITY.md](SECURITY.md) |

Site: [jose-compu.github.io/logosdb/](https://jose-compu.github.io/logosdb/)

## Contributing and license

Contributions: [CONTRIBUTING.md](CONTRIBUTING.md). Code of conduct: [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).

MIT License. See [LICENSE](LICENSE).