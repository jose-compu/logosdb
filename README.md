[![LogosDB MCP server](https://mcprush.com/badge/logosdb-mcp/card.svg)](https://mcprush.com/to/logosdb-mcp?ref=badge)

[![LogosDB v1.10.0 release banner](assets/banners/linkedin-v1.10.0.png)](https://github.com/jose-compu/logosdb/releases/tag/v1.10.0)

[![CI](https://github.com/jose-compu/logosdb/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/jose-compu/logosdb/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/logosdb.svg)](https://pypi.org/project/logosdb/)
[![npm](https://img.shields.io/npm/v/logosdb.svg)](https://www.npmjs.com/package/logosdb)

LogosDB is an embedded vector database for agent memory and RAG. The C++ core stores vectors in mmap-backed files and searches them with HNSW (hnswlib). Python and Node bindings wrap the same on-disk format. The [`logosdb-mcp-server`](mcp/README.md) package adds a local MCP server for Claude Code, Codex, and other MCP clients.

## Install (1.10.0)

| Package | Install |
|---------|---------|
| Python | `pip install logosdb==1.10.0` |
| Node.js | `npm install logosdb@1.10.0` |
| MCP server | `npm install logosdb-mcp-server@1.4.10` |

See [CONTRIBUTING.md](CONTRIBUTING.md) to build the C++ library from source.

**Releases:** [GitHub releases](https://github.com/jose-compu/logosdb/releases) and [CHANGELOG](CHANGELOG).

## Features

- HNSW ANN search with cosine, inner product, or L2; optional timestamp and id filters, batch search, and hybrid lexical fusion.
- Default HNSW `ef_search` is **1600** (tunable at runtime and per query, max **4096** via `logosdb_set_ef_search`).
- `stats()` and `logosdb_stats_ex` expose row counts, `ef_search`, `index_capacity`, `grow_events`, `tombstone_ratio`, and `compact_hint`.
- `sync()`, `compact`, and optional float16/int8 storage dtypes on Python and Node.
- Thread-safe API on one open handle; single-writer per database directory.
- LangChain, LlamaIndex, and other Python adapters; MCP tools for index/search over project files.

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
pip install logosdb==1.10.0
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
pip install logosdb==1.10.0 sentence-transformers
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
npm install logosdb@1.10.0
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
npm install logosdb-mcp-server@1.4.10
```

Setup, tools, chunking, and embedding providers are documented in [mcp/README.md](mcp/README.md). Codex users: [plugins/codex-semantic-memory](plugins/codex-semantic-memory/README.md).

## Roadmap

Open work: [issues](https://github.com/jose-compu/logosdb/issues?q=is%3Aissue+is%3Aopen). Next minor release **1.11.0** (hardening): cap search parameters ([#166](https://github.com/jose-compu/logosdb/issues/166)), fuzz malformed inputs ([#167](https://github.com/jose-compu/logosdb/issues/167)), optional `max_text` / exclusive flock ([#168](https://github.com/jose-compu/logosdb/issues/168)), HNSW `random_seed` ([#169](https://github.com/jose-compu/logosdb/issues/169)), Python adapter security audit ([#111](https://github.com/jose-compu/logosdb/issues/111)).

Shipped milestone notes: [docs/release-milestones.md](docs/release-milestones.md). Classical ML and the path to 2.0.0: [docs/roadmap-2.0.md](docs/roadmap-2.0.md).

## Documentation

| Topic | Doc |
|-------|-----|
| Search filters, `ef_search`, capacity | [docs/search-and-capacity.md](docs/search-and-capacity.md) |
| Disk and RAM sizing | [docs/sizing.md](docs/sizing.md) |
| On-prem RAG patterns | [docs/rag-on-prem.md](docs/rag-on-prem.md) |
| BreadBowl-Embed slots | [docs/breadbowl-embed.md](docs/breadbowl-embed.md) |
| Benchmarks and VectorDB Bench | [docs/benchmarks.md](docs/benchmarks.md) |
| C/C++ API | [include/logosdb/logosdb.h](include/logosdb/logosdb.h), [docs/api-examples.md](docs/api-examples.md) |
| Security | [SECURITY.md](SECURITY.md) |

Site: [jose-compu.github.io/logosdb/](https://jose-compu.github.io/logosdb/)

## Contributing and license

Contributions: [CONTRIBUTING.md](CONTRIBUTING.md). Code of conduct: [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).

MIT License. See [LICENSE](LICENSE).