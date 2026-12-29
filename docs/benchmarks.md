# Benchmarks

## 100k recall fixture (1.10.0)

100k vectors, 128 dimensions, cosine, `ef_search=1600`, unfiltered search. Source: `benchmarks/core/results/filter_bitmap.json` on this repository.

| Metric | Value |
|--------|-------|
| recall@10 | 0.954 |
| p50 search latency | ~2.3 ms |

## logosdb-bench (ballpark)

Here is a performance report from the included `logosdb-bench` program. The results are somewhat noisy, but should be enough to get a ballpark performance estimate.

## Setup

We use databases with 1K, 10K, and 100K vectors. Each vector has 2048 dimensions (matching typical LLM embedding sizes). Vectors are L2-normalized random unit vectors.

*(Numbers below are illustrative ballparks; absolute values depend on hardware and build flags. Relative HNSW vs brute-force behavior is what to focus on.)*

    LogosDB:    version 1.8.0
    CPU:        Apple M-series (ARM64)
    Dim:        2048
    HNSW M:     16, ef_construction: 200, ef_search: 50

## Write performance

    put (1K vectors):    ~50 µs/op   (~20,000 inserts/sec)
    put (10K vectors):   ~80 µs/op   (~12,500 inserts/sec)
    put (100K vectors):  ~120 µs/op  (~8,300 inserts/sec)

Each "op" above corresponds to a write of a single vector + metadata + HNSW index update.

## Search performance

    HNSW top-5 (1K):     ~0.1 ms/query
    HNSW top-5 (10K):    ~0.3 ms/query
    HNSW top-5 (100K):   ~1.2 ms/query

    Brute-force top-5 (1K):    ~0.3 ms/query
    Brute-force top-5 (10K):   ~2.5 ms/query
    Brute-force top-5 (100K):  ~25 ms/query

HNSW maintains sub-linear scaling while brute-force grows linearly with database size. At 100K vectors, HNSW is roughly 20x faster.

## VectorDB Bench

[VectorDB Bench](https://github.com/zilliztech/VectorDBBench) is the standard open-source harness for comparing vector databases at realistic scale (load, optimize, serial/concurrent search, recall). LogosDB is integrated as a first-class backend:

| Location | Role |
|----------|------|
| `vectordb_bench/backend/clients/logosdb/` | Client: `config.py`, `logosdb.py`, `cli.py` |
| `vectordb_bench/backend/clients/__init__.py` | `DB.LogosDB` enum + `init_cls` / `config_cls` / `case_config_cls` mappings |
| `vectordb_bench/cli/vectordbbench.py` | CLI subcommand `logosdb` |
| `pyproject.toml` | Optional extra `logosdb` (installs the Python bindings used by the client) |

### Results — `Performance1536D50K` (2026-05-17)

OpenAI embeddings, **50K** vectors, **1536** dimensions, **cosine** distance. Serial search only (`--skip-search-concurrent`). Absolute timings depend on hardware; recall/NDCG are the primary cross-database comparators.

| Metric | Value |
|--------|-------|
| Load duration | 340.4 s |
| Insert duration | 339.6 s |
| Optimize duration | 0.8 s |
| Serial latency p99 | 4.6 ms |
| Serial latency p95 | 4.0 ms |
| Recall@100 | **0.9347** |
| NDCG | **0.9464** |

Raw JSON: `vectordb_bench/results/LogosDB/result_20260517_*.json` (under your VectorDB Bench checkout).

### Re-run

From a VectorDB Bench tree with the LogosDB client installed (`pip install -e '.[logosdb]'` or equivalent):

```bash
.venv/bin/python3.12 -m vectordb_bench.cli.vectordbbench logosdb \
  --uri /tmp/vectordbbench_logosdb \
  --case-type Performance1536D50K \
  --skip-search-concurrent
```

Use a fresh `--uri` directory per run. Set `OPENAI_API_KEY` (or the embedding provider your case expects) before starting.

## Results — `glove-25-angular` (qdrant/vector-db-benchmark)

Standard [qdrant/vector-db-benchmark](https://github.com/qdrant/vector-db-benchmark) harness, **1.18M × 25** vectors, **cosine** distance (angular). Serial search.

| Metric | Value |
|--------|-------|
| Upload time | 345 s |
| Mean precision@10 | 0.939 |
| RPS | 9,401 |
| Mean latency | 0.092 ms |
| p99 latency | 0.146 ms |

Source: [qdrant/vector-db-benchmark](https://github.com/qdrant/vector-db-benchmark).

## Benchmark vs ChromaDB

```bash
logosdb-bench --dim 2048 --counts 1000,10000,100000
```

| Metric | ChromaDB | LogosDB |
|--------|----------|---------|
| Language | Python + C (hnswlib) | Pure C/C++ |
| Search algorithm | HNSW | HNSW (same hnswlib) |
| Storage | SQLite + Parquet | Binary mmap + JSONL |
| Startup overhead | Python runtime + deps | Zero (linked library) |
| Embedding generation | Built-in (Sentence Transformers) | External (caller provides vectors) |
| Target use case | General-purpose vector store | Embedded LLM inference memory |
| Search latency (100K, dim=2048) | ~5-10 ms | ~1-3 ms |
| Memory footprint (100K, dim=2048) | ~1.5 GB (Python + SQLite) | ~800 MB (mmap) |
| Cold start | ~2-5 s (Python imports) | <10 ms |
| Dependencies | Python, NumPy, SQLite, hnswlib | hnswlib (header-only, vendored) |

LogosDB uses the same HNSW implementation as ChromaDB (hnswlib) but eliminates Python overhead, SQLite serialization, and Sentence Transformer coupling. The result is a leaner library optimized for the single use case of embedded semantic memory for LLM inference.


## HTTP data plane overhead (1.15.0)

`benchmarks/http/rest_server.py`: 5,000 x 128-dim vectors upserted in batches
of 100, then 500 top-10 queries (`ef_search=64`), once through `VectorClient`
in process and once through `logosdb-http` on 127.0.0.1 with a keep-alive
connection. Linux x86_64, Python 3.9 (`benchmarks/http/results/rest_server.json`):

| Path | Upserts/s | Query p50 | Query p95 |
|---|---|---|---|
| In process (`VectorClient`) | 5,927 | 0.090 ms | 0.105 ms |
| HTTP loopback (`logosdb-http`) | 3,594 | 0.574 ms | 0.673 ms |

HTTP adds about 0.5 ms per query, mostly JSON encoding of the 128 floats and
the request round trip. Use the in-process APIs when you can load them.

## Weekly benchmark gate

`.github/workflows/bench.yml` reruns `benchmarks/core/search_primitives.py`
and `benchmarks/core/capacity_growth.py` every week on `ubuntu-24.04` and
fails on a recall@10 drop above 0.01 or a slowdown above 25% against
`benchmarks/core/results/ci_baseline.json`. See CONTRIBUTING.md for how to
refresh the baseline.
