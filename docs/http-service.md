# HTTP service (Pinecone-like data plane)

`logosdb-http` is a small HTTP server in the Python package that exposes one
LogosDB root over a Pinecone-like JSON data plane: upsert, query, fetch,
delete, and describe. It wraps [`VectorClient`](framework-adapters.md), so ids,
metadata, filters, and namespaces behave exactly as they do in process.

Use it when a tool cannot load the native addon or Python module (remote n8n,
another language, a container next to your app). For in-process use, the
Python, Node, and C APIs are faster and simpler.

> **Single writer.** One server process owns the root directory. Do not run a
> second server, or open the same root with `DB` / `VectorClient` in another
> process, while the server is running. Requests inside the server are
> serialized with a lock. Multi-process writers are not supported.

## Run

```bash
pip install logosdb
logosdb-http --root ./vectors --dim 384
# logosdb-http listening on http://127.0.0.1:8080 (no API key; single writer on ./vectors)
```

| Option | Env | Default |
|---|---|---|
| `--root` | | required; one sub-directory per namespace |
| `--dim` | | required |
| `--host` | `LOGOSDB_HTTP_HOST` | `127.0.0.1` |
| `--port` | `LOGOSDB_HTTP_PORT` | `8080` |
| `--namespace` | | `default` (used when a request has no `namespace`) |
| `--max-body-bytes` | | `16777216` (16 MiB) |
| `--ef-search`, `--max-elements` | | `1600`, `1000000` |
| API key | `LOGOSDB_HTTP_API_KEY` | unset |
| `--allow-unauthenticated` | | off |
| `--print-openapi` | | print the OpenAPI document and exit |

### Safe defaults

- The server binds to `127.0.0.1` only. Nothing outside the machine can reach it.
- Binding to any other address (for example `--host 0.0.0.0`) is refused unless
  `LOGOSDB_HTTP_API_KEY` is set. `--allow-unauthenticated` overrides this; only
  use it behind a proxy that does its own auth.
- With an API key set, every route except `GET /healthz` needs the `Api-Key`
  header (or `Authorization: Bearer <key>`). Keys are compared in constant time.
  The key is read from the environment so it does not show up in process lists.
- Bodies above `--max-body-bytes` get `413`; upserts are capped at 1000 vectors
  and fetch/delete at 1000 ids per request.
- The server speaks plain HTTP. Put TLS in front of it (a reverse proxy) if it
  leaves the host.

## Routes

All bodies are JSON. Errors return `{"error": {"code": <status>, "message": "..."}}`.
Field names follow Pinecone (`topK`, `includeValues`, `includeMetadata`);
snake_case aliases (`top_k`, `include_values`, `include_metadata`) are accepted.

| Operation | Route | Body | Response |
|---|---|---|---|
| Upsert | `POST /vectors/upsert` | `{"vectors": [{"id", "values", "metadata"?, "text"?}], "namespace"?}` | `{"upsertedCount": n}` |
| Query | `POST /query` | `{"vector", "topK"?, "filter"?, "includeValues"?, "includeMetadata"?, "namespace"?}` | `{"matches": [{"id", "score", "values"?, "metadata"?, "text"?}], "namespace"}` |
| Fetch | `POST /vectors/fetch` or `GET /vectors/fetch?ids=a&ids=b&namespace=x` | `{"ids": [...], "namespace"?}` | `{"vectors": {id: {"id", "values", "metadata", "text"?}}, "namespace"}` |
| Delete | `POST /vectors/delete` | `{"ids"?: [...], "filter"?: {...}, "namespace"?}` | `{"deletedCount": n}` |
| Describe | `GET /describe` (alias `GET/POST /describe_index_stats`) | | `{"dimension", "totalVectorCount", "namespaces": {ns: {"vectorCount"}}}` |
| OpenAPI | `GET /openapi.json` | | OpenAPI 3.0 document |
| Health | `GET /healthz` | | `{"status": "ok"}` (no auth) |

Notes:

- Upserting an existing id overwrites its vector, metadata, and text.
- `filter` uses the same operators as `VectorClient` metadata filters:
  equality, `$eq`, `$ne`, `$gt`, `$gte`, `$lt`, `$lte`, `$in`, `$nin`, `$exists`, combined
  with AND at the top level.
- `text` is a LogosDB extension for the stored passage; Pinecone clients can
  ignore it.
- `deleteAll` is not supported; delete by `ids` or `filter`.
- Namespaces are isolated directories under `--root`. A query, fetch, or delete
  never sees rows from another namespace. Names use `[A-Za-z0-9_.-]` only.

## Example

```bash
curl -s localhost:8080/vectors/upsert -H 'Content-Type: application/json' -d '{
  "namespace": "docs",
  "vectors": [
    {"id": "a", "values": [1, 0, 0, 0], "metadata": {"year": 2024}, "text": "alpha"},
    {"id": "b", "values": [0, 1, 0, 0], "metadata": {"year": 2020}}
  ]}'
# {"upsertedCount":2}

curl -s localhost:8080/query -H 'Content-Type: application/json' -d '{
  "namespace": "docs", "vector": [1, 0, 0, 0], "topK": 2,
  "filter": {"year": {"$gte": 2022}}, "includeMetadata": true}'
# {"matches":[{"id":"a","score":1.0,"metadata":{"year":2024},"text":"alpha"}],"namespace":"docs"}

curl -s localhost:8080/describe
# {"dimension":4,"totalVectorCount":2,"namespaces":{"docs":{"vectorCount":2}}}
```

From Python, without the server:

```python
from logosdb.http_server import create_server
from logosdb.vector_client import VectorClient

srv = create_server(VectorClient("./vectors", 384), port=8080)
srv.serve_forever()
```

## Benchmark

`benchmarks/http/rest_server.py` upserts 5,000 x 128-dim vectors in batches
of 100 and runs 500 top-10 queries, in process and over loopback HTTP with a
keep-alive connection. Results: `benchmarks/http/results/rest_server.json`.
