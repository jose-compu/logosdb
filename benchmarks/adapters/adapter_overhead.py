#!/usr/bin/env python3
"""Adapter overhead vs raw DB (synthetic unit vectors, no model download)."""

from __future__ import annotations

import json
import statistics
import tempfile
import time
from pathlib import Path

import numpy as np

from logosdb import DB, DIST_COSINE
from logosdb.langchain import LogosDBVectorStore
from logosdb.llamaindex import LogosDBIndex
from logosdb.vector_client import VectorClient

N = 10_000
DIM = 384
TOP_K = 10
WARMUP = 1
N_QUERY = 100
EF_SEARCH = 1600


def unit_vectors(n: int, dim: int) -> np.ndarray:
    out = np.zeros((n, dim), dtype=np.float32)
    for i in range(n):
        out[i, i % dim] = 1.0
    return out


def bench_queries(fn, queries: np.ndarray) -> tuple[float, float]:
    for _ in range(WARMUP):
        fn(queries[0])
    lat = []
    for q in queries:
        t0 = time.perf_counter()
        fn(q)
        lat.append((time.perf_counter() - t0) * 1000.0)
    lat.sort()
    p50 = statistics.median(lat)
    p95 = lat[int(0.95 * (len(lat) - 1))]
    return p50, p95


def main() -> None:
    vecs = unit_vectors(N, DIM)
    queries = vecs[:N_QUERY]
    ids = [str(i) for i in range(N)]

    rows: list[dict] = []

    with tempfile.TemporaryDirectory() as td:
        raw_path = Path(td) / "raw"
        db = DB(str(raw_path), dim=DIM, distance=DIST_COSINE, ef_search=EF_SEARCH)
        t0 = time.perf_counter()
        db.put_batch(vecs)
        raw_upsert_s = N / (time.perf_counter() - t0)
        p50, p95 = bench_queries(lambda q: db.search(q, top_k=TOP_K), queries)
        rows.append(
            {
                "path": "DB.put_batch / DB.search",
                "upsert_vec_per_s": raw_upsert_s,
                "query_p50_ms": p50,
                "query_p95_ms": p95,
            }
        )

        vc_path = Path(td) / "vc"
        client = VectorClient(str(vc_path), DIM, distance=DIST_COSINE, ef_search=EF_SEARCH)
        t0 = time.perf_counter()
        client.upsert(ids, vecs)
        vc_upsert_s = N / (time.perf_counter() - t0)
        p50, p95 = bench_queries(
            lambda q: client.query(q, top_k=TOP_K),
            queries,
        )
        rows.append(
            {
                "path": "VectorClient.upsert / VectorClient.query",
                "upsert_vec_per_s": vc_upsert_s,
                "query_p50_ms": p50,
                "query_p95_ms": p95,
            }
        )

        lc_path = Path(td) / "lc"
        store = LogosDBVectorStore(path=str(lc_path), dim=DIM, ef_search=EF_SEARCH)
        emb_list = [vecs[i] for i in range(N)]
        t0 = time.perf_counter()
        store.add_texts([f"t{i}" for i in range(N)], embeddings=emb_list, ids=ids)
        lc_upsert_s = N / (time.perf_counter() - t0)
        p50, p95 = bench_queries(
            lambda q: store.similarity_search_by_vector(q, k=TOP_K),
            queries,
        )
        rows.append(
            {
                "path": "LangChain add_texts / similarity_search_by_vector",
                "upsert_vec_per_s": lc_upsert_s,
                "query_p50_ms": p50,
                "query_p95_ms": p95,
            }
        )

        li_path = Path(td) / "li"
        from llama_index.core.schema import TextNode

        index = LogosDBIndex(uri=str(li_path), dim=DIM, ef_search=EF_SEARCH)
        nodes = [
            TextNode(id_=ids[i], text=f"t{i}", embedding=vecs[i].tolist())
            for i in range(N)
        ]
        t0 = time.perf_counter()
        index.add(nodes)
        li_upsert_s = N / (time.perf_counter() - t0)
        from llama_index.core.vector_stores.types import VectorStoreQuery

        def li_query(q: np.ndarray) -> None:
            index.query(VectorStoreQuery(query_embedding=q.tolist(), similarity_top_k=TOP_K))

        p50, p95 = bench_queries(li_query, queries)
        rows.append(
            {
                "path": "LlamaIndex add / query",
                "upsert_vec_per_s": li_upsert_s,
                "query_p50_ms": p50,
                "query_p95_ms": p95,
            }
        )

    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "n": N,
        "dim": DIM,
        "top_k": TOP_K,
        "queries": N_QUERY,
        "ef_search": EF_SEARCH,
        "rows": rows,
    }
    (out_dir / "adapter_overhead.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )

    print("| Path | Upsert vec/s | Query p50 (ms) | Query p95 (ms) |")
    print("| --- | ---: | ---: | ---: |")
    for r in rows:
        print(
            f"| {r['path']} | {r['upsert_vec_per_s']:.0f} | "
            f"{r['query_p50_ms']:.3f} | {r['query_p95_ms']:.3f} |"
        )


if __name__ == "__main__":
    main()