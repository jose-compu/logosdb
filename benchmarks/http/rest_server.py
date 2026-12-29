#!/usr/bin/env python3
"""Light benchmark: HTTP data plane overhead vs in-process VectorClient.

Upserts N vectors in batches of 100 and runs Q single-vector queries, once
through ``VectorClient`` directly and once through ``logosdb.http_server`` on
127.0.0.1 with a keep-alive connection. Reports upsert throughput and query
p50/p95 for both paths so the HTTP cost is visible. No model is downloaded.

    python benchmarks/http/rest_server.py            # writes results/rest_server.json
    python benchmarks/http/rest_server.py --out /tmp/rest.json
"""

from __future__ import annotations

import argparse
import http.client
import json
import platform
import statistics
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

import logosdb
from logosdb.http_server import create_server
from logosdb.vector_client import VectorClient

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "benchmarks/http/results/rest_server.json"

N = 5_000
DIM = 128
BATCH = 100
N_QUERY = 500
K = 10
SEED = 42
EF = 64


def pct(lat: list, q: float) -> float:
    s = sorted(lat)
    return s[min(int(q * len(s)), len(s) - 1)]


def run_inprocess(vecs: np.ndarray, queries: np.ndarray, root: str) -> dict:
    client = VectorClient(root, DIM, ef_search=EF, max_elements=N + 100)
    ids = [f"v{i}" for i in range(N)]
    t0 = time.perf_counter()
    for i in range(0, N, BATCH):
        client.upsert(ids[i : i + BATCH], vecs[i : i + BATCH])
    upsert_s = time.perf_counter() - t0
    lat = []
    for q in queries:
        t = time.perf_counter()
        client.query(q, top_k=K, include_metadata=False)
        lat.append(time.perf_counter() - t)
    return {
        "upsert_wall_s": upsert_s,
        "upserts_per_sec": N / upsert_s,
        "query_latency_s": {"p50": statistics.median(lat), "p95": pct(lat, 0.95)},
    }


def run_http(vecs: np.ndarray, queries: np.ndarray, root: str) -> dict:
    client = VectorClient(root, DIM, ef_search=EF, max_elements=N + 100)
    srv = create_server(client, port=0, quiet=True)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    host, port = srv.server_address[:2]
    conn = http.client.HTTPConnection(host, port, timeout=30)
    headers = {"Content-Type": "application/json"}

    def post(path: str, body: dict) -> dict:
        conn.request("POST", path, body=json.dumps(body), headers=headers)
        resp = conn.getresponse()
        data = resp.read()
        if resp.status != 200:
            raise RuntimeError(f"{path}: HTTP {resp.status} {data[:200]!r}")
        return json.loads(data)

    try:
        t0 = time.perf_counter()
        for i in range(0, N, BATCH):
            post(
                "/vectors/upsert",
                {"vectors": [{"id": f"v{j}", "values": vecs[j].tolist()} for j in range(i, min(i + BATCH, N))]},
            )
        upsert_s = time.perf_counter() - t0
        lat = []
        for q in queries:
            body = {"vector": q.tolist(), "topK": K}
            t = time.perf_counter()
            out = post("/query", body)
            lat.append(time.perf_counter() - t)
            assert len(out["matches"]) == K
    finally:
        conn.close()
        srv.shutdown()
        srv.server_close()
    return {
        "upsert_wall_s": upsert_s,
        "upserts_per_sec": N / upsert_s,
        "query_latency_s": {"p50": statistics.median(lat), "p95": pct(lat, 0.95)},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    rng = np.random.default_rng(SEED)
    vecs = rng.standard_normal((N, DIM)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    queries = rng.standard_normal((N_QUERY, DIM)).astype(np.float32)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)

    with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
        inproc = run_inprocess(vecs, queries, a)
        over_http = run_http(vecs, queries, b)

    out = {
        "fixture": {"n_vectors": N, "dim": DIM, "batch": BATCH, "n_queries": N_QUERY, "k": K, "ef_search": EF, "seed": SEED},
        "logosdb_version": logosdb.__version__,
        "machine": f"{platform.system()} {platform.machine()} python {platform.python_version()}",
        "in_process": inproc,
        "http_loopback": over_http,
        "http_query_p50_overhead_s": over_http["query_latency_s"]["p50"] - inproc["query_latency_s"]["p50"],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
