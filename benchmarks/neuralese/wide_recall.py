#!/usr/bin/env python3
"""Wide-dimension Neuralese recall/latency benchmark (synthetic, no model download)."""

from __future__ import annotations

import json
import statistics
import tempfile
import time
from pathlib import Path

import numpy as np

import logosdb
from logosdb import DIST_IP, DTYPE_FLOAT16, DTYPE_FLOAT32

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "benchmarks/neuralese/results/wide_4096.json"

N = 1000
N_QUERY = 50
TOP_K = 10
SEED = 203
M = 16
EF_CONSTRUCTION = 200
EF_SEARCH = 1600
MAX_ELEMENTS = 1000


def l2_normalize_rows(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (m / norms).astype(np.float32)


def brute_top10(db_vecs: np.ndarray, query: np.ndarray) -> set[int]:
    scores = db_vecs @ query
    idx = np.argpartition(-scores, kth=min(TOP_K, len(scores) - 1))[:TOP_K]
    return set(int(x) for x in idx)


def recall_at_10(hits, gt: set[int]) -> float:
    got = {h.id for h in hits}
    return len(got & gt) / TOP_K


def run_row(dim: int, dtype: int, label: str) -> dict:
    rng = np.random.default_rng(SEED)
    vecs = l2_normalize_rows(rng.standard_normal((N, dim), dtype=np.float32))
    queries = l2_normalize_rows(rng.standard_normal((N_QUERY, dim), dtype=np.float32))

    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "db"
        db = logosdb.DB(
            str(path),
            dim=dim,
            max_elements=MAX_ELEMENTS,
            M=M,
            ef_construction=EF_CONSTRUCTION,
            ef_search=EF_SEARCH,
            distance=DIST_IP,
            dtype=dtype,
        )
        for i in range(N):
            db.put(vecs[i])
        db.sync()

        vec_path = path / "vectors.bin"
        vec_size = vec_path.stat().st_size
        bytes_per_record = (vec_size - 32) / N

        lat: list[float] = []
        recalls: list[float] = []
        for qi in range(N_QUERY):
            q = queries[qi]
            gt = brute_top10(vecs, q)
            if qi < 10:
                db.search(q, top_k=TOP_K)
            t0 = time.perf_counter()
            hits = db.search(q, top_k=TOP_K)
            lat.append((time.perf_counter() - t0) * 1000.0)
            recalls.append(recall_at_10(hits, gt))

        lat.sort()
        p50 = statistics.median(lat)
        p95 = lat[int(0.95 * (len(lat) - 1))]

        return {
            "label": label,
            "dim": dim,
            "dtype": "float16" if dtype == DTYPE_FLOAT16 else "float32",
            "recall_at_10": float(np.mean(recalls)),
            "latency_ms_p50": p50,
            "latency_ms_p95": p95,
            "bytes_per_record": bytes_per_record,
        }


def cpu_name() -> str:
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            for line in f:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return "unknown"


def main() -> None:
    rows = [
        run_row(384, DTYPE_FLOAT32, "384 fp32"),
        run_row(384, DTYPE_FLOAT16, "384 fp16"),
        run_row(4096, DTYPE_FLOAT32, "4096 fp32"),
        run_row(4096, DTYPE_FLOAT16, "4096 fp16"),
    ]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    payload = {"seed": SEED, "N": N, "cpu": cpu_name(), "rows": rows}
    OUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print("| Row | Recall@10 | p50 ms | p95 ms | Bytes/record |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for r in rows:
        print(
            f"| {r['label']} | {r['recall_at_10']:.4f} | {r['latency_ms_p50']:.3f} | "
            f"{r['latency_ms_p95']:.3f} | {r['bytes_per_record']:.0f} |"
        )
    print()
    print(f"CPU: {cpu_name()} (HNSW index stays float32; bytes/record is vectors.bin only.)")


if __name__ == "__main__":
    main()