from __future__ import annotations

import json
import os
import tempfile
import time
import numpy as np
import logosdb


def _norm_rows(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms > 0, norms, 1.0)
    return (mat / norms).astype(np.float32)


def bench_replace_vs_update(n_ops: int = 1000, dim: int = 128) -> dict:
    rng = np.random.default_rng(42)
    base = _norm_rows(rng.standard_normal((n_ops, dim)))
    fresh = _norm_rows(rng.standard_normal((n_ops, dim)))

    with tempfile.TemporaryDirectory(prefix="logosdb-bench-rep-") as tmp:
        db_rep = logosdb.DB(os.path.join(tmp, "rep"), dim=dim, max_elements=n_ops, distance=logosdb.DIST_COSINE)
        db_rep.put_batch(base)
        t0 = time.perf_counter()
        for i in range(n_ops):
            db_rep.replace(i, fresh[i])
        rep_ms = (time.perf_counter() - t0) * 1000.0
        rep_stats = db_rep.stats()

        db_upd = logosdb.DB(os.path.join(tmp, "upd"), dim=dim, max_elements=n_ops, distance=logosdb.DIST_COSINE)
        db_upd.put_batch(base)
        t0 = time.perf_counter()
        for i in range(n_ops):
            db_upd.update(i, fresh[i])
        upd_ms = (time.perf_counter() - t0) * 1000.0
        upd_stats = db_upd.stats()

    return {
        "n_ops": n_ops,
        "dim": dim,
        "replace": {
            "wall_ms": round(rep_ms, 2),
            "ms_per_op": round(rep_ms / n_ops, 4),
            "rows_total": int(rep_stats["rows_total"]),
            "rows_live": int(rep_stats["rows_live"]),
            "tombstones": int(rep_stats["tombstones"]),
            "index_capacity": int(rep_stats["index_capacity"]),
        },
        "update": {
            "wall_ms": round(upd_ms, 2),
            "ms_per_op": round(upd_ms / n_ops, 4),
            "rows_total": int(upd_stats["rows_total"]),
            "rows_live": int(upd_stats["rows_live"]),
            "tombstones": int(upd_stats["tombstones"]),
            "index_capacity": int(upd_stats["index_capacity"]),
        },
    }


def bench_payload_filter(n_rows: int = 10000, dim: int = 128, n_queries: int = 100, top_k: int = 10) -> dict:
    rng = np.random.default_rng(42)
    vecs = _norm_rows(rng.standard_normal((n_rows, dim)))
    queries = _norm_rows(rng.standard_normal((n_queries, dim)))
    ids = np.arange(n_rows, dtype=np.uint64)
    labels = (ids % 10).astype(np.uint32)
    ys = rng.random(n_rows).astype(np.float32)
    tag_bits = ((1 << (ids % 4)) | (1 << (4 + (ids % 4)))).astype(np.uint64)

    with tempfile.TemporaryDirectory(prefix="logosdb-bench-pay-") as tmp:
        db = logosdb.DB(os.path.join(tmp, "pay"), dim=dim, max_elements=n_rows, ef_search=128, distance=logosdb.DIST_COSINE)
        db.put_batch(vecs)
        db.set_payload_batch(ids, labels, ys, tag_bits)

        def measure(fn, verify_fn=None):
            times = []
            for q in queries:
                t0 = time.perf_counter()
                hits = fn(q)
                times.append((time.perf_counter() - t0) * 1000.0)
                if verify_fn:
                    for h in hits:
                        assert verify_fn(h.id)
            arr = np.array(times)
            return {
                "median_ms": round(float(np.median(arr)), 3),
                "p95_ms": round(float(np.percentile(arr, 95)), 3),
                "mean_ms": round(float(np.mean(arr)), 3),
            }

        unfiltered = measure(lambda q: db.search(q, top_k=top_k))
        by_label = measure(
            lambda q: db.search_payload(q, top_k=top_k, label=3),
            verify_fn=lambda rid: (rid % 10) == 3,
        )
        by_tags = measure(
            lambda q: db.search_payload(q, top_k=top_k, tag_bits_all=0b00010001),
            verify_fn=lambda rid: (int(tag_bits[rid]) & 0b00010001) == 0b00010001,
        )

    return {
        "n_rows": n_rows,
        "dim": dim,
        "ef_search": 128,
        "n_queries": n_queries,
        "top_k": top_k,
        "unfiltered": unfiltered,
        "label_10pct": by_label,
        "tag_bits_25pct": by_tags,
    }


def main() -> None:
    out = {
        "replace_vs_update": bench_replace_vs_update(),
        "payload_filter": bench_payload_filter(),
    }
    res_dir = os.path.join(os.path.dirname(__file__), "results")
    os.makedirs(res_dir, exist_ok=True)
    out_path = os.path.join(res_dir, "identity_payload.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
        f.write("\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
