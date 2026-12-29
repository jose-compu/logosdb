#!/usr/bin/env python3
"""Search-primitives benchmark.

The default mode (no flags) also runs weekly in `.github/workflows/bench.yml`,
which writes to a temporary path with `--out` and compares against
`benchmarks/core/results/ci_baseline.json` (see CONTRIBUTING.md).
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from pathlib import Path

import numpy as np

import logosdb

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "benchmarks/core/results/search_primitives.json"
FILTER_OUT = ROOT / "benchmarks/core/results/filter_bitmap.json"
EF_SWEEP_OUT = ROOT / "benchmarks/core/results/ef_sweep.json"

N = 10_000
DIM = 128
SEED = 42
N_QUERY = 100
K = 10

FILTER_N = 100_000
FILTER_TOMBSTONE_FRAC = 0.01

SWEEP_EF_100K = [50, 64, 100, 200, 400, 800, 1600, 3200, 4096]
EF_SWEEP_EF = [10, 16, 32, 50, 100, 200, 400]


def l2_normalize(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return m / norms


def brute_topk(db_vecs: np.ndarray, query: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    scores = db_vecs @ query
    idx = np.argpartition(-scores, kth=min(k, len(scores) - 1))[:k]
    idx = idx[np.argsort(-scores[idx])]
    return idx.astype(np.uint64), scores[idx].astype(np.float32)


def recall_at_k(hits, gt_ids: np.ndarray, k: int) -> float:
    got = {h.id for h in hits}
    return len(got & set(int(x) for x in gt_ids)) / k


def latency_percentiles(lat: list[float]) -> dict[str, float]:
    lat_sorted = sorted(lat)
    n = len(lat_sorted)
    p50 = statistics.median(lat)
    p95_i = min(int(0.95 * n), n - 1) if n else 0
    p99_i = min(int(0.99 * n), n - 1) if n else 0
    return {"p50": p50, "p95": lat_sorted[p95_i] if n else 0.0, "p99": lat_sorted[p99_i] if n else 0.0}


def filter_ground_truth(
    queries: np.ndarray,
    vecs: np.ndarray,
    live_arr: np.ndarray,
    vecs_live: np.ndarray,
    qi: int,
    allow=None,
    deny=None,
) -> np.ndarray:
    q = queries[qi]
    if allow is not None:
        allow_idx = np.asarray(allow, dtype=np.uint64)
        local_idx, _ = brute_topk(vecs[allow_idx.astype(int)], q, K)
        return allow_idx[local_idx]
    deny_set = set(int(x) for x in deny) if deny is not None else set()
    if deny_set:
        sub_mask = np.array([int(i) not in deny_set for i in live_arr], dtype=bool)
        sub_ids = live_arr[sub_mask]
        local_idx, _ = brute_topk(vecs[sub_ids.astype(int)], q, K)
        return sub_ids[local_idx]
    local_idx, _ = brute_topk(vecs_live, q, K)
    return live_arr[local_idx]


def bench_filter_cases(
    db: logosdb.DB,
    queries: np.ndarray,
    vecs: np.ndarray,
    live_arr: np.ndarray,
    vecs_live: np.ndarray,
    allow_100: np.ndarray,
    allow_10k: np.ndarray,
    deny_10k: np.ndarray,
    ef: int,
) -> list[dict]:
    def bench_case(label: str, allow=None, deny=None) -> dict:
        lat: list[float] = []
        rec = 0.0
        for qi in range(N_QUERY):
            t0 = time.perf_counter()
            db.search(queries[qi], K, allow=allow, deny=deny)
            lat.append(time.perf_counter() - t0)
            gt_ids = filter_ground_truth(queries, vecs, live_arr, vecs_live, qi, allow=allow, deny=deny)
            hits = db.search(queries[qi], K, allow=allow, deny=deny)
            rec += recall_at_k(hits, gt_ids, K)
        rec /= N_QUERY
        kw = {}
        if allow is not None:
            kw["allow"] = allow
        if deny is not None:
            kw["deny"] = deny
        t_batch = time.perf_counter()
        db.search_batch(queries, k=K, **kw)
        batch_s = time.perf_counter() - t_batch
        t_serial = time.perf_counter()
        for qi in range(N_QUERY):
            db.search(queries[qi], K, **kw)
        serial_s = time.perf_counter() - t_serial
        lp = latency_percentiles(lat)
        return {
            "label": label,
            "ef_search": ef,
            "search_batch_s": batch_s,
            "search_serial_100_s": serial_s,
            "search_latency_s": lp,
            "recall_at_10_mean": rec,
        }

    return [
        bench_case("no_filter"),
        bench_case("allow_100", allow=allow_100),
        bench_case("allow_10000", allow=allow_10k),
        bench_case("deny_10000", deny=deny_10k),
    ]


def run_filter_bitmap_benchmark(ef_values: list[int]) -> None:
    rng = random.Random(SEED)
    np.random.seed(SEED)
    path = ROOT / "benchmarks/core/.tmp_filter_bitmap_db"
    vecs = l2_normalize(np.random.randn(FILTER_N, DIM).astype(np.float32))
    if path.exists():
        import shutil

        shutil.rmtree(path)
    db = logosdb.DB(str(path), dim=DIM, max_elements=FILTER_N, ef_search=64)
    db.put_batch(vecs)
    live = list(range(FILTER_N))
    n_del = int(FILTER_N * FILTER_TOMBSTONE_FRAC)
    for idx in rng.sample(range(FILTER_N), n_del):
        db.delete(idx)
        live.remove(idx)
    del db

    live_arr = np.array(live, dtype=np.uint64)
    vecs_live = vecs[live_arr]
    queries = l2_normalize(np.random.randn(N_QUERY, DIM).astype(np.float32))

    allow_100 = np.array(rng.sample(live, 100), dtype=np.uint64)
    allow_10k = np.array(rng.sample(live, 10_000), dtype=np.uint64)
    deny_10k = np.array(rng.sample(live, 10_000), dtype=np.uint64)

    blocks: list[dict] = []
    for ef in ef_values:
        db = logosdb.DB(str(path), dim=DIM, max_elements=FILTER_N, ef_search=ef)
        cases = bench_filter_cases(
            db, queries, vecs, live_arr, vecs_live, allow_100, allow_10k, deny_10k, ef
        )
        blocks.append({"ef_search": ef, "cases": cases})
        del db
        print(f"filter-bitmap ef={ef} no_filter recall={cases[0]['recall_at_10_mean']:.3f}")

    FILTER_OUT.parent.mkdir(parents=True, exist_ok=True)
    FILTER_OUT.write_text(
        json.dumps(
            {
                "fixture": {
                    "n_vectors": FILTER_N,
                    "dim": DIM,
                    "n_queries": N_QUERY,
                    "seed": SEED,
                    "tombstone_frac": FILTER_TOMBSTONE_FRAC,
                    "k": K,
                },
                "ef_blocks": blocks,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {FILTER_OUT}")


def run_ef_sweep_10k() -> None:
    rng = random.Random(SEED)
    np.random.seed(SEED)
    vecs = l2_normalize(np.random.randn(N, DIM).astype(np.float32))
    path = ROOT / "benchmarks/core/.tmp_ef_sweep_db"
    if path.exists():
        import shutil

        shutil.rmtree(path)
    db = logosdb.DB(str(path), dim=DIM, max_elements=N + 100, ef_search=64)
    for i in range(N):
        db.put(vecs[i])
    live_10pct = int(N * 0.1)
    allow_10pct = np.array(rng.sample(range(N), live_10pct), dtype=np.uint64)
    deny_10pct = np.array(rng.sample(range(N), live_10pct), dtype=np.uint64)
    del db

    queries = l2_normalize(np.random.randn(N_QUERY, DIM).astype(np.float32))
    rows: list[dict] = []
    prev_unfiltered = -1.0
    for ef in EF_SWEEP_EF:
        db = logosdb.DB(str(path), dim=DIM, max_elements=N + 100, ef_search=ef)

        def bench_unfiltered() -> tuple[float, dict]:
            lat: list[float] = []
            rec = 0.0
            for qi in range(N_QUERY):
                t0 = time.perf_counter()
                hits = db.search(queries[qi], K)
                lat.append(time.perf_counter() - t0)
                gt_ids, _ = brute_topk(vecs, queries[qi], K)
                rec += recall_at_k(hits, gt_ids, K)
            return rec / N_QUERY, latency_percentiles(lat)

        def bench_deny() -> tuple[float, dict]:
            lat: list[float] = []
            rec = 0.0
            for qi in range(N_QUERY):
                t0 = time.perf_counter()
                hits = db.search(queries[qi], K, deny=deny_10pct)
                lat.append(time.perf_counter() - t0)
                deny_set = set(int(x) for x in deny_10pct)
                sub_mask = np.array([i not in deny_set for i in range(N)], dtype=bool)
                sub_ids = np.arange(N, dtype=np.uint64)[sub_mask]
                local_idx, _ = brute_topk(vecs[sub_ids.astype(int)], queries[qi], K)
                gt_ids = sub_ids[local_idx]
                rec += recall_at_k(hits, gt_ids, K)
            return rec / N_QUERY, latency_percentiles(lat)

        def bench_allow_exact() -> tuple[float, dict]:
            lat: list[float] = []
            rec = 0.0
            for qi in range(N_QUERY):
                t0 = time.perf_counter()
                hits = db.search(queries[qi], K, allow=allow_10pct)
                lat.append(time.perf_counter() - t0)
                local_idx, _ = brute_topk(vecs[allow_10pct.astype(int)], queries[qi], K)
                gt_ids = allow_10pct[local_idx]
                rec += recall_at_k(hits, gt_ids, K)
            return rec / N_QUERY, latency_percentiles(lat)

        ur, ul = bench_unfiltered()
        dr, dl = bench_deny()
        ar, al = bench_allow_exact()
        if prev_unfiltered >= 0 and ur + 1e-6 < prev_unfiltered:
            print(f"warning: unfiltered recall dropped at ef={ef}")
        prev_unfiltered = ur
        rows.append(
            {
                "ef_search": ef,
                "unfiltered": {"recall_at_10_mean": ur, "latency_s": ul},
                "deny_10pct": {"recall_at_10_mean": dr, "latency_s": dl},
                "allow_10pct_exact_scan": {"recall_at_10_mean": ar, "latency_s": al},
            }
        )
        del db
        print(f"ef-sweep ef={ef} unfiltered recall={ur:.3f}")

    EF_SWEEP_OUT.parent.mkdir(parents=True, exist_ok=True)
    EF_SWEEP_OUT.write_text(
        json.dumps(
            {
                "fixture": {"n_vectors": N, "dim": DIM, "n_queries": N_QUERY, "seed": SEED, "k": K},
                "rows": rows,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {EF_SWEEP_OUT}")


def run_probe_b() -> None:
    np.random.seed(SEED)
    vecs = l2_normalize(np.random.randn(N, DIM).astype(np.float32))
    path = ROOT / "benchmarks/core/.tmp_probe_b_db"
    if path.exists():
        import shutil

        shutil.rmtree(path)
    db = logosdb.DB(
        str(path),
        dim=DIM,
        max_elements=N + 100,
        M=32,
        ef_construction=400,
        ef_search=64,
    )
    for i in range(N):
        db.put(vecs[i])
    queries = l2_normalize(np.random.randn(N_QUERY, DIM).astype(np.float32))
    rec = 0.0
    for qi in range(N_QUERY):
        hits = db.search(queries[qi], K)
        gt_ids, _ = brute_topk(vecs, queries[qi], K)
        rec += recall_at_k(hits, gt_ids, K)
    print(f"Probe B (10k, M=32, efc=400, ef=64): recall@10={rec / N_QUERY:.3f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--filter-bitmap",
        action="store_true",
        help="Run 100k-vector filtered search benchmark to filter_bitmap.json",
    )
    parser.add_argument(
        "--ef",
        type=int,
        action="append",
        dest="ef_list",
        help="ef_search for filter-bitmap (repeatable; default 64 only)",
    )
    parser.add_argument(
        "--ef-sweep",
        action="store_true",
        help="Run 10k ef sweep table to ef_sweep.json",
    )
    parser.add_argument(
        "--probe-b",
        action="store_true",
        help="One-shot probe B (M=32, ef_construction=400, ef=64 on 10k)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=OUT,
        help="Output path for the default run (default: results/search_primitives.json)",
    )
    args = parser.parse_args()
    if args.probe_b:
        run_probe_b()
        return
    if args.ef_sweep:
        run_ef_sweep_10k()
        return
    if args.filter_bitmap:
        ef_values = args.ef_list if args.ef_list else SWEEP_EF_100K
        run_filter_bitmap_benchmark(ef_values)
        return

    rng = random.Random(SEED)
    np.random.seed(SEED)
    vecs = l2_normalize(np.random.randn(N, DIM).astype(np.float32))
    path = ROOT / "benchmarks/core/.tmp_search_primitives_db"
    if path.exists():
        import shutil

        shutil.rmtree(path)
    db = logosdb.DB(str(path), dim=DIM, max_elements=N + 100, ef_search=64)
    for i in range(N):
        db.put(vecs[i])
    queries = l2_normalize(np.random.randn(N_QUERY, DIM).astype(np.float32))

    lat = []
    recall_hits = 0
    for qi in range(N_QUERY):
        t0 = time.perf_counter()
        hits = db.search(queries[qi], K)
        lat.append(time.perf_counter() - t0)
        gt_ids, _ = brute_topk(vecs, queries[qi], K)
        got = {h.id for h in hits}
        recall_hits += len(got & set(int(x) for x in gt_ids)) / K

    allow_10 = np.array(rng.sample(range(N), N // 10), dtype=np.uint64)
    allow_1 = np.array(rng.sample(range(N), N // 100), dtype=np.uint64)

    def bench_allow(allow: np.ndarray) -> dict:
        rec = []
        for qi in range(min(20, N_QUERY)):
            hits = db.search(queries[qi], K, allow=allow)
            local_idx, _ = brute_topk(vecs[allow.astype(int)], queries[qi], min(K, len(allow)))
            gt_ids = allow[local_idx]
            got = {h.id for h in hits}
            rec.append(len(got & set(int(x) for x in gt_ids)) / min(K, len(allow)))
        return {"recall_at_k_mean": float(np.mean(rec)) if rec else 0.0}

    t0 = time.perf_counter()
    ids_b, scores_b = db.search_batch(queries[:100], k=K)
    batch_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    for qi in range(100):
        db.search(queries[qi], K)
    serial_s = time.perf_counter() - t1

    sample_ids = np.arange(100, dtype=np.uint64)
    t2 = time.perf_counter()
    db.get_many(sample_ids)
    gm_s = time.perf_counter() - t2
    t3 = time.perf_counter()
    for i in sample_ids:
        db.get(int(i))
    get_s = time.perf_counter() - t3

    f_min = db.search(queries[0], K, min_score=2.0)

    out_path: Path = args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "fixture": {"n_vectors": N, "dim": DIM, "n_queries": N_QUERY, "seed": SEED},
                "unfiltered_recall_at_10_mean": recall_hits / N_QUERY,
                "search_latency_s": {"p50": statistics.median(lat), "p95": sorted(lat)[int(0.95 * len(lat))]},
                "allow_10pct": bench_allow(allow_10),
                "allow_1pct": bench_allow(allow_1),
                "search_batch_100_s": batch_s,
                "search_serial_100_s": serial_s,
                "get_many_100_s": gm_s,
                "get_serial_100_s": get_s,
                "min_score_above_all_hits_rows": len(f_min),
                "ids_batch_shape": list(ids_b.shape),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {out_path}")
    print(f"Probe A unfiltered recall@10={recall_hits / N_QUERY:.3f}")


if __name__ == "__main__":
    main()