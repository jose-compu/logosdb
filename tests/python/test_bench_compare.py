"""scripts/bench_compare.py: the weekly benchmark regression gate (#199)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("bench_compare", ROOT / "scripts" / "bench_compare.py")
bench_compare = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(bench_compare)


def _search(recall: float, p50: float, batch: float) -> dict:
    return {
        "unfiltered_recall_at_10_mean": recall,
        "search_latency_s": {"p50": p50, "p95": p50 * 2},
        "search_batch_100_s": batch,
    }


def _capacity(recall: float, wall: float) -> dict:
    return {
        "runs": [
            {"mode": "no_growth", "recall_at_10_after_last_doubling": recall, "insert_wall_s": wall},
            {"mode": "growth", "recall_at_10_after_last_doubling": recall, "insert_wall_s": wall * 1.5},
        ]
    }


def _write_runs(d: Path, search: list, capacity: list) -> None:
    d.mkdir(parents=True, exist_ok=True)
    for i, doc in enumerate(search, 1):
        (d / f"search_primitives.{i}.json").write_text(json.dumps(doc))
    for i, doc in enumerate(capacity, 1):
        (d / f"capacity_growth.{i}.json").write_text(json.dumps(doc))


def _run(tmp_path: Path, search: list, capacity: list) -> int:
    base_dir = tmp_path / "base"
    _write_runs(base_dir, [_search(0.60, 1e-4, 8e-3)], [_capacity(0.99, 0.5)])
    baseline = tmp_path / "baseline.json"
    rc = bench_compare.main(
        ["--current-dir", str(base_dir), "--summary-out", str(baseline), "--baseline", str(tmp_path / "missing.json")]
    )
    assert rc == 1  # no baseline yet: gate fails, summary still written
    assert baseline.is_file()
    cur = tmp_path / "cur"
    _write_runs(cur, search, capacity)
    return bench_compare.main(
        [
            "--thresholds",
            str(ROOT / "benchmarks/core/bench_thresholds.json"),
            "--baseline",
            str(baseline),
            "--current-dir",
            str(cur),
        ]
    )


def test_within_thresholds_passes(tmp_path):
    assert _run(tmp_path, [_search(0.595, 1.2e-4, 9e-3)], [_capacity(0.985, 0.6)]) == 0


def test_deliberate_slowdown_fails(tmp_path):
    # 30% slower p50 on every repeat: past the 25% limit.
    slow = [_search(0.60, 1.3e-4, 8e-3), _search(0.60, 1.31e-4, 8e-3)]
    assert _run(tmp_path, slow, [_capacity(0.99, 0.5)]) == 1


def test_best_of_repeats_absorbs_one_noisy_run(tmp_path):
    noisy = [_search(0.60, 5e-4, 8e-3), _search(0.60, 1.05e-4, 8e-3)]
    assert _run(tmp_path, noisy, [_capacity(0.99, 0.5)]) == 0


def test_recall_drop_fails(tmp_path):
    assert _run(tmp_path, [_search(0.58, 1e-4, 8e-3)], [_capacity(0.99, 0.5)]) == 1
    assert _run(tmp_path / "b", [_search(0.60, 1e-4, 8e-3)], [_capacity(0.97, 0.5)]) == 1


def test_batch_wall_time_slowdown_fails(tmp_path):
    assert _run(tmp_path, [_search(0.60, 1e-4, 8e-3)], [_capacity(0.99, 0.7)]) == 1


def test_lookup_selector_errors():
    doc = _capacity(0.9, 1.0)
    assert bench_compare.lookup(doc, "runs[mode=growth].insert_wall_s") == pytest.approx(1.5)
    with pytest.raises(KeyError):
        bench_compare.lookup(doc, "runs[mode=nope].insert_wall_s")


def test_thresholds_file_matches_issue():
    t = json.loads((ROOT / "benchmarks/core/bench_thresholds.json").read_text())
    assert t["recall_max_drop"] == 0.01
    assert t["time_max_slowdown"] == 0.25
    kinds = {m["kind"] for m in t["metrics"]}
    assert kinds == {"recall", "time"}
