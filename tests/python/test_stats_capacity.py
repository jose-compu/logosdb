"""stats() capacity and tombstone fields (#198)."""

from __future__ import annotations

import numpy as np
import pytest

import logosdb


def _unit(dim: int, seed: int) -> np.ndarray:
    v = np.random.RandomState(seed).randn(dim).astype(np.float32)
    v /= np.linalg.norm(v) + 1e-12
    return v


def test_grow_events_in_stats(tmp_path):
    path = tmp_path / "grow"
    db = logosdb.DB(str(path), dim=4, max_elements=16)
    for i in range(65):
        db.put(_unit(4, 100 + i))
    s = db.stats()
    assert s["grow_events"] == 3
    assert s["index_capacity"] == db.index_capacity() == 128


def test_tombstone_ratio_and_compact_hint(tmp_path):
    path = tmp_path / "tomb"
    db = logosdb.DB(str(path), dim=4, max_elements=256)
    for i in range(100):
        db.put(_unit(4, 200 + i))
    for i in range(40):
        db.delete(i)
    s = db.stats()
    assert s["tombstones"] == 40
    assert s["rows_total"] == 100
    assert abs(s["tombstone_ratio"] - 0.4) < 0.01
    assert s["compact_hint"] is True


def test_max_capacity_reported(tmp_path):
    path = tmp_path / "cap"
    db = logosdb.DB(str(path), dim=4, max_elements=16, max_capacity=64)
    s = db.stats()
    assert s["max_capacity"] == 64