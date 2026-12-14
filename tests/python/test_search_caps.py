"""Search input caps (#166)."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

import logosdb


def test_open_ef_search_cap():
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "db"
        with pytest.raises(RuntimeError, match="4096"):
            logosdb.DB(str(path), dim=4, ef_search=4097)
        assert not path.exists()
        db = logosdb.DB(str(path), dim=4, ef_search=4096)
        assert db.stats()["ef_search"] == 4096
        db.close()


def test_search_ts_range_candidate_k_cap():
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "db"
        db = logosdb.DB(str(path), dim=4, ef_search=32)
        v = [1.0, 0.0, 0.0, 0.0]
        db.put(v, "a", "2020-01-01T00:00:00Z")
        with pytest.raises(RuntimeError, match="LOGOSDB_CANDIDATE_K_MAX"):
            db.search_ts_range(v, top_k=3, candidate_k=100001)
        hits = db.search_ts_range(v, top_k=3, candidate_k=100000)
        assert len(hits) >= 1
        db.close()