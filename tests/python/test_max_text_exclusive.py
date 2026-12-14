"""max_text and exclusive open (#168)."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

import logosdb


def test_max_text_enforced():
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "db"
        db = logosdb.DB(str(path), dim=4, max_text=4)
        v = [1.0, 0.0, 0.0, 0.0]
        assert db.put(v, "1234") != 2**64 - 1
        with pytest.raises(RuntimeError, match="max_text"):
            db.put(v, "12345")
        assert db.count() == 1
        assert db.put(v, "") != 2**64 - 1
        db2 = logosdb.DB(str(path), dim=4, max_text=0)
        big = "x" * 10000
        assert db2.put(v, big) != 2**64 - 1