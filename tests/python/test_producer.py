"""Producer tag contract via Python DB."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pytest

import logosdb
from logosdb import DTYPE_FLOAT16, DTYPE_FLOAT32


def _unit(dim: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(dim, dtype=np.float32)
    v /= np.linalg.norm(v) + 1e-9
    return v


def test_producer_round_trip_and_put_search_keyword():
    dim = 64
    producer = {
        "model_id": "org/model",
        "point": "layer.1",
        "dim": dim,
        "dtype": DTYPE_FLOAT32,
    }
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "db"
        db = logosdb.DB(str(path), dim=dim, max_elements=16, producer=producer)
        v = _unit(dim, 1)
        db.put(v, text="", producer=producer)
        hits = db.search(v, top_k=1, producer=producer)
        assert hits[0].id == 0
        assert hits[0].text == ""
        got = db.producer()
        assert got == producer
        db2 = logosdb.DB(str(path), dim=dim, producer=producer)
        assert db2.producer() == producer


def test_existing_vectors_reject_new_producer():
    dim = 16
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "db"
        logosdb.DB(str(path), dim=dim).put(_unit(dim, 2), text="x")
        producer = {"model_id": "m", "point": "p", "dim": dim, "dtype": DTYPE_FLOAT32}
        with pytest.raises(RuntimeError, match="database has no producer tag"):
            logosdb.DB(str(path), dim=dim, producer=producer)
        assert not (path / "producer.json").exists()


def test_producer_mismatch_on_reopen():
    dim = 16
    producer = {"model_id": "a", "point": "b", "dim": dim, "dtype": DTYPE_FLOAT32}
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "db"
        logosdb.DB(str(path), dim=dim, producer=producer).put(_unit(dim, 3))
        bad = {**producer, "model_id": "other"}
        with pytest.raises(RuntimeError, match="producer mismatch:"):
            logosdb.DB(str(path), dim=dim, producer=bad)


def test_fp16_producer_dim_4096():
    dim = 4096
    producer = {
        "model_id": "org/model",
        "point": "layer.24",
        "dim": dim,
        "dtype": DTYPE_FLOAT16,
    }
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "db"
        db = logosdb.DB(
            str(path),
            dim=dim,
            max_elements=16,
            dtype=DTYPE_FLOAT16,
            producer=producer,
        )
        v = _unit(dim, 99)
        db.put(v)
        row = db.get(0)
        rel = float(np.mean(np.abs(row.embedding - v) / (np.abs(v) + 1e-6)))
        assert rel < 1e-3
        assert db.search(v, top_k=1)[0].id == 0
        sidecar = json.loads((path / "producer.json").read_text(encoding="utf-8"))
        assert sidecar["dtype"] == "float16"
        assert sidecar["dim"] == dim