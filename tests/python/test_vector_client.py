"""VectorClient upsert, query, fetch, delete, stats."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pytest

from logosdb import DTYPE_FLOAT32, DB
from logosdb.vector_client import VectorClient


def _unit(dim: int, i: int) -> np.ndarray:
    v = np.zeros(dim, dtype=np.float32)
    v[i % dim] = 1.0
    return v


def test_upsert_query_fetch_delete_stats():
    dim = 8
    with tempfile.TemporaryDirectory() as td:
        client = VectorClient(td, dim)
        ids = ["a", "b"]
        vecs = np.stack([_unit(dim, 0), _unit(dim, 1)], axis=0)
        client.upsert(
            ids,
            vecs,
            texts=["hello", "world"],
            metadatas=[{"source": "docs"}, {"source": "other"}],
        )
        assert client.stats()["count_live"] == 2

        hits = client.query(_unit(dim, 0), top_k=2)
        assert hits[0].id == "a"
        assert hits[0].metadata.get("source") == "docs"
        assert hits[0].text == "hello"

        fetched = client.fetch(["a", "missing"])
        assert "a" in fetched and "missing" not in fetched
        assert fetched["a"].text == "hello"

        n = client.delete(ids=["a"])
        assert n == 1
        assert client.stats()["count_live"] == 1


def test_two_namespaces_isolated():
    dim = 4
    with tempfile.TemporaryDirectory() as td:
        client = VectorClient(td, dim)
        v0 = _unit(dim, 0)
        client.upsert(["x"], v0.reshape(1, -1), namespace="ns1")
        client.upsert(["y"], _unit(dim, 1).reshape(1, -1), namespace="ns2")
        h1 = client.query(v0, top_k=5, namespace="ns1")
        h2 = client.query(v0, top_k=5, namespace="ns2")
        assert len(h1) == 1 and h1[0].id == "x"
        assert len(h2) == 1 and h2[0].id == "y"
        st = client.stats()
        assert set(st["namespaces"]) == {"ns1", "ns2"}


def test_metadata_round_trip_and_timestamp_column():
    dim = 4
    with tempfile.TemporaryDirectory() as td:
        client = VectorClient(td, dim)
        ts = "2025-06-01T00:00:00Z"
        client.upsert(
            ["id1"],
            _unit(dim, 0).reshape(1, -1),
            texts=["plain"],
            metadatas=[{"timestamp": ts, "k": "v"}],
        )
        rec = client.fetch(["id1"])["id1"]
        assert rec.metadata["timestamp"] == ts
        assert rec.metadata["k"] == "v"
        assert "_id" not in rec.metadata


def test_delete_by_filter():
    dim = 4
    with tempfile.TemporaryDirectory() as td:
        client = VectorClient(td, dim)
        vecs = np.stack([_unit(dim, 0), _unit(dim, 1), _unit(dim, 2)], axis=0)
        client.upsert(
            ["1", "2", "3"],
            vecs,
            metadatas=[{"tier": "a"}, {"tier": "b"}, {"tier": "a"}],
        )
        removed = client.delete(filter={"tier": "a"})
        assert removed == 2
        assert client.stats()["count_live"] == 1


def test_delete_requires_ids_or_filter():
    with tempfile.TemporaryDirectory() as td:
        client = VectorClient(td, 4)
        with pytest.raises(ValueError, match="requires"):
            client.delete()


def test_upsert_update_same_id():
    dim = 4
    with tempfile.TemporaryDirectory() as td:
        client = VectorClient(td, dim)
        client.upsert(["same"], _unit(dim, 0).reshape(1, -1), texts=["v1"])
        client.upsert(["same"], _unit(dim, 1).reshape(1, -1), texts=["v2"])
        assert client.stats()["count_live"] == 1
        rec = client.fetch(["same"])["same"]
        assert rec.text == "v2"


def test_legacy_vectors_no_producer_sidecar():
    dim = 16
    with tempfile.TemporaryDirectory() as td:
        legacy = Path(td) / "default"
        legacy.mkdir()
        db = DB(str(legacy), dim=dim)
        db.put(_unit(dim, 0), text="legacy")
        producer = {
            "model_id": "m",
            "point": "embedding",
            "dim": dim,
            "dtype": DTYPE_FLOAT32,
        }
        client = VectorClient(td, dim, producer=producer)
        assert client.stats()["count_live"] == 1
        assert not (legacy / "producer.json").exists()


def test_fresh_directory_writes_producer():
    dim = 16
    producer = {
        "model_id": "sentence-transformers/all-MiniLM-L6-v2",
        "point": "embedding",
        "dim": dim,
        "dtype": DTYPE_FLOAT32,
    }
    with tempfile.TemporaryDirectory() as td:
        client = VectorClient(td, dim, producer=producer)
        client.upsert(["n"], _unit(dim, 0).reshape(1, -1))
        sidecar = Path(td) / "default" / "producer.json"
        assert sidecar.is_file()
        data = json.loads(sidecar.read_text(encoding="utf-8"))
        assert data["model_id"] == producer["model_id"]