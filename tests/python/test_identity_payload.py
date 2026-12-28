from __future__ import annotations

import os
import numpy as np
import pytest
import logosdb


def _norm(v):
    arr = np.asarray(v, dtype=np.float32)
    n = np.linalg.norm(arr)
    return arr / n if n > 0 else arr


def test_replace_in_place_and_reopen(tmp_path):
    db_dir = str(tmp_path / "replace_db")
    db = logosdb.DB(db_dir, dim=4, max_elements=4, max_capacity=4, distance=logosdb.DIST_COSINE)
    ids = [
        db.put(_norm([1, 0, 0, 0]), "r0", "2026-01-01T00:00:00Z"),
        db.put(_norm([0, 1, 0, 0]), "r1", "2026-01-01T00:00:01Z"),
        db.put(_norm([0, 0, 1, 0]), "r2", "2026-01-01T00:00:02Z"),
        db.put(_norm([0, 0, 0, 1]), "r3", "2026-01-01T00:00:03Z"),
    ]
    assert ids == [0, 1, 2, 3]
    assert db.count() == 4
    assert db.index_capacity() == 4

    v_new = _norm([0.6, 0.8, 0.0, 0.0])
    db.replace(1, v_new, "r1-new", "2026-01-02T00:00:00Z")
    assert db.count() == 4
    assert db.count_live() == 4
    assert db.index_capacity() == 4

    row = db.get(1)
    assert row.text == "r1-new"
    assert row.timestamp == "2026-01-02T00:00:00Z"
    assert np.allclose(row.embedding, v_new, atol=1e-5)

    # None preserves text/timestamp.
    v_new2 = _norm([0.0, 0.6, 0.8, 0.0])
    db.replace(1, v_new2)
    row = db.get(1)
    assert row.text == "r1-new"
    assert row.timestamp == "2026-01-02T00:00:00Z"
    assert np.allclose(row.embedding, v_new2, atol=1e-5)

    # Reject out-of-range and deleted ids.
    with pytest.raises(RuntimeError):
        db.replace(99, v_new)
    db.delete(2)
    with pytest.raises(RuntimeError):
        db.replace(2, v_new)

    del db
    db2 = logosdb.DB(db_dir, dim=4, max_elements=4, max_capacity=4, distance=logosdb.DIST_COSINE)
    row2 = db2.get(1)
    assert row2.text == "r1-new"
    assert np.allclose(row2.embedding, v_new2, atol=1e-5)
    hits = db2.search(v_new2, top_k=1)
    assert hits[0].id == 1


def test_update_semantics_unchanged(tmp_path):
    db = logosdb.DB(str(tmp_path / "upd_db"), dim=4, distance=logosdb.DIST_COSINE)
    id0 = db.put(_norm([1, 0, 0, 0]), "orig")
    id1 = db.update(id0, _norm([0, 1, 0, 0]), "updated")
    assert id1 != id0
    assert db.count() == 2
    assert db.count_live() == 1


def test_experimental_external_keys(tmp_path):
    db_dir = str(tmp_path / "keys_db")
    db = logosdb.DB(db_dir, dim=4, distance=logosdb.DIST_COSINE)
    assert not os.path.exists(os.path.join(db_dir, "keys.jsonl"))

    id0 = db.upsert_by_key("item:1", _norm([1, 0, 0, 0]), "first", "2026-01-01T00:00:00Z")
    assert id0 == 0
    assert os.path.exists(os.path.join(db_dir, "keys.jsonl"))

    # Upsert same key reuses slot.
    id0_again = db.upsert_by_key("item:1", _norm([0, 1, 0, 0]), "second", "2026-01-02T00:00:00Z")
    assert id0_again == id0
    assert db.count() == 1
    assert db.count_live() == 1
    assert db.get_id_by_key("item:1") == id0
    assert db.get_id_by_key("item:missing") is None
    assert db.get_by_key("item:1").text == "second"

    del db
    db2 = logosdb.DB(db_dir, dim=4, distance=logosdb.DIST_COSINE)
    assert db2.get_id_by_key("item:1") == id0
    assert db2.get_by_key("item:1").text == "second"

    db2.delete_by_key("item:1")
    assert db2.get_id_by_key("item:1") is None
    with pytest.raises(RuntimeError):
        db2.get_by_key("item:1")


def test_experimental_payload_bin(tmp_path):
    db_dir = str(tmp_path / "payload_db")
    db = logosdb.DB(db_dir, dim=4, distance=logosdb.DIST_COSINE)
    q = _norm([1, 0, 0, 0])
    db.put(_norm([1.0, 0.0, 0.0, 0.0]), "a")
    db.put(_norm([0.99, 0.1, 0.0, 0.0]), "b")
    db.put(_norm([0.98, 0.0, 0.2, 0.0]), "c")

    # Absent payload.bin: normal search works, payload search with predicate returns empty.
    assert not os.path.exists(os.path.join(db_dir, "payload.bin"))
    assert db.get_payload(0) is None
    assert db.search_payload(q, top_k=3, label=1) == []

    db.set_payload(0, label=10, y=1.25, tag_bits=0b011)
    db.set_payload(1, label=20, y=2.5, tag_bits=0b101)
    db.set_payload(2, label=10, y=3.75, tag_bits=0b110)
    assert os.path.exists(os.path.join(db_dir, "payload.bin"))

    p = db.get_payload(0)
    assert p is not None
    assert p["label"] == 10
    assert abs(p["y"] - 1.25) < 1e-6
    assert p["tag_bits"] == 0b011

    hits_label = db.search_payload(q, top_k=3, label=10)
    assert {h.id for h in hits_label} == {0, 2}

    hits_bits = db.search_payload(q, top_k=3, tag_bits_all=0b100, tag_bits_none=0b010)
    assert [h.id for h in hits_bits] == [1]

    with pytest.raises(RuntimeError):
        db.set_payload(99, label=1)

    del db
    db2 = logosdb.DB(db_dir, dim=4, distance=logosdb.DIST_COSINE)
    assert db2.get_payload(2)["label"] == 10
    hits_reopen = db2.search_payload(q, top_k=3, label=20)
    assert [h.id for h in hits_reopen] == [1]
