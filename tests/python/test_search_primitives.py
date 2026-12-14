import math

import numpy as np
import pytest

import logosdb


@pytest.fixture()
def db(tmp_path):
    path = tmp_path / "sp"
    d = logosdb.DB(str(path), dim=8, ef_search=32)
    vecs = [np.random.randn(8).astype(np.float32) for _ in range(6)]
    for v in vecs:
        v /= np.linalg.norm(v)
        d.put(v)
    return d, vecs


def test_search_uncapped_without_filters(db):
    d, vecs = db
    hits = d.search(vecs[0], top_k=5000)
    assert len(hits) >= 1


def test_deny_filter(db):
    d, vecs = db
    deny = np.array([0], dtype=np.uint64)
    hits = d.search(vecs[1], top_k=5, deny=deny)
    assert all(h.id != 0 for h in hits)


def test_batch_padding(db):
    d, vecs = db
    q = np.stack(vecs[:2], axis=0)
    ids, scores = d.search_batch(q, k=4, min_score=2.0)
    assert ids.shape == (2, 4)
    assert np.isnan(scores).any()


def test_get_many(db):
    d, vecs = db
    many = d.get_many(np.array([0, 1, 2], dtype=np.uint64))
    assert many.shape == (3, 8)
    one = d.get(1)
    assert np.allclose(many[1], one.embedding, atol=1e-4)


def test_set_ef_search_updates_stats(db):
    d, _ = db
    d.set_ef_search(48)
    assert d.stats()["ef_search"] == 48


def test_per_query_ef_search_without_other_filters(db):
    d, vecs = db
    hits = d.search(vecs[0], top_k=3, ef_search=16)
    assert len(hits) >= 1
    assert d.stats()["ef_search"] == 32


def test_invalid_ef_search_raises(db):
    d, vecs = db
    with pytest.raises(RuntimeError, match="ef_search"):
        d.set_ef_search(0)
    with pytest.raises(RuntimeError, match="ef_search"):
        d.search(vecs[0], top_k=2, ef_search=5000)


def test_search_batch_matches_search_allow_tombstone(tmp_path):
    path = tmp_path / "batch_tomb"
    d = logosdb.DB(str(path), dim=8, ef_search=32)
    vecs = []
    for i in range(8):
        v = np.random.randn(8).astype(np.float32)
        v /= np.linalg.norm(v)
        vecs.append(v)
        d.put(v)
    d.delete(2)
    allow = np.array([0, 1, 2, 3, 4], dtype=np.uint64)
    q = np.stack(vecs[:3], axis=0)
    batch_ids, batch_scores = d.search_batch(q, k=4, allow=allow)
    for qi in range(3):
        hits = d.search(vecs[qi], top_k=4, allow=allow)
        for k in range(4):
            if k < len(hits):
                assert batch_ids[qi, k] == hits[k].id
                assert batch_scores[qi, k] == pytest.approx(hits[k].score)
            else:
                assert batch_ids[qi, k] == np.iinfo(np.uint64).max
                assert math.isnan(batch_scores[qi, k])