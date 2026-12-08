import os
import tempfile
import numpy as np
import logosdb
from logosdb._core import compact


def main() -> None:
    td = tempfile.mkdtemp(prefix="logosdb-guide-")
    dim = 4
    db = logosdb.DB(td, dim=dim, max_elements=4, max_capacity=8)
    rng = np.random.default_rng(0)
    vecs = rng.standard_normal((5, dim)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    ids = db.put_batch(vecs)
    assert db.index_capacity() == 8

    deny = np.array([ids[0]], dtype=np.uint64)
    for hit in db.search(vecs[0], top_k=3, deny=deny):
        assert hit.id != ids[0]

    allow = np.array(ids[:2], dtype=np.uint64)
    allowed = db.search(vecs[0], top_k=2, allow=allow, min_score=0.0)
    assert allowed and all(h.id in set(ids[:2]) for h in allowed)

    q = vecs[:1]
    batch_ids, batch_scores = db.search_batch(q, k=4, min_score=2.0)
    assert batch_ids.shape == (1, 4)
    assert np.any(batch_ids == np.iinfo(np.uint64).max)
    assert np.isnan(batch_scores).any()

    before = db.count()
    db.update(ids[1], vecs[1], text="replaced")
    assert db.count_live() == 5
    assert db.count() == before + 1

    dst = td + "-compact"
    os.mkdir(dst)
    compact(td, dst)
    db2 = logosdb.DB(dst, dim=dim, max_elements=4, max_capacity=8)
    assert db2.count() == db2.count_live() == 5


if __name__ == "__main__":
    main()