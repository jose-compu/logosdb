"""Framework-neutral vector upsert, query, fetch, and delete over LogosDB namespaces."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
from numpy.typing import NDArray

from ._core import DB, DIST_COSINE, DTYPE_FLOAT32
from ._safety import join_under_root, validate_metadata, validate_namespace, validate_user_text
from .tags import matches_filter, parse_tags, serialize_tags, strip_tags, validate_tags


def _vectors_bin_path(ns_path: str) -> str:
    return os.path.join(ns_path, "vectors.bin")


def _has_vectors(ns_path: str) -> bool:
    p = _vectors_bin_path(ns_path)
    try:
        return os.path.getsize(p) > 0
    except OSError:
        return False


def _producer_dict(
    model_id: str, dim: int, dtype: int = DTYPE_FLOAT32
) -> dict[str, Any]:
    return {
        "model_id": model_id,
        "point": "embedding",
        "dim": dim,
        "dtype": dtype,
    }


def _open_db_producer(
    path: str,
    dim: int,
    producer_kw: dict | None,
    **db_kwargs: Any,
) -> DB:
    """Open DB, applying producer only for fresh dirs or matching sidecars."""
    if producer_kw is None:
        return DB(path=path, dim=dim, **db_kwargs)
    if not _has_vectors(path):
        return DB(path=path, dim=dim, producer=producer_kw, **db_kwargs)
    sidecar = os.path.join(path, "producer.json")
    if os.path.isfile(sidecar):
        return DB(path=path, dim=dim, producer=producer_kw, **db_kwargs)
    return DB(path=path, dim=dim, **db_kwargs)


@dataclass
class VectorRecord:
    id: str
    score: Optional[float]
    metadata: dict
    text: str
    vector: Optional[NDArray[np.float32]]
    namespace: str


class _NamespaceState:
    def __init__(self, db: DB) -> None:
        self.db = db
        self.ext_to_row: dict[str, int] = {}
        self.row_to_ext: dict[int, str] = {}
        self._map_built = False

    def ensure_id_map(self) -> None:
        if self._map_built:
            return
        for row_id in self.db.live_ids():
            row = self.db.get(row_id)
            tags = parse_tags(row.text or "")
            if tags and "_id" in tags:
                ext = str(tags["_id"])
                self.ext_to_row[ext] = row_id
                self.row_to_ext[row_id] = ext
        self._map_built = True


class VectorClient:
    def __init__(
        self,
        root: str,
        dim: int,
        *,
        namespace: str = "default",
        producer: dict | None = None,
        distance: int = DIST_COSINE,
        max_elements: int = 1_000_000,
        ef_construction: int = 200,
        M: int = 16,
        ef_search: int = 1600,
        dtype: int = 0,
    ) -> None:
        self._root = root
        self._dim = dim
        self._default_ns = validate_namespace(namespace)
        self._producer_template = producer
        self._db_kwargs = {
            "max_elements": max_elements,
            "ef_construction": ef_construction,
            "M": M,
            "ef_search": ef_search,
            "distance": distance,
            "dtype": dtype,
        }
        self._states: dict[str, _NamespaceState] = {}

    def _ns_path(self, namespace: str) -> str:
        name = validate_namespace(namespace)
        return join_under_root(self._root, name)

    def _open(self, namespace: str | None) -> tuple[str, _NamespaceState]:
        name = validate_namespace(namespace or self._default_ns)
        if name not in self._states:
            path = self._ns_path(name)
            os.makedirs(path, exist_ok=True)
            prod = self._producer_template
            db = _open_db_producer(path, self._dim, prod, **self._db_kwargs)
            self._states[name] = _NamespaceState(db)
        return name, self._states[name]

    def _metadata_from_row(self, row_text: str, timestamp: str) -> dict:
        tags = parse_tags(row_text) or {}
        meta: dict[str, Any] = {}
        for k, v in tags.items():
            if k in ("_id", "_ref"):
                continue
            meta[k] = v
        if timestamp:
            meta["timestamp"] = timestamp
        return meta

    def _prepare_stored(
        self,
        ext_id: str,
        text: str,
        metadata: dict | None,
        ref: str | None = None,
    ) -> tuple[str, str]:
        meta = validate_tags(dict(metadata or {}))
        ts_raw = meta.pop("timestamp", "")
        timestamp = validate_metadata(str(ts_raw) if ts_raw else "") or ""
        tags: dict[str, Any] = dict(meta)
        tags["_id"] = ext_id
        if ref is not None and ref != ext_id:
            tags["_ref"] = ref
        body = validate_user_text(text) if text else ""
        stored = serialize_tags(body, tags)
        return stored, timestamp

    def upsert(
        self,
        ids: list[str],
        vectors: NDArray[np.float32],
        metadatas: list[dict] | None = None,
        texts: list[str] | None = None,
        refs: list[str | None] | None = None,
        namespace: str | None = None,
    ) -> list[str]:
        if len(ids) == 0:
            return []
        vec = np.asarray(vectors, dtype=np.float32)
        if vec.ndim != 2 or vec.shape[1] != self._dim:
            raise ValueError(f"vectors must have shape (n, {self._dim})")
        if vec.shape[0] != len(ids):
            raise ValueError("ids length must match vectors row count")

        _, state = self._open(namespace)
        state.ensure_id_map()
        db = state.db

        if metadatas is None:
            metadatas = [{} for _ in ids]
        if texts is None:
            texts = ["" for _ in ids]
        if refs is None:
            refs = [None for _ in ids]

        out_ids: list[str] = []
        new_vecs: list[NDArray[np.float32]] = []
        new_texts: list[str] = []
        new_ts: list[str] = []
        new_ext: list[str] = []

        for ext_id, row_vec, meta, text, ref in zip(ids, vec, metadatas, texts, refs):
            stored, timestamp = self._prepare_stored(ext_id, text, meta, ref=ref)
            if ext_id in state.ext_to_row:
                row_id = state.ext_to_row[ext_id]
                new_row = int(
                    db.update(row_id, row_vec, text=stored, timestamp=timestamp)
                )
                if new_row != row_id:
                    del state.row_to_ext[row_id]
                    state.ext_to_row[ext_id] = new_row
                    state.row_to_ext[new_row] = ext_id
            else:
                new_vecs.append(row_vec)
                new_texts.append(stored)
                new_ts.append(timestamp)
                new_ext.append(ext_id)
            out_ids.append(ext_id)

        if new_vecs:
            batch = np.stack(new_vecs, axis=0)
            row_ids = db.put_batch(batch, texts=new_texts, timestamps=new_ts)
            for ext_id, row_id in zip(new_ext, row_ids):
                state.ext_to_row[ext_id] = int(row_id)
                state.row_to_ext[int(row_id)] = ext_id

        return out_ids

    def query(
        self,
        vector: NDArray[np.float32],
        top_k: int = 5,
        filter: dict | None = None,
        include_vectors: bool = False,
        include_metadata: bool = True,
        namespace: str | None = None,
    ) -> list[VectorRecord]:
        q = np.asarray(vector, dtype=np.float32).reshape(-1)
        if q.shape[0] != self._dim:
            raise ValueError(f"query vector must have length {self._dim}")

        ns_name, state = self._open(namespace)
        state.ensure_id_map()
        db = state.db

        allow_arr: NDArray[np.uint64] | None = None
        if filter:
            allow: list[int] = []
            for row_id in db.live_ids():
                row = db.get(row_id)
                tags = parse_tags(row.text or "")
                if matches_filter(tags, filter):
                    allow.append(row_id)
            if not allow:
                return []
            allow_arr = np.asarray(allow, dtype=np.uint64)

        hits = db.search(q, top_k=top_k, allow=allow_arr)
        records: list[VectorRecord] = []
        for h in hits:
            ext_id = state.row_to_ext.get(h.id, str(h.id))
            plain = strip_tags(h.text or "")
            meta = self._metadata_from_row(h.text or "", h.timestamp or "") if include_metadata else {}
            emb: NDArray[np.float32] | None = None
            if include_vectors:
                emb = db.get(h.id).embedding
            records.append(
                VectorRecord(
                    id=ext_id,
                    score=float(h.score),
                    metadata=meta,
                    text=plain,
                    vector=emb,
                    namespace=ns_name,
                )
            )
        return records

    def fetch(
        self, ids: list[str], namespace: str | None = None
    ) -> dict[str, VectorRecord]:
        ns_name, state = self._open(namespace)
        state.ensure_id_map()
        db = state.db
        out: dict[str, VectorRecord] = {}
        for ext_id in ids:
            row_id = state.ext_to_row.get(ext_id)
            if row_id is None:
                continue
            try:
                row = db.get(row_id)
            except RuntimeError:
                continue
            plain = strip_tags(row.text or "")
            meta = self._metadata_from_row(row.text or "", row.timestamp or "")
            out[ext_id] = VectorRecord(
                id=ext_id,
                score=None,
                metadata=meta,
                text=plain,
                vector=row.embedding,
                namespace=ns_name,
            )
        return out

    def delete(
        self,
        ids: list[str] | None = None,
        filter: dict | None = None,
        namespace: str | None = None,
    ) -> int:
        if ids is None and filter is None:
            raise ValueError("delete requires ids and/or filter")
        if ids is not None and len(ids) == 0 and filter is None:
            return 0

        _, state = self._open(namespace)
        state.ensure_id_map()
        db = state.db
        to_delete: set[int] = set()

        if ids:
            for ext_id in ids:
                row_id = state.ext_to_row.get(ext_id)
                if row_id is not None:
                    to_delete.add(row_id)

        if filter:
            for row_id in db.live_ids():
                row = db.get(row_id)
                tags = parse_tags(row.text or "")
                if matches_filter(tags, filter):
                    to_delete.add(row_id)

        for row_id in to_delete:
            db.delete(row_id)
            ext = state.row_to_ext.pop(row_id, None)
            if ext is not None:
                state.ext_to_row.pop(ext, None)

        return len(to_delete)

    def stats(self) -> dict:
        namespaces: dict[str, dict] = {}

        try:
            entries = os.listdir(self._root)
        except FileNotFoundError:
            entries = []

        for entry in entries:
            try:
                validate_namespace(entry)
            except ValueError:
                continue
            ns_path = os.path.join(self._root, entry)
            if not os.path.isdir(ns_path):
                continue
            if not _has_vectors(ns_path):
                continue

            if entry in self._states:
                db = self._states[entry].db
            else:
                db = _open_db_producer(
                    ns_path, self._dim, self._producer_template, **self._db_kwargs
                )
            namespaces[entry] = {
                "count_live": int(db.count_live()),
                "dim": int(db.dim),
                "producer": db.producer(),
            }

        count_live = sum(info["count_live"] for info in namespaces.values())
        return {
            "dim": self._dim,
            "count_live": count_live,
            "namespaces": namespaces,
        }


def resolve_producer_from_model_id(model_id: str, dim: int, dtype: int = DTYPE_FLOAT32) -> dict:
    return _producer_dict(model_id, dim, dtype)