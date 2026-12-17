"""LangChain VectorStore adapter for LogosDB."""

from __future__ import annotations

import uuid
from typing import Any, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from numpy.typing import NDArray

try:
    from langchain_core.documents import Document
    from langchain_core.embeddings import Embeddings
    from langchain_core.vectorstores import VectorStore
    LANGCHAIN_AVAILABLE = True
except ImportError:
    LANGCHAIN_AVAILABLE = False

    class VectorStore:  # type: ignore
        pass

    class Document:  # type: ignore
        pass

    class Embeddings:  # type: ignore
        pass

from ._core import DIST_COSINE, DTYPE_FLOAT32
from .vector_client import VectorClient, VectorRecord


def _resolve_model_id(
    model_id: str | None,
    embedding: Embeddings | None,
) -> str | None:
    if model_id:
        return model_id
    if embedding is None:
        return None
    for attr in ("model_name", "model", "model_id"):
        val = getattr(embedding, attr, None)
        if isinstance(val, str) and val:
            return val
    return embedding.__class__.__name__


def _producer_for_model(model_id: str, dim: int) -> dict:
    return {
        "model_id": model_id,
        "point": "embedding",
        "dim": dim,
        "dtype": DTYPE_FLOAT32,
    }


def _cosine_sim(a: NDArray[np.float32], b: NDArray[np.float32]) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def _max_marginal_relevance(
    query: NDArray[np.float32],
    candidate_embs: Sequence[NDArray[np.float32]],
    k: int,
    lambda_mult: float,
) -> List[int]:
    if k <= 0 or not candidate_embs:
        return []
    q = query.astype(np.float32, copy=False)
    sim_to_query = np.array([_cosine_sim(q, e) for e in candidate_embs], dtype=np.float32)
    selected: List[int] = []
    remaining = set(range(len(candidate_embs)))

    first = int(np.argmax(sim_to_query))
    selected.append(first)
    remaining.discard(first)

    while len(selected) < min(k, len(candidate_embs)) and remaining:
        best_idx = -1
        best_score = -np.inf
        for idx in remaining:
            max_sim_selected = max(
                _cosine_sim(candidate_embs[idx], candidate_embs[s]) for s in selected
            )
            score = lambda_mult * sim_to_query[idx] - (1.0 - lambda_mult) * max_sim_selected
            if score > best_score:
                best_score = score
                best_idx = idx
        selected.append(best_idx)
        remaining.discard(best_idx)

    return selected


class LogosDBVectorStore(VectorStore):
    """LangChain VectorStore backed by :class:`VectorClient`."""

    def __init__(
        self,
        path: str,
        dim: int,
        max_elements: int = 1_000_000,
        ef_construction: int = 200,
        M: int = 16,
        ef_search: int = 1600,
        use_cosine: bool = True,
        *,
        embedding: Embeddings | None = None,
        model_id: str | None = None,
    ) -> None:
        if not LANGCHAIN_AVAILABLE:
            raise ImportError(
                "langchain-core is required to use LogosDBVectorStore. "
                "Install with: pip install 'logosdb[langchain]'"
            )

        self._path = path
        self._dim = dim
        self._embedding = embedding
        distance = DIST_COSINE if use_cosine else 0
        resolved = _resolve_model_id(model_id, embedding)
        producer = _producer_for_model(resolved, dim) if resolved else None
        self._client = VectorClient(
            path,
            dim,
            producer=producer,
            distance=distance,
            max_elements=max_elements,
            ef_construction=ef_construction,
            M=M,
            ef_search=ef_search,
        )

    @property
    def client(self) -> VectorClient:
        return self._client

    @property
    def embeddings(self) -> Optional[Embeddings]:
        return self._embedding

    def _row_id_for_ext(self, ext_id: str) -> int | None:
        _, state = self._client._open(None)
        state.ensure_id_map()
        return state.ext_to_row.get(ext_id)

    def _records_to_documents(self, records: List[VectorRecord]) -> List[Document]:
        docs: List[Document] = []
        for rec in records:
            metadata = dict(rec.metadata)
            if rec.score is not None:
                metadata["score"] = rec.score
            row_id = self._row_id_for_ext(rec.id)
            if row_id is not None:
                metadata["row_id"] = row_id
            docs.append(Document(page_content=rec.text, metadata=metadata))
        return docs

    def add_texts(
        self,
        texts: Iterable[str],
        metadatas: Optional[List[dict]] = None,
        embeddings: Optional[List[NDArray[np.float32]]] = None,
        **kwargs: Any,
    ) -> List[str]:
        if embeddings is None:
            raise ValueError(
                "LogosDBVectorStore requires pre-computed embeddings. "
                "Use an Embeddings model to generate them, or use "
                "LogosDBVectorStore.from_documents() with an embedding model."
            )

        texts_list = list(texts)
        if metadatas is None:
            metadatas = [{} for _ in texts_list]

        if len(texts_list) != len(embeddings):
            raise ValueError(
                f"Number of texts ({len(texts_list)}) must match "
                f"number of embeddings ({len(embeddings)})"
            )

        ids_kw = kwargs.get("ids")
        if ids_kw is not None:
            if len(ids_kw) != len(texts_list):
                raise ValueError("ids length must match texts length")
            ids = [str(i) for i in ids_kw]
        else:
            ids = [str(uuid.uuid4()) for _ in texts_list]

        vecs = np.stack([np.asarray(e, dtype=np.float32) for e in embeddings], axis=0)
        return self._client.upsert(ids, vecs, metadatas=metadatas, texts=texts_list)

    def add_documents(
        self,
        documents: List[Document],
        embeddings: Optional[List[NDArray[np.float32]]] = None,
        **kwargs: Any,
    ) -> List[str]:
        texts = [doc.page_content for doc in documents]
        metadatas = [doc.metadata for doc in documents]
        return self.add_texts(texts, metadatas, embeddings, **kwargs)

    def similarity_search_by_vector(
        self,
        embedding: NDArray[np.float32],
        k: int = 4,
        **kwargs: Any,
    ) -> List[Document]:
        filt = kwargs.get("filter")
        ts_from = kwargs.get("ts_from", "")
        ts_to = kwargs.get("ts_to", "")

        if ts_from or ts_to:
            return self._search_ts_range(embedding, k, ts_from=ts_from, ts_to=ts_to)

        records = self._client.query(
            embedding,
            top_k=k,
            filter=filt,
            include_metadata=True,
        )
        return self._records_to_documents(records)

    def _search_ts_range(
        self,
        embedding: NDArray[np.float32],
        k: int,
        *,
        ts_from: str,
        ts_to: str,
    ) -> List[Document]:
        _, state = self._client._open(None)
        db = state.db
        hits = db.search_ts_range(
            np.asarray(embedding, dtype=np.float32),
            top_k=k,
            ts_from=ts_from,
            ts_to=ts_to,
        )
        state.ensure_id_map()
        docs: List[Document] = []
        for h in hits:
            ext = state.row_to_ext.get(h.id, str(h.id))
            from .tags import strip_tags

            plain = strip_tags(h.text or "")
            meta: dict = {"score": h.score, "row_id": h.id}
            if h.timestamp:
                meta["timestamp"] = h.timestamp
            tags_meta = self._client._metadata_from_row(h.text or "", h.timestamp or "")
            for key, val in tags_meta.items():
                if key != "timestamp":
                    meta[key] = val
            docs.append(Document(page_content=plain, metadata=meta))
        return docs

    def similarity_search(
        self,
        query: str,
        k: int = 4,
        embeddings: Optional[Embeddings] = None,
        **kwargs: Any,
    ) -> List[Document]:
        model = embeddings if embeddings is not None else self._embedding
        if model is None:
            raise ValueError(
                "LogosDBVectorStore.similarity_search() requires an embeddings model. "
                "Pass embedding= to the constructor, pass embeddings=, or use "
                "similarity_search_by_vector()."
            )
        query_embedding = np.asarray(model.embed_query(query), dtype=np.float32)
        return self.similarity_search_by_vector(query_embedding, k, **kwargs)

    def similarity_search_with_score(
        self,
        query: str,
        k: int = 4,
        embeddings: Optional[Embeddings] = None,
        **kwargs: Any,
    ) -> List[Tuple[Document, float]]:
        docs = self.similarity_search(query, k, embeddings, **kwargs)
        return [(doc, float(doc.metadata.get("score", 0.0))) for doc in docs]

    def max_marginal_relevance_search_by_vector(
        self,
        embedding: NDArray[np.float32],
        k: int = 4,
        fetch_k: int = 20,
        lambda_mult: float = 0.5,
        **kwargs: Any,
    ) -> List[Document]:
        filt = kwargs.get("filter")
        candidates = self._client.query(
            embedding,
            top_k=fetch_k,
            filter=filt,
            include_vectors=True,
        )
        if not candidates:
            return []
        embs = [c.vector for c in candidates if c.vector is not None]
        if len(embs) != len(candidates):
            fetched = self._client.fetch([c.id for c in candidates])
            embs = [fetched[c.id].vector for c in candidates if c.id in fetched]

        pick_idx = _max_marginal_relevance(
            np.asarray(embedding, dtype=np.float32),
            embs,
            k=k,
            lambda_mult=lambda_mult,
        )
        picked = [candidates[i] for i in pick_idx]
        return self._records_to_documents(picked)

    def max_marginal_relevance_search(
        self,
        query: str,
        k: int = 4,
        fetch_k: int = 20,
        lambda_mult: float = 0.5,
        embeddings: Optional[Embeddings] = None,
        **kwargs: Any,
    ) -> List[Document]:
        model = embeddings if embeddings is not None else self._embedding
        if model is None:
            raise ValueError("An embeddings model is required for MMR search.")
        qvec = np.asarray(model.embed_query(query), dtype=np.float32)
        return self.max_marginal_relevance_search_by_vector(
            qvec, k=k, fetch_k=fetch_k, lambda_mult=lambda_mult, **kwargs
        )

    def delete(self, ids: Optional[List[str]] = None, **kwargs: Any) -> None:
        row_ids = kwargs.get("row_ids")
        if ids is not None:
            self._client.delete(ids=ids)
            return
        if row_ids is not None:
            _, state = self._client._open(None)
            state.ensure_id_map()
            ext_ids = [
                state.row_to_ext[int(rid)]
                for rid in row_ids
                if int(rid) in state.row_to_ext
            ]
            if ext_ids:
                self._client.delete(ids=ext_ids)
            return
        raise ValueError(
            "LogosDBVectorStore.delete() requires ids or row_ids."
        )

    @classmethod
    def from_documents(
        cls,
        documents: List[Document],
        embedding: Embeddings,
        path: str,
        dim: int,
        **kwargs: Any,
    ) -> LogosDBVectorStore:
        store = cls(path=path, dim=dim, embedding=embedding, **kwargs)
        texts = [doc.page_content for doc in documents]
        embeddings_list = embedding.embed_documents(texts)
        np_embeddings = [np.array(e, dtype=np.float32) for e in embeddings_list]
        store.add_documents(documents, embeddings=np_embeddings)
        return store

    @classmethod
    def from_texts(
        cls,
        texts: List[str],
        embedding: Embeddings,
        path: str,
        dim: int,
        metadatas: Optional[List[dict]] = None,
        **kwargs: Any,
    ) -> LogosDBVectorStore:
        if metadatas is None:
            metadatas = [{} for _ in texts]
        documents = [
            Document(page_content=text, metadata=meta)
            for text, meta in zip(texts, metadatas)
        ]
        return cls.from_documents(documents, embedding, path, dim, **kwargs)

    def __len__(self) -> int:
        return self._client.stats()["count_live"]

    def __repr__(self) -> str:
        return (
            f"LogosDBVectorStore(path={self._path!r}, "
            f"dim={self._dim}, "
            f"count={len(self)})"
        )