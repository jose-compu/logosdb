"""LlamaIndex vector store backend for LogosDB."""

from __future__ import annotations

from typing import Any, List, Optional, Sequence

import numpy as np
from pydantic import PrivateAttr

from ._core import DB, DIST_COSINE
from .langchain import _producer_for_model, _resolve_model_id
from .tags import parse_tags, strip_tags
from .vector_client import VectorClient

try:
    from llama_index.core.schema import BaseNode, MetadataMode, TextNode
    from llama_index.core.vector_stores.types import (
        BasePydanticVectorStore,
        FilterCondition,
        FilterOperator,
        MetadataFilters,
        VectorStoreQuery,
        VectorStoreQueryResult,
    )
    LLAMAINDEX_AVAILABLE = True
except ImportError:
    LLAMAINDEX_AVAILABLE = False

    class BasePydanticVectorStore:  # type: ignore
        pass


def _filters_to_eq_dict(filters: Optional[MetadataFilters]) -> Optional[dict]:
    if filters is None:
        return None
    if filters.condition != FilterCondition.AND:
        raise NotImplementedError("Only AND metadata filters are supported")
    out: dict = {}
    for f in filters.filters:
        if f.operator != FilterOperator.EQ:
            raise NotImplementedError("Only equality metadata filters are supported")
        out[f.key] = f.value
    return out


class LogosDBIndex(BasePydanticVectorStore):
    stores_text: bool = True
    is_embedding_query: bool = True

    uri: str
    dim: int
    max_elements: int = 1_000_000
    ef_construction: int = 200
    M: int = 16
    ef_search: int = 1600
    use_cosine: bool = True
    model_id: Optional[str] = None

    _vector_client: VectorClient = PrivateAttr()

    def model_post_init(self, __context: Any) -> None:
        if not LLAMAINDEX_AVAILABLE:
            raise ImportError(
                "llama-index-core is required to use LogosDBIndex. "
                "Install with: pip install 'logosdb[llama-index]' or 'logosdb[llamaindex]'"
            )
        distance = DIST_COSINE if self.use_cosine else 0
        resolved = _resolve_model_id(self.model_id, None)
        producer = _producer_for_model(resolved, self.dim) if resolved else None
        self._vector_client = VectorClient(
            self.uri,
            self.dim,
            producer=producer,
            distance=distance,
            max_elements=self.max_elements,
            ef_construction=self.ef_construction,
            M=self.M,
            ef_search=self.ef_search,
        )

    @property
    def client(self) -> DB:
        _, state = self._vector_client._open(None)
        return state.db

    def get(self, node_id: str) -> Optional[TextNode]:
        rec = self._vector_client.fetch([node_id]).get(node_id)
        if rec is None:
            return None
        emb = rec.vector.tolist() if rec.vector is not None else None
        return TextNode(
            id_=rec.id,
            text=rec.text,
            metadata=dict(rec.metadata),
            embedding=emb,
        )

    def add(self, nodes: Sequence[BaseNode], **add_kwargs: Any) -> List[str]:
        if not nodes:
            return []
        ids: List[str] = []
        vectors = []
        texts = []
        metas = []
        refs = []
        for node in nodes:
            if node.embedding is None:
                raise ValueError(
                    f"Node {node.id_} does not have an embedding set. "
                    "Pre-compute embeddings before adding to LogosDBIndex."
                )
            ids.append(node.id_)
            vectors.append(np.array(node.embedding, dtype=np.float32))
            text = (
                node.get_content(metadata_mode=MetadataMode.NONE)
                if MetadataMode
                else str(node.text)
            )
            texts.append(text)
            metas.append(dict(node.metadata) if node.metadata else {})
            refs.append(node.ref_doc_id)

        batch = np.stack(vectors, axis=0)
        self._vector_client.upsert(
            ids, batch, metadatas=metas, texts=texts, refs=refs
        )
        return ids

    def delete(self, ref_doc_id: str, **delete_kwargs: Any) -> None:
        if self._vector_client.delete(ids=[ref_doc_id]):
            return
        _, state = self._vector_client._open(None)
        state.ensure_id_map()
        to_delete: List[str] = []
        for row_id in state.db.live_ids():
            row = state.db.get(row_id)
            tags = parse_tags(row.text or "")
            if tags and tags.get("_ref") == ref_doc_id:
                ext = state.row_to_ext.get(row_id)
                if ext:
                    to_delete.append(ext)
        if to_delete:
            self._vector_client.delete(ids=to_delete)

    def query(
        self,
        query: VectorStoreQuery,
        **kwargs: Any,
    ) -> VectorStoreQueryResult:
        if query.query_embedding is None:
            raise ValueError("LogosDBIndex.query() requires query_embedding")

        query_embedding = np.array(query.query_embedding, dtype=np.float32)
        top_k = query.similarity_top_k or 4
        ts_from = kwargs.get("ts_from", "")
        ts_to = kwargs.get("ts_to", "")

        filt = _filters_to_eq_dict(query.filters)

        if ts_from or ts_to:
            db = self.client
            hits = db.search_ts_range(
                query_embedding,
                top_k=top_k,
                ts_from=ts_from,
                ts_to=ts_to,
            )
            nodes: List[TextNode] = []
            similarities: List[float] = []
            out_ids: List[str] = []
            _, state = self._vector_client._open(None)
            state.ensure_id_map()
            for h in hits:
                ext = state.row_to_ext.get(h.id, str(h.id))
                meta = self._vector_client._metadata_from_row(
                    h.text or "", h.timestamp or ""
                )
                meta["score"] = h.score
                meta["row_id"] = h.id
                nodes.append(
                    TextNode(id_=ext, text=strip_tags(h.text or ""), metadata=meta)
                )
                similarities.append(h.score)
                out_ids.append(ext)
            return VectorStoreQueryResult(
                nodes=nodes, similarities=similarities, ids=out_ids
            )

        records = self._vector_client.query(
            query_embedding,
            top_k=top_k,
            filter=filt,
            include_metadata=True,
        )
        _, state = self._vector_client._open(None)
        state.ensure_id_map()
        nodes = []
        similarities = []
        out_ids = []
        for rec in records:
            meta = dict(rec.metadata)
            if rec.score is not None:
                meta["score"] = rec.score
            row_id = state.ext_to_row.get(rec.id)
            if row_id is not None:
                meta["row_id"] = row_id
            nodes.append(TextNode(id_=rec.id, text=rec.text, metadata=meta))
            similarities.append(float(rec.score or 0.0))
            out_ids.append(rec.id)

        return VectorStoreQueryResult(nodes=nodes, similarities=similarities, ids=out_ids)

    def persist(self, persist_path: str, **persist_kwargs: Any) -> None:
        pass

    @property
    def ref_doc_info(self) -> dict[str, Any]:
        return {}

    def clear(self) -> None:
        raise NotImplementedError(
            "LogosDB does not support clearing via LlamaIndex adapter. "
            "Delete and recreate the database directory manually if needed."
        )

    def count(self) -> int:
        return self._vector_client.stats()["count_live"]

    def __len__(self) -> int:
        return self.count()

    def __repr__(self) -> str:
        return (
            f"LogosDBIndex(uri={self.uri!r}, dim={self.dim}, count={len(self)})"
        )