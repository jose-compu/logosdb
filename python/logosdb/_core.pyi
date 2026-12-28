"""Type stubs for the logosdb native extension module."""

from __future__ import annotations

from typing import Iterable, List, Optional, Tuple, overload

import numpy as np
from numpy.typing import NDArray

__version__: str
LOGOSDB_VERSION: str

DIST_IP: int
DIST_COSINE: int
DIST_L2: int
DTYPE_FLOAT32: int
DTYPE_FLOAT16: int
DTYPE_INT8: int

class SearchHit:
    id: int
    score: float
    text: str
    timestamp: str
    def __iter__(self) -> Iterable: ...
    def __repr__(self) -> str: ...

class Row:
    id: int
    embedding: NDArray[np.float32]
    text: str
    timestamp: str
    def __repr__(self) -> str: ...

class DB:
    def __init__(
        self,
        path: str,
        dim: int,
        max_elements: int = 1_000_000,
        max_capacity: int = 0,
        ef_construction: int = 200,
        M: int = 16,
        ef_search: int = 1600,  # 1..4096; out-of-range raises at open
        distance: int = 0,
        dtype: int = 0,
        max_text: int = 0,
        exclusive: bool = False,
        random_seed: int = 100,
        *,
        producer: dict | None = None,
    ) -> None: ...
    @property
    def dim(self) -> int: ...
    def put(
        self,
        embedding: NDArray[np.float32],
        text: str = "",
        timestamp: str = "",
        *,
        producer: dict | None = None,
    ) -> int: ...
    def producer(self) -> dict | None: ...
    def check_producer(self, producer: dict) -> None: ...
    def put_batch(
        self,
        embeddings: NDArray[np.float32],
        texts: Optional[List[str]] = None,
        timestamps: Optional[List[str]] = None,
    ) -> List[int]: ...
    def export_ndjson(
        self,
        out_path: str,
        start_id: int = 0,
        end_id_exclusive: int = 0,
    ) -> None: ...
    def import_ndjson(
        self,
        in_path: str,
        chunk_size: int = 1024,
        checkpoint_path: str = "",
        resume: bool = False,
    ) -> None: ...
    def delete(self, id: int) -> None: ...
    def update(
        self,
        id: int,
        embedding: NDArray[np.float32],
        text: str = "",
        timestamp: str = "",
    ) -> int: ...
    def replace(
        self,
        id: int,
        embedding: NDArray[np.float32],
        text: Optional[str] = None,
        timestamp: Optional[str] = None,
        *,
        producer: Optional[dict] = None,
    ) -> None: ...
    def upsert_by_key(
        self,
        key: str,
        embedding: NDArray[np.float32],
        text: str = "",
        timestamp: str = "",
        *,
        producer: Optional[dict] = None,
    ) -> int: ...
    def get_id_by_key(self, key: str) -> Optional[int]: ...
    def get_by_key(self, key: str) -> Row: ...
    def delete_by_key(self, key: str) -> None: ...
    def set_payload(
        self,
        id: int,
        label: int = 0,
        y: float = 0.0,
        tag_bits: int = 0,
        flags: int = 0,
    ) -> None: ...
    def set_payload_batch(
        self,
        ids: NDArray[np.uint64],
        labels: NDArray[np.uint32],
        ys: NDArray[np.float32],
        tag_bits: NDArray[np.uint64],
        flags: Optional[NDArray[np.uint8]] = None,
    ) -> None: ...
    def get_payload(self, id: int) -> Optional[dict]: ...
    def search_payload(
        self,
        query: NDArray[np.float32],
        top_k: int = 5,
        *,
        label: Optional[int] = None,
        tag_bits_all: int = 0,
        tag_bits_any: int = 0,
        tag_bits_none: int = 0,
        ef_search: Optional[int] = None,
        producer: Optional[dict] = None,
    ) -> List[SearchHit]: ...
    def get(self, id: int) -> Row: ...
    def set_ef_search(self, ef: int) -> None: ...
    def search(
        self,
        query: NDArray[np.float32],
        top_k: int = 5,
        *,
        allow: Optional[NDArray[np.uint64]] = None,
        deny: Optional[NDArray[np.uint64]] = None,
        min_score: Optional[float] = None,
        ts_from: str = "",
        ts_to: str = "",
        skip_empty_ts: bool = False,
        ef_search: Optional[int] = None,
    ) -> List[SearchHit]: ...
    def search_batch(
        self,
        queries: NDArray[np.float32],
        k: int = 10,
        *,
        allow: Optional[NDArray[np.uint64]] = None,
        deny: Optional[NDArray[np.uint64]] = None,
        min_score: Optional[float] = None,
        ts_from: str = "",
        ts_to: str = "",
        skip_empty_ts: bool = False,
        ef_search: Optional[int] = None,
    ) -> Tuple[NDArray[np.uint64], NDArray[np.float32]]: ...
    def get_many(self, ids: NDArray[np.uint64]) -> NDArray[np.float32]: ...
    def search_ts_range(
        self,
        query: NDArray[np.float32],
        top_k: int = 5,
        ts_from: str = "",
        ts_to: str = "",
        candidate_k: int = 0,
    ) -> List[SearchHit]: ...
    def count(self) -> int: ...
    def count_live(self) -> int: ...
    def index_capacity(self) -> int: ...
    def live_ids(self) -> List[int]: ...
    def raw_vectors(self) -> NDArray[np.float32]: ...
    def sync(self) -> None: ...
    def stats(self) -> dict: ...
    def __len__(self) -> int: ...
    def __repr__(self) -> str: ...

def compact(src: str, dst: str) -> None: ...
def l2_normalize(vec: NDArray[np.float32]) -> bool: ...
def l2_normalized(vec: NDArray[np.float32]) -> NDArray[np.float32]: ...