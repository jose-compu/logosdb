"""Metadata tag suffix serialization (shared with MCP metadata-filter)."""

from __future__ import annotations

import json
from typing import Union, Any

TAGS_PREFIX = "\n[tags:"
TAGS_SUFFIX = "]"

MAX_TAG_KEYS = 32
MAX_TAG_KEY_LEN = 64
MAX_TAG_VAL_LEN = 256

_RESERVED_KEYS = frozenset({"_id", "_ref"})

TagValue = Union[str, int, float, bool, None]


def strip_tags(text: str) -> str:
    """Return stored text without a trailing ``\\n[tags:...]`` suffix."""
    idx = text.rfind(TAGS_PREFIX)
    if idx == -1:
        return text
    return text[:idx]


def parse_tags(text: str | None) -> dict | None:
    if not text:
        return None
    idx = text.rfind(TAGS_PREFIX)
    if idx == -1:
        return None
    payload = text[idx + len(TAGS_PREFIX) :]
    if not payload.endswith(TAGS_SUFFIX):
        return None
    try:
        parsed = json.loads(payload[: -len(TAGS_SUFFIX)])
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, dict) or isinstance(parsed, list):
        return None
    return parsed


def validate_tags(raw: dict) -> dict:
    if not isinstance(raw, dict):
        raise ValueError('"tags" must be a plain object')
    keys = list(raw.keys())
    if len(keys) > MAX_TAG_KEYS:
        raise ValueError(f'"tags" must not exceed {MAX_TAG_KEYS} keys')
    result: dict[str, TagValue] = {}
    for k in keys:
        if k in _RESERVED_KEYS:
            raise ValueError(f'Reserved tag key "{k}" is not allowed in caller metadata')
        if len(k) > MAX_TAG_KEY_LEN:
            raise ValueError(f'Tag key "{k[:20]}…" exceeds {MAX_TAG_KEY_LEN} chars')
        v = raw[k]
        if v is None or isinstance(v, bool) or isinstance(v, (int, float)):
            if isinstance(v, float) and not (v == v):  # NaN
                raise ValueError(f'Tag value for key "{k}" must be a scalar')
            result[k] = v
        elif isinstance(v, str):
            if len(v) > MAX_TAG_VAL_LEN:
                raise ValueError(
                    f'Tag value for key "{k}" exceeds {MAX_TAG_VAL_LEN} chars'
                )
            result[k] = v
        else:
            raise ValueError(
                f'Tag value for key "{k}" must be a string, number, boolean, or null'
            )
    return result


def serialize_tags(text: str, tags: dict) -> str:
    base = strip_tags(text)
    payload = json.dumps(tags, separators=(",", ":"), sort_keys=True)
    return f"{base}{TAGS_PREFIX}{payload}{TAGS_SUFFIX}"


def _compare(a: TagValue, b: TagValue) -> int:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return -1 if a < b else (1 if a > b else 0)
    sa, sb = str(a if a is not None else ""), str(b if b is not None else "")
    if sa < sb:
        return -1
    if sa > sb:
        return 1
    return 0


def _eval_scalar(tag_val: TagValue | None, pred: dict[str, Any]) -> bool:
    if "$exists" in pred:
        return bool(pred["$exists"]) == (tag_val is not None)
    if tag_val is None:
        if "$nin" in pred:
            nin = pred["$nin"]
            return isinstance(nin, list) and None not in nin
        return False
    if "$eq" in pred:
        return tag_val == pred["$eq"]
    if "$ne" in pred:
        return tag_val != pred["$ne"]
    if "$in" in pred:
        inn = pred["$in"]
        return isinstance(inn, list) and tag_val in inn
    if "$nin" in pred:
        nin = pred["$nin"]
        return isinstance(nin, list) and tag_val not in nin
    if tag_val is None:
        return False
    if "$gt" in pred and pred["$gt"] is not None:
        if _compare(tag_val, pred["$gt"]) <= 0:
            return False
    if "$gte" in pred and pred["$gte"] is not None:
        if _compare(tag_val, pred["$gte"]) < 0:
            return False
    if "$lt" in pred and pred["$lt"] is not None:
        if _compare(tag_val, pred["$lt"]) >= 0:
            return False
    if "$lte" in pred and pred["$lte"] is not None:
        if _compare(tag_val, pred["$lte"]) > 0:
            return False
    return True


def matches_filter(tags: dict | None, filt: dict) -> bool:
    """Return True if tag dict satisfies all top-level filter predicates (AND)."""
    t = tags if tags is not None else {}
    for key, pred_or_val in filt.items():
        tag_val: TagValue | None
        if key in t:
            tag_val = t[key]  # type: ignore[assignment]
        else:
            tag_val = None

        if isinstance(pred_or_val, dict) and pred_or_val is not None:
            if not _eval_scalar(tag_val, pred_or_val):
                return False
        else:
            if tag_val != pred_or_val:
                return False
    return True