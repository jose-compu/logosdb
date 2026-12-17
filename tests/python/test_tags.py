"""Tag suffix contract (MCP-aligned)."""

from __future__ import annotations

import json

from logosdb.tags import parse_tags, serialize_tags, strip_tags, validate_tags


def test_serialize_exact_suffix():
    obj = {"_id": "doc-1", "source": "docs"}
    stored = serialize_tags("hello", obj)
    assert stored == 'hello\n[tags:{"_id":"doc-1","source":"docs"}]'
    assert json.dumps(obj, separators=(",", ":"), sort_keys=True) == (
        '{"_id":"doc-1","source":"docs"}'
    )


def test_round_trip():
    raw = {"lang": "ts", "n": 3, "ok": True, "empty": None}
    stored = serialize_tags("body", raw)
    assert strip_tags(stored) == "body"
    assert parse_tags(stored) == raw


def test_validate_rejects_reserved_in_caller_metadata():
    try:
        validate_tags({"_id": "x"})
        assert False, "expected ValueError"
    except ValueError as e:
        assert "_id" in str(e)