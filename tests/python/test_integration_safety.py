"""Security validation tests for Python integration adapters."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

import importlib.util
from pathlib import Path

_SAFETY_PATH = Path(__file__).resolve().parents[2] / "python" / "logosdb" / "_safety.py"
_spec = importlib.util.spec_from_file_location("logosdb._safety", _SAFETY_PATH)
assert _spec and _spec.loader
_safety = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_safety)

MAX_TEXT_CHARS = _safety.MAX_TEXT_CHARS
http_raise_for_status = _safety.http_raise_for_status
join_under_root = _safety.join_under_root
redact_secrets = _safety.redact_secrets
validate_namespace = _safety.validate_namespace
validate_user_text = _safety.validate_user_text


def test_validate_namespace_rejects_traversal() -> None:
    with pytest.raises(ValueError, match="Invalid collection"):
        validate_namespace("../etc", label="collection")


def test_validate_user_text_rejects_nul() -> None:
    with pytest.raises(ValueError, match="NUL"):
        validate_user_text("hello\x00world")


def test_validate_user_text_rejects_oversize() -> None:
    with pytest.raises(ValueError, match="exceeds maximum length"):
        validate_user_text("x" * (MAX_TEXT_CHARS + 1))


def test_redact_secrets_masks_bearer() -> None:
    body = '{"error":"invalid Bearer sk-live-abcdefghijklmnop"}'
    clean = redact_secrets(body)
    assert "sk-live" not in clean
    assert "Bearer ***" in clean or "***" in clean


def test_http_raise_for_status_sanitizes_body() -> None:
    requests = pytest.importorskip("requests")

    resp = MagicMock()
    resp.ok = False
    resp.status_code = 401
    resp.text = '{"message":"bad token Bearer sk-secret-key-12345"}'

    with pytest.raises(requests.HTTPError) as exc:
        http_raise_for_status(resp, provider="OpenAI")
    assert "sk-secret-key" not in str(exc.value)


def test_join_under_root_rejects_bad_name(tmp_path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    with pytest.raises(ValueError):
        join_under_root(str(root), "bad/name")


@pytest.mark.parametrize(
    "bad_name",
    ["../escape", "foo/bar", "ns with space", ""],
)
def test_collection_names_used_by_mem0(bad_name: str) -> None:
    with pytest.raises(ValueError, match="Invalid collection"):
        validate_namespace(bad_name, label="collection")