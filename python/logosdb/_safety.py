"""Shared input validation for Python integration adapters.

Aligned with ``mcp/src/security.ts`` and ``mcp/src/store.ts`` namespace rules.
"""

from __future__ import annotations

import os
import re
import unicodedata
from pathlib import Path
from typing import Any, Optional, Sequence

MAX_TEXT_CHARS = 512 * 1024
MAX_METADATA_CHARS = 32 * 1024
DEFAULT_HTTP_TIMEOUT_SEC = 30

NAMESPACE_RE = re.compile(r"^[a-zA-Z0-9_\-\.]+$")


def redact_secrets(message: str) -> str:
    """Remove likely API tokens from a string (e.g. HTTP error bodies)."""
    out = re.sub(r"(?i)\bBearer\s+\S+", "Bearer ***", message)
    out = re.sub(r"(?i)\b(sk-[A-Za-z0-9]{8,})\b", "sk-***", out)
    out = re.sub(
        r"(?i)(api[_-]?key\s*[:=]\s*)([\"']?)[^\"'\s,}]+",
        r"\1\2***",
        out,
    )
    out = re.sub(
        r"(?i)(x-api-key\s*[:=]\s*)([\"']?)[^\"'\s,}]+",
        r"\1\2***",
        out,
    )
    return out


def validate_namespace(name: str, *, label: str = "namespace") -> str:
    if not name:
        raise ValueError(f"Invalid {label}: empty string")
    if not NAMESPACE_RE.fullmatch(name):
        raise ValueError(
            f'Invalid {label}: "{name}". Use [a-z A-Z 0-9 _ - .] only.'
        )
    return name


validate_collection_name = validate_namespace


def assert_no_disallowed_controls(s: str, label: str) -> None:
    for ch in s:
        code = ord(ch)
        if code == 0:
            raise ValueError(f"{label} must not contain NUL")
        if code < 32 and code not in (9, 10, 13):
            raise ValueError(f"{label} contains disallowed control character")


def _assert_no_bidi_or_invisible(s: str, label: str) -> None:
    for i, ch in enumerate(s):
        cp = ord(ch)
        if cp in (0x200B, 0x200C, 0x200D, 0x200E, 0x200F, 0x2060):
            raise ValueError(
                f"{label} contains disallowed Unicode format/bidi character (U+{cp:04X})"
            )
        if 0x202A <= cp <= 0x202E or 0x2066 <= cp <= 0x2069:
            raise ValueError(
                f"{label} contains disallowed Unicode format/bidi character (U+{cp:04X})"
            )
        if cp == 0xFEFF and i != 0:
            raise ValueError(
                f"{label} contains disallowed Unicode format/bidi character (U+FEFF)"
            )
        if 0xE0000 <= cp <= 0xE007F:
            raise ValueError(
                f"{label} contains disallowed Unicode format/bidi character (U+{cp:05X})"
            )


def normalize_and_validate_user_text(s: str, label: str) -> str:
    normalized = unicodedata.normalize("NFC", s)
    assert_no_disallowed_controls(normalized, label)
    _assert_no_bidi_or_invisible(normalized, label)
    return normalized


def validate_user_text(s: str, label: str = "text") -> str:
    if len(s) > MAX_TEXT_CHARS:
        raise ValueError(
            f"{label} exceeds maximum length ({MAX_TEXT_CHARS} characters)"
        )
    return normalize_and_validate_user_text(s, label)


def validate_metadata(metadata: Optional[str]) -> Optional[str]:
    if metadata is None:
        return None
    if len(metadata) > MAX_METADATA_CHARS:
        raise ValueError(
            f"metadata exceeds maximum length ({MAX_METADATA_CHARS} characters)"
        )
    return normalize_and_validate_user_text(metadata, "metadata")


def clamp_top_k(raw: int, *, min_k: int = 1, max_k: int = 500) -> int:
    if not isinstance(raw, int) or raw < min_k or raw > max_k:
        raise ValueError(f"top_k must be between {min_k} and {max_k}")
    return raw


def resolve_confined_path(raw_path: str, index_root: Optional[Path] = None) -> Path:
    target = Path(raw_path).expanduser().resolve()
    if index_root is not None:
        root = index_root.resolve()
        try:
            target.relative_to(root)
        except ValueError as exc:
            raise ValueError(
                f"Path '{target}' is outside the allowed index root '{root}'."
            ) from exc
    return target


def join_under_root(root: str, name: str) -> str:
    validate_namespace(name, label="collection")
    joined = os.path.join(root, name)
    root_real = os.path.realpath(os.path.abspath(root))
    joined_real = os.path.realpath(joined)
    if joined_real != root_real and not joined_real.startswith(root_real + os.sep):
        raise ValueError(f"Invalid collection path for name: {name!r}")
    return joined


def http_raise_for_status(response: Any, *, provider: str) -> None:
    import requests

    if response.ok:
        return
    try:
        detail = redact_secrets((response.text or "")[:512]).strip()
    except Exception:
        detail = ""
    if detail:
        msg = f"{provider} HTTP {response.status_code}: {detail}"
    else:
        msg = f"{provider} HTTP {response.status_code}"
    raise requests.HTTPError(msg, response=response)


def validate_texts_batch(texts: Sequence[str], *, label: str = "text") -> list[str]:
    return [validate_user_text(t, label) for t in texts]
