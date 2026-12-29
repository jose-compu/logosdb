"""Pinecone-like HTTP data plane over :class:`logosdb.VectorClient`.

Routes (JSON in, JSON out):

* ``POST /vectors/upsert``    ``{"vectors": [{"id", "values", "metadata"?, "text"?}], "namespace"?}``
* ``POST /query``             ``{"vector", "topK"?, "filter"?, "includeValues"?, "includeMetadata"?, "namespace"?}``
* ``POST /vectors/fetch``     ``{"ids": [...], "namespace"?}`` (also ``GET /vectors/fetch?ids=a&ids=b&namespace=x``)
* ``POST /vectors/delete``    ``{"ids"?: [...], "filter"?: {...}, "namespace"?}``
* ``GET  /describe``          dimension, total count, per-namespace counts
  (``GET|POST /describe_index_stats`` is an alias)
* ``GET  /openapi.json``      OpenAPI 3.0 document
* ``GET  /healthz``           liveness probe, no auth

Safety defaults:

* Binds to ``127.0.0.1``. Binding to any other address requires an API key
  unless ``--allow-unauthenticated`` is passed explicitly.
* When an API key is configured (``LOGOSDB_HTTP_API_KEY``), every route except
  ``/healthz`` requires the ``Api-Key`` header (or ``Authorization: Bearer``).
* Request bodies are capped (``--max-body-bytes``, default 16 MiB).

Single writer: one server process owns the database directory. Do not point a
second server, or an in-process ``DB`` / ``VectorClient``, at the same root
while the server runs. Requests are serialized with a lock inside the process.

Run::

    logosdb-http --root ./data --dim 384
    python -m logosdb.http_server --root ./data --dim 384   # same thing
"""

from __future__ import annotations

import argparse
import hmac
import ipaddress
import json
import os
import sys
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional
from urllib.parse import parse_qs, urlsplit

import numpy as np

from .vector_client import VectorClient, VectorRecord

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8080
DEFAULT_MAX_BODY_BYTES = 16 * 1024 * 1024
MAX_UPSERT_VECTORS = 1000
MAX_FETCH_IDS = 1000
MAX_TOP_K = 10_000
MAX_ID_LEN = 512
API_KEY_ENV = "LOGOSDB_HTTP_API_KEY"


class HttpError(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


def is_loopback_host(host: str) -> bool:
    if host in ("localhost", "ip6-localhost"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _opt(body: Dict[str, Any], camel: str, snake: str, default: Any = None) -> Any:
    if camel in body:
        return body[camel]
    return body.get(snake, default)


def _as_bool(value: Any, name: str) -> bool:
    if isinstance(value, bool):
        return value
    raise HttpError(400, f'"{name}" must be a boolean')


def _namespace(body: Dict[str, Any], default: str) -> str:
    ns = body.get("namespace")
    if ns is None or ns == "":
        return default
    if not isinstance(ns, str):
        raise HttpError(400, '"namespace" must be a string')
    return ns


def _check_id(value: Any) -> str:
    if not isinstance(value, str) or not value:
        raise HttpError(400, "every id must be a non-empty string")
    if len(value) > MAX_ID_LEN:
        raise HttpError(400, f"id longer than {MAX_ID_LEN} characters")
    return value


def _check_ids(value: Any, limit: int) -> List[str]:
    if not isinstance(value, list):
        raise HttpError(400, '"ids" must be an array of strings')
    if len(value) > limit:
        raise HttpError(400, f'"ids" must not exceed {limit} entries')
    return [_check_id(v) for v in value]


def _vector(values: Any, dim: int, name: str) -> np.ndarray:
    if not isinstance(values, list) or len(values) != dim:
        raise HttpError(400, f'"{name}" must be an array of {dim} numbers')
    for v in values:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise HttpError(400, f'"{name}" must contain only numbers')
    arr = np.asarray(values, dtype=np.float32)
    if not np.all(np.isfinite(arr)):
        raise HttpError(400, f'"{name}" must contain only finite numbers')
    return arr


def _record_json(rec: VectorRecord, include_values: bool, include_metadata: bool) -> Dict[str, Any]:
    out: Dict[str, Any] = {"id": rec.id}
    if rec.score is not None:
        out["score"] = rec.score
    if include_values and rec.vector is not None:
        out["values"] = np.asarray(rec.vector, dtype=np.float32).tolist()
    if include_metadata:
        out["metadata"] = rec.metadata
        if rec.text:
            out["text"] = rec.text
    return out


class LogosDBHttpApp:
    """Transport-free request handling; the HTTP handler only does I/O."""

    def __init__(self, client: VectorClient, *, default_namespace: str = "default") -> None:
        self.client = client
        self.dim = client._dim
        self.default_namespace = default_namespace
        self.lock = threading.Lock()

    def upsert(self, body: Dict[str, Any]) -> Dict[str, Any]:
        vectors = body.get("vectors")
        if not isinstance(vectors, list) or not vectors:
            raise HttpError(400, '"vectors" must be a non-empty array')
        if len(vectors) > MAX_UPSERT_VECTORS:
            raise HttpError(400, f'"vectors" must not exceed {MAX_UPSERT_VECTORS} entries')
        ids: List[str] = []
        rows: List[np.ndarray] = []
        metas: List[dict] = []
        texts: List[str] = []
        seen = set()
        for item in vectors:
            if not isinstance(item, dict):
                raise HttpError(400, "each vector must be an object")
            vid = _check_id(item.get("id"))
            if vid in seen:
                raise HttpError(400, f'duplicate id "{vid}" in one upsert')
            seen.add(vid)
            meta = item.get("metadata") or {}
            if not isinstance(meta, dict):
                raise HttpError(400, '"metadata" must be an object')
            text = item.get("text") or ""
            if not isinstance(text, str):
                raise HttpError(400, '"text" must be a string')
            ids.append(vid)
            rows.append(_vector(item.get("values"), self.dim, "values"))
            metas.append(meta)
            texts.append(text)
        ns = _namespace(body, self.default_namespace)
        with self.lock:
            self.client.upsert(ids, np.stack(rows), metadatas=metas, texts=texts, namespace=ns)
        return {"upsertedCount": len(ids)}

    def query(self, body: Dict[str, Any]) -> Dict[str, Any]:
        top_k = _opt(body, "topK", "top_k", 10)
        if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= MAX_TOP_K:
            raise HttpError(400, f'"topK" must be an integer between 1 and {MAX_TOP_K}')
        include_values = _as_bool(_opt(body, "includeValues", "include_values", False), "includeValues")
        include_metadata = _as_bool(
            _opt(body, "includeMetadata", "include_metadata", False), "includeMetadata"
        )
        filt = body.get("filter")
        if filt is not None and not isinstance(filt, dict):
            raise HttpError(400, '"filter" must be an object')
        ns = _namespace(body, self.default_namespace)
        vec = _vector(body.get("vector"), self.dim, "vector")
        with self.lock:
            hits = self.client.query(
                vec,
                top_k=top_k,
                filter=filt or None,
                include_vectors=include_values,
                include_metadata=include_metadata,
                namespace=ns,
            )
        return {
            "matches": [_record_json(h, include_values, include_metadata) for h in hits],
            "namespace": ns,
        }

    def fetch(self, body: Dict[str, Any]) -> Dict[str, Any]:
        ids = _check_ids(body.get("ids"), MAX_FETCH_IDS)
        ns = _namespace(body, self.default_namespace)
        with self.lock:
            found = self.client.fetch(ids, namespace=ns)
        return {
            "vectors": {k: _record_json(v, True, True) for k, v in found.items()},
            "namespace": ns,
        }

    def delete(self, body: Dict[str, Any]) -> Dict[str, Any]:
        if _opt(body, "deleteAll", "delete_all", False):
            raise HttpError(400, '"deleteAll" is not supported; pass "ids" or "filter"')
        ids = body.get("ids")
        filt = body.get("filter")
        if ids is None and filt is None:
            raise HttpError(400, 'delete requires "ids" and/or "filter"')
        id_list = _check_ids(ids, MAX_FETCH_IDS) if ids is not None else None
        if filt is not None and (not isinstance(filt, dict) or not filt):
            raise HttpError(400, '"filter" must be a non-empty object')
        ns = _namespace(body, self.default_namespace)
        with self.lock:
            n = self.client.delete(ids=id_list, filter=filt, namespace=ns)
        return {"deletedCount": n}

    def describe(self) -> Dict[str, Any]:
        with self.lock:
            stats = self.client.stats()
        return {
            "dimension": stats["dim"],
            "totalVectorCount": stats["count_live"],
            "namespaces": {
                name: {"vectorCount": info["count_live"]}
                for name, info in sorted(stats["namespaces"].items())
            },
        }


def _schema_ref(name: str) -> Dict[str, str]:
    return {"$ref": f"#/components/schemas/{name}"}


def _json_body(name: str) -> Dict[str, Any]:
    return {"required": True, "content": {"application/json": {"schema": _schema_ref(name)}}}


def _json_ok(name: str) -> Dict[str, Any]:
    return {
        "200": {"description": "OK", "content": {"application/json": {"schema": _schema_ref(name)}}},
        "400": {"description": "Invalid request", "content": {"application/json": {"schema": _schema_ref("Error")}}},
        "401": {"description": "Missing or wrong API key"},
    }


def openapi_spec() -> Dict[str, Any]:
    """Return the OpenAPI 3.0 document served at ``/openapi.json``."""
    from . import __version__

    vector_values = {"type": "array", "items": {"type": "number"}}
    metadata = {"type": "object", "additionalProperties": True}
    namespace = {"type": "string", "pattern": "^[A-Za-z0-9_.-]+$", "default": "default"}
    filt = {
        "type": "object",
        "additionalProperties": True,
        "description": "Top-level AND of field equality or operator objects ($eq, $ne, $gt, $gte, $lt, $lte, $in, $nin, $exists).",
    }
    record = {
        "type": "object",
        "required": ["id"],
        "properties": {
            "id": {"type": "string"},
            "score": {"type": "number"},
            "values": vector_values,
            "metadata": metadata,
            "text": {"type": "string"},
        },
    }
    return {
        "openapi": "3.0.3",
        "info": {
            "title": "LogosDB HTTP data plane",
            "version": __version__,
            "description": "Pinecone-like upsert, query, fetch, delete and describe over one LogosDB root. Single writer: one server process owns the root.",
        },
        "components": {
            "securitySchemes": {"ApiKeyAuth": {"type": "apiKey", "in": "header", "name": "Api-Key"}},
            "schemas": {
                "Error": {
                    "type": "object",
                    "properties": {
                        "error": {
                            "type": "object",
                            "properties": {"code": {"type": "integer"}, "message": {"type": "string"}},
                        }
                    },
                },
                "UpsertRequest": {
                    "type": "object",
                    "required": ["vectors"],
                    "properties": {
                        "vectors": {
                            "type": "array",
                            "maxItems": MAX_UPSERT_VECTORS,
                            "items": {
                                "type": "object",
                                "required": ["id", "values"],
                                "properties": {
                                    "id": {"type": "string", "maxLength": MAX_ID_LEN},
                                    "values": vector_values,
                                    "metadata": metadata,
                                    "text": {"type": "string"},
                                },
                            },
                        },
                        "namespace": namespace,
                    },
                },
                "UpsertResponse": {"type": "object", "properties": {"upsertedCount": {"type": "integer"}}},
                "QueryRequest": {
                    "type": "object",
                    "required": ["vector"],
                    "properties": {
                        "vector": vector_values,
                        "topK": {"type": "integer", "minimum": 1, "maximum": MAX_TOP_K, "default": 10},
                        "filter": filt,
                        "includeValues": {"type": "boolean", "default": False},
                        "includeMetadata": {"type": "boolean", "default": False},
                        "namespace": namespace,
                    },
                },
                "QueryResponse": {
                    "type": "object",
                    "properties": {"matches": {"type": "array", "items": record}, "namespace": {"type": "string"}},
                },
                "FetchRequest": {
                    "type": "object",
                    "required": ["ids"],
                    "properties": {
                        "ids": {"type": "array", "items": {"type": "string"}, "maxItems": MAX_FETCH_IDS},
                        "namespace": namespace,
                    },
                },
                "FetchResponse": {
                    "type": "object",
                    "properties": {
                        "vectors": {"type": "object", "additionalProperties": record},
                        "namespace": {"type": "string"},
                    },
                },
                "DeleteRequest": {
                    "type": "object",
                    "properties": {
                        "ids": {"type": "array", "items": {"type": "string"}, "maxItems": MAX_FETCH_IDS},
                        "filter": filt,
                        "namespace": namespace,
                    },
                },
                "DeleteResponse": {"type": "object", "properties": {"deletedCount": {"type": "integer"}}},
                "DescribeResponse": {
                    "type": "object",
                    "properties": {
                        "dimension": {"type": "integer"},
                        "totalVectorCount": {"type": "integer"},
                        "namespaces": {
                            "type": "object",
                            "additionalProperties": {
                                "type": "object",
                                "properties": {"vectorCount": {"type": "integer"}},
                            },
                        },
                    },
                },
            },
        },
        "security": [{"ApiKeyAuth": []}],
        "paths": {
            "/vectors/upsert": {
                "post": {"summary": "Insert or overwrite vectors by id", "requestBody": _json_body("UpsertRequest"), "responses": _json_ok("UpsertResponse")}
            },
            "/query": {
                "post": {"summary": "Nearest-neighbour query in one namespace", "requestBody": _json_body("QueryRequest"), "responses": _json_ok("QueryResponse")}
            },
            "/vectors/fetch": {
                "post": {"summary": "Fetch vectors by id", "requestBody": _json_body("FetchRequest"), "responses": _json_ok("FetchResponse")},
                "get": {
                    "summary": "Fetch vectors by id (query string)",
                    "parameters": [
                        {"name": "ids", "in": "query", "required": True, "schema": {"type": "array", "items": {"type": "string"}}, "style": "form", "explode": True},
                        {"name": "namespace", "in": "query", "schema": namespace},
                    ],
                    "responses": _json_ok("FetchResponse"),
                },
            },
            "/vectors/delete": {
                "post": {"summary": "Delete vectors by id and/or filter", "requestBody": _json_body("DeleteRequest"), "responses": _json_ok("DeleteResponse")}
            },
            "/describe": {"get": {"summary": "Dimension and per-namespace counts", "responses": _json_ok("DescribeResponse")}},
            "/describe_index_stats": {
                "get": {"summary": "Alias of /describe", "responses": _json_ok("DescribeResponse")},
                "post": {"summary": "Alias of /describe", "responses": _json_ok("DescribeResponse")},
            },
            "/healthz": {"get": {"summary": "Liveness probe (no auth)", "security": [], "responses": {"200": {"description": "OK"}}}},
            "/openapi.json": {"get": {"summary": "This document", "responses": {"200": {"description": "OK"}}}},
        },
    }


def _make_handler(app: LogosDBHttpApp, api_key: Optional[str], max_body: int, quiet: bool):
    key_bytes = api_key.encode("utf-8") if api_key else None

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        # Headers and body go out in separate writes; without TCP_NODELAY a
        # keep-alive client waits on delayed ACK (about 40 ms per request).
        disable_nagle_algorithm = True
        server_version = "logosdb-http"
        sys_version = ""

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            if not quiet:
                super().log_message(format, *args)

        def _send(self, status: int, payload: Dict[str, Any]) -> None:
            data = json.dumps(payload, separators=(",", ":")).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(data)

        def _error(self, status: int, message: str) -> None:
            self._send(status, {"error": {"code": status, "message": message}})

        def _authorized(self) -> bool:
            if key_bytes is None:
                return True
            got = self.headers.get("Api-Key")
            if got is None:
                auth = self.headers.get("Authorization", "")
                if auth.startswith("Bearer "):
                    got = auth[len("Bearer "):]
            if got is None:
                return False
            return hmac.compare_digest(got.encode("utf-8"), key_bytes)

        def _read_json(self) -> Dict[str, Any]:
            length_raw = self.headers.get("Content-Length")
            if self.headers.get("Transfer-Encoding"):
                raise HttpError(411, "chunked bodies are not supported; send Content-Length")
            try:
                length = int(length_raw) if length_raw is not None else 0
            except ValueError:
                raise HttpError(400, "invalid Content-Length") from None
            if length < 0:
                raise HttpError(400, "invalid Content-Length")
            if length > max_body:
                self.close_connection = True
                raise HttpError(413, f"body larger than {max_body} bytes")
            raw = self.rfile.read(length) if length else b""
            if not raw:
                return {}
            try:
                body = json.loads(raw)
            except (ValueError, UnicodeDecodeError):
                raise HttpError(400, "body is not valid JSON") from None
            if not isinstance(body, dict):
                raise HttpError(400, "body must be a JSON object")
            return body

        def _dispatch(self, method: str) -> None:
            url = urlsplit(self.path)
            path = url.path.rstrip("/") or "/"
            try:
                if path == "/healthz" and method == "GET":
                    self._send(200, {"status": "ok"})
                    return
                routes = {
                    ("POST", "/vectors/upsert"),
                    ("POST", "/query"),
                    ("POST", "/vectors/fetch"),
                    ("GET", "/vectors/fetch"),
                    ("POST", "/vectors/delete"),
                    ("GET", "/describe"),
                    ("GET", "/describe_index_stats"),
                    ("POST", "/describe_index_stats"),
                    ("GET", "/openapi.json"),
                }
                known_paths = {p for _, p in routes} | {"/healthz"}
                if path not in known_paths:
                    raise HttpError(404, "not found")
                if (method, path) not in routes:
                    raise HttpError(405, "method not allowed")
                if not self._authorized():
                    self._read_json_safely()
                    raise HttpError(401, "missing or invalid API key")
                body = self._read_json() if method == "POST" else {}
                if path == "/vectors/upsert":
                    result = app.upsert(body)
                elif path == "/query":
                    result = app.query(body)
                elif path == "/vectors/fetch":
                    if method == "GET":
                        qs = parse_qs(url.query)
                        body = {"ids": qs.get("ids", [])}
                        if "namespace" in qs:
                            body["namespace"] = qs["namespace"][0]
                    result = app.fetch(body)
                elif path == "/vectors/delete":
                    result = app.delete(body)
                elif path == "/openapi.json":
                    result = openapi_spec()
                else:
                    result = app.describe()
                self._send(200, result)
            except HttpError as e:
                self._error(e.status, e.message)
            except ValueError as e:
                self._error(400, str(e))
            except Exception:  # pragma: no cover - defensive, no traceback leak
                self._error(500, "internal error")

        def _read_json_safely(self) -> None:
            # Drain a small body so keep-alive stays in sync; otherwise close.
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = 0
            if 0 < length <= max_body:
                self.rfile.read(length)
            elif length > max_body:
                self.close_connection = True

        def do_GET(self) -> None:  # noqa: N802
            self._dispatch("GET")

        def do_POST(self) -> None:  # noqa: N802
            self._dispatch("POST")

        def do_PUT(self) -> None:  # noqa: N802
            self._dispatch("PUT")

        def do_DELETE(self) -> None:  # noqa: N802
            self._dispatch("DELETE")

    return Handler


def create_server(
    client: VectorClient,
    *,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    api_key: Optional[str] = None,
    allow_unauthenticated: bool = False,
    max_body_bytes: int = DEFAULT_MAX_BODY_BYTES,
    quiet: bool = False,
    default_namespace: str = "default",
) -> ThreadingHTTPServer:
    """Build (but do not start) the HTTP server. Call ``serve_forever()`` on it.

    Refuses a non-loopback ``host`` without ``api_key`` unless
    ``allow_unauthenticated`` is True.
    """
    if api_key is not None and not api_key:
        raise ValueError("api_key must be a non-empty string")
    if not is_loopback_host(host) and not api_key and not allow_unauthenticated:
        raise ValueError(
            f"refusing to bind {host!r} without an API key; set {API_KEY_ENV} "
            "or pass allow_unauthenticated=True (--allow-unauthenticated)"
        )
    app = LogosDBHttpApp(client, default_namespace=default_namespace)
    handler = _make_handler(app, api_key, max_body_bytes, quiet)
    server = ThreadingHTTPServer((host, port), handler)
    server.daemon_threads = True
    return server


def _parse_args(argv: Optional[List[str]]) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="logosdb-http",
        description="Pinecone-like HTTP data plane over a LogosDB root (single writer).",
    )
    p.add_argument("--root", help="Directory holding one sub-directory per namespace (required)")
    p.add_argument("--dim", type=int, help="Vector dimension (required)")
    p.add_argument("--host", default=os.environ.get("LOGOSDB_HTTP_HOST", DEFAULT_HOST))
    p.add_argument("--port", type=int, default=int(os.environ.get("LOGOSDB_HTTP_PORT", DEFAULT_PORT)))
    p.add_argument("--namespace", default="default", help="Namespace used when a request omits one")
    p.add_argument("--max-body-bytes", type=int, default=DEFAULT_MAX_BODY_BYTES)
    p.add_argument("--ef-search", type=int, default=1600)
    p.add_argument("--max-elements", type=int, default=1_000_000)
    p.add_argument(
        "--allow-unauthenticated",
        action="store_true",
        help=f"Allow a non-loopback --host without {API_KEY_ENV} (not recommended)",
    )
    p.add_argument("--quiet", action="store_true", help="Do not log requests")
    p.add_argument("--print-openapi", action="store_true", help="Print the OpenAPI document and exit")
    args = p.parse_args(argv)
    if not args.print_openapi and (args.root is None or args.dim is None):
        p.error("--root and --dim are required")
    return args


def main(argv: Optional[List[str]] = None) -> int:
    args = _parse_args(argv)
    if args.print_openapi:
        print(json.dumps(openapi_spec(), indent=2))
        return 0
    api_key = os.environ.get(API_KEY_ENV) or None
    client = VectorClient(
        args.root,
        args.dim,
        namespace=args.namespace,
        ef_search=args.ef_search,
        max_elements=args.max_elements,
    )
    try:
        server = create_server(
            client,
            host=args.host,
            port=args.port,
            api_key=api_key,
            allow_unauthenticated=args.allow_unauthenticated,
            max_body_bytes=args.max_body_bytes,
            quiet=args.quiet,
            default_namespace=args.namespace,
        )
    except ValueError as e:
        print(f"logosdb-http: {e}", file=sys.stderr)
        return 2
    host, port = server.server_address[:2]
    auth = "API key required" if api_key else "no API key"
    print(f"logosdb-http listening on http://{host}:{port} ({auth}; single writer on {args.root})", file=sys.stderr)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
