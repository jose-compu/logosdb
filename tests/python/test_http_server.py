"""Smoke tests for the Pinecone-like HTTP data plane (logosdb.http_server)."""

from __future__ import annotations

import http.client
import json
import tempfile
import threading
from contextlib import contextmanager
from typing import Any, Dict, Iterator, Optional, Tuple

import pytest

from logosdb.http_server import create_server, is_loopback_host, openapi_spec
from logosdb.vector_client import VectorClient

DIM = 4


def _unit(i: int) -> list:
    v = [0.0] * DIM
    v[i % DIM] = 1.0
    return v


@contextmanager
def _server(api_key: Optional[str] = None, max_body_bytes: int = 1 << 20) -> Iterator[Tuple[str, int]]:
    with tempfile.TemporaryDirectory() as td:
        client = VectorClient(td, DIM, ef_search=64, max_elements=1000)
        srv = create_server(client, port=0, api_key=api_key, quiet=True, max_body_bytes=max_body_bytes)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            host, port = srv.server_address[:2]
            yield host, port
        finally:
            srv.shutdown()
            srv.server_close()


def _call(
    addr: Tuple[str, int],
    method: str,
    path: str,
    body: Any = None,
    headers: Optional[Dict[str, str]] = None,
    raw: Optional[bytes] = None,
) -> Tuple[int, Dict[str, Any]]:
    conn = http.client.HTTPConnection(addr[0], addr[1], timeout=10)
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    hdrs = {"Content-Type": "application/json"}
    hdrs.update(headers or {})
    conn.request(method, path, body=data, headers=hdrs)
    resp = conn.getresponse()
    payload = resp.read()
    conn.close()
    return resp.status, (json.loads(payload) if payload else {})


def test_five_operations_roundtrip():
    with _server() as addr:
        st, out = _call(
            addr,
            "POST",
            "/vectors/upsert",
            {
                "vectors": [
                    {"id": "a", "values": _unit(0), "metadata": {"genre": "doc", "year": 2024}, "text": "alpha"},
                    {"id": "b", "values": _unit(1), "metadata": {"genre": "news", "year": 2020}},
                ]
            },
        )
        assert st == 200 and out == {"upsertedCount": 2}

        st, out = _call(addr, "POST", "/query", {"vector": _unit(0), "topK": 2, "includeMetadata": True})
        assert st == 200
        assert out["namespace"] == "default"
        assert out["matches"][0]["id"] == "a"
        assert out["matches"][0]["metadata"]["genre"] == "doc"
        assert out["matches"][0]["text"] == "alpha"
        assert "values" not in out["matches"][0]

        st, out = _call(
            addr, "POST", "/query", {"vector": _unit(0), "topK": 2, "filter": {"year": {"$lt": 2022}}, "includeValues": True}
        )
        assert st == 200 and [m["id"] for m in out["matches"]] == ["b"]
        assert out["matches"][0]["values"] == pytest.approx(_unit(1))
        assert "metadata" not in out["matches"][0]

        st, out = _call(addr, "POST", "/vectors/fetch", {"ids": ["a", "missing"]})
        assert st == 200 and list(out["vectors"]) == ["a"]
        assert out["vectors"]["a"]["values"] == pytest.approx(_unit(0))

        st, out = _call(addr, "GET", "/vectors/fetch?ids=a&ids=b")
        assert st == 200 and sorted(out["vectors"]) == ["a", "b"]

        st, out = _call(addr, "GET", "/describe")
        assert st == 200
        assert out == {"dimension": DIM, "totalVectorCount": 2, "namespaces": {"default": {"vectorCount": 2}}}

        st, out = _call(addr, "POST", "/vectors/delete", {"filter": {"genre": "news"}})
        assert st == 200 and out == {"deletedCount": 1}
        st, out = _call(addr, "POST", "/vectors/delete", {"ids": ["a"]})
        assert st == 200 and out == {"deletedCount": 1}
        st, out = _call(addr, "POST", "/describe_index_stats", {})
        assert st == 200 and out["totalVectorCount"] == 0


def test_upsert_overwrites_same_id():
    with _server() as addr:
        _call(addr, "POST", "/vectors/upsert", {"vectors": [{"id": "x", "values": _unit(0)}]})
        _call(addr, "POST", "/vectors/upsert", {"vectors": [{"id": "x", "values": _unit(2), "metadata": {"v": 2}}]})
        st, out = _call(addr, "POST", "/vectors/fetch", {"ids": ["x"]})
        assert out["vectors"]["x"]["values"] == pytest.approx(_unit(2))
        assert out["vectors"]["x"]["metadata"]["v"] == 2
        st, out = _call(addr, "GET", "/describe")
        assert out["totalVectorCount"] == 1


def test_namespace_isolation():
    with _server() as addr:
        _call(addr, "POST", "/vectors/upsert", {"namespace": "ns-a", "vectors": [{"id": "a1", "values": _unit(0)}]})
        _call(addr, "POST", "/vectors/upsert", {"namespace": "ns-b", "vectors": [{"id": "b1", "values": _unit(0)}]})
        st, out = _call(addr, "POST", "/query", {"namespace": "ns-a", "vector": _unit(0), "topK": 10})
        assert st == 200 and [m["id"] for m in out["matches"]] == ["a1"]
        assert out["namespace"] == "ns-a"
        st, out = _call(addr, "POST", "/vectors/fetch", {"namespace": "ns-b", "ids": ["a1", "b1"]})
        assert list(out["vectors"]) == ["b1"]
        st, out = _call(addr, "POST", "/vectors/delete", {"namespace": "ns-b", "ids": ["a1"]})
        assert out == {"deletedCount": 0}
        st, out = _call(addr, "GET", "/describe")
        assert out["namespaces"] == {"ns-a": {"vectorCount": 1}, "ns-b": {"vectorCount": 1}}
        st, out = _call(addr, "POST", "/query", {"namespace": "../escape", "vector": _unit(0)})
        assert st == 400


def test_validation_errors():
    with _server() as addr:
        cases = [
            ("/vectors/upsert", {"vectors": []}),
            ("/vectors/upsert", {"vectors": [{"id": "a", "values": [1.0, 2.0]}]}),
            ("/vectors/upsert", {"vectors": [{"id": "", "values": _unit(0)}]}),
            ("/vectors/upsert", {"vectors": [{"id": "a", "values": _unit(0)}, {"id": "a", "values": _unit(1)}]}),
            ("/vectors/upsert", {"vectors": [{"id": "a", "values": ["x", 0, 0, 0]}]}),
            ("/query", {"vector": _unit(0), "topK": 0}),
            ("/query", {"vector": _unit(0), "includeValues": "yes"}),
            ("/query", {"topK": 3}),
            ("/vectors/fetch", {"ids": "a"}),
            ("/vectors/delete", {}),
            ("/vectors/delete", {"deleteAll": True}),
            ("/vectors/delete", {"filter": {}}),
        ]
        for path, body in cases:
            st, out = _call(addr, "POST", path, body)
            assert st == 400, (path, body, out)
            assert out["error"]["code"] == 400
        st, out = _call(addr, "POST", "/query", raw=b"{not json")
        assert st == 400
        st, out = _call(addr, "POST", "/query", raw=b"[1, 2]")
        assert st == 400
        st, _ = _call(addr, "GET", "/nope")
        assert st == 404
        st, _ = _call(addr, "GET", "/query")
        assert st == 405


def test_body_limit():
    with _server(max_body_bytes=256) as addr:
        big = {"vectors": [{"id": f"id{i}", "values": _unit(i)} for i in range(50)]}
        st, out = _call(addr, "POST", "/vectors/upsert", big)
        assert st == 413


def test_api_key_required_when_configured():
    with _server(api_key="s3cret") as addr:
        st, _ = _call(addr, "GET", "/healthz")
        assert st == 200
        st, out = _call(addr, "GET", "/describe")
        assert st == 401 and out["error"]["code"] == 401
        st, _ = _call(addr, "GET", "/describe", headers={"Api-Key": "wrong"})
        assert st == 401
        st, _ = _call(addr, "GET", "/describe", headers={"Api-Key": "s3cret"})
        assert st == 200
        st, _ = _call(addr, "GET", "/describe", headers={"Authorization": "Bearer s3cret"})
        assert st == 200
        st, _ = _call(addr, "POST", "/vectors/upsert", {"vectors": [{"id": "a", "values": _unit(0)}]})
        assert st == 401


def test_safe_bind_defaults():
    assert is_loopback_host("127.0.0.1")
    assert is_loopback_host("::1")
    assert is_loopback_host("localhost")
    assert not is_loopback_host("0.0.0.0")
    with tempfile.TemporaryDirectory() as td:
        client = VectorClient(td, DIM)
        with pytest.raises(ValueError, match="API key"):
            create_server(client, host="0.0.0.0", port=0)
        with pytest.raises(ValueError):
            create_server(client, port=0, api_key="")
        srv = create_server(client, port=0)
        try:
            assert srv.server_address[0] == "127.0.0.1"
        finally:
            srv.server_close()


def test_openapi_document():
    spec = openapi_spec()
    assert spec["openapi"].startswith("3.")
    for path in ("/vectors/upsert", "/query", "/vectors/fetch", "/vectors/delete", "/describe"):
        assert path in spec["paths"]
    with _server() as addr:
        st, out = _call(addr, "GET", "/openapi.json")
        assert st == 200 and out["paths"].keys() == spec["paths"].keys()


def test_cli_print_openapi_and_required_args(capsys):
    from logosdb.http_server import main

    assert main(["--print-openapi"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert "/query" in doc["paths"]
    with pytest.raises(SystemExit):
        main([])


def test_cli_refuses_public_bind_without_key(tmp_path, monkeypatch, capsys):
    from logosdb.http_server import API_KEY_ENV, main

    monkeypatch.delenv(API_KEY_ENV, raising=False)
    rc = main(["--root", str(tmp_path), "--dim", "4", "--host", "0.0.0.0", "--port", "0"])
    assert rc == 2
    assert "API key" in capsys.readouterr().err
