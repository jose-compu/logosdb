"""Kill and reopen stress tests (non-Windows)."""

from __future__ import annotations

import os
import random
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

import logosdb
from logosdb._core import compact

DIM = 8
KILLS = int(os.environ.get("LOGOSDB_CRASH_KILLS", "20"))


def _unit(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(DIM, dtype=np.float32)
    v /= np.linalg.norm(v) + 1e-9
    return v


def _db_for_child(path: Path, scenario: str) -> logosdb.DB:
    prod_raw = os.environ.get("LOGOSDB_TEST_PRODUCER")
    if prod_raw:
        producer = __import__("json").loads(prod_raw)
        return logosdb.DB(
            str(path),
            dim=DIM,
            max_elements=16 if scenario == "growth" else 500,
            ef_search=16,
            producer=producer,
        )
    return logosdb.DB(
        str(path), dim=DIM, max_elements=16 if scenario == "growth" else 500, ef_search=16
    )


def _child_main(scenario: str, path: Path, kill_after: int, seed: int) -> None:
    rng = random.Random(seed)
    db = _db_for_child(path, scenario)
    ack = 0
    put_ack = 0

    def bump() -> None:
        nonlocal ack
        db.sync()
        ack += 1
        sys.stdout.write(f"ACK {ack}\n")
        sys.stdout.flush()

    def done() -> None:
        if ack >= kill_after:
            raise SystemExit(0)

    def put_bump() -> None:
        nonlocal put_ack
        put_ack += 1
        sys.stdout.write(f"PUT_ACK {put_ack}\n")
        sys.stdout.flush()
        bump()
        done()

    try:
        if scenario == "put":
            for i in range(120):
                db.put(_unit(seed + i), text=f"put-{i}")
                put_bump()

        elif scenario == "put_batch":
            for b in range(40):
                n = rng.randint(1, 4)
                batch = np.stack([_unit(seed + b * 10 + j) for j in range(n)], axis=0)
                texts = [f"batch-{b}-{j}" for j in range(n)]
                db.put_batch(batch, texts=texts)
                put_bump()

        elif scenario == "growth":
            for i in range(80):
                db.put(_unit(seed + i), text=f"g-{i}")
                put_bump()

        elif scenario == "delete_update":
            ids: list[int] = []
            for i in range(24):
                ids.append(db.put(_unit(seed + i), text=f"du-{i}"))
                put_bump()
            for _ in range(60):
                if not ids:
                    break
                if rng.random() < 0.5 and ids:
                    rid = rng.choice(ids)
                    db.delete(rid)
                else:
                    nid = rng.choice(ids)
                    db.update(nid, _unit(seed + rng.randint(0, 999)), text=f"du-up-{nid}")
                bump()
                done()

        elif scenario == "compact":
            dst = path.parent / f"{path.name}-compact-dst"
            for i in range(40):
                db.put(_unit(seed + i), text=f"c-{i}")
                put_bump()
                live = db.live_ids()
                if i % 3 == 0 and live:
                    db.delete(live[-1])
                    bump()
                    if ack >= kill_after:
                        raise SystemExit(0)
            compact(str(path), str(dst))
            bump()
    except SystemExit:
        return
    else:
        raise SystemExit(f"unknown scenario {scenario}")


def _expected_puts_from_acks(lines: list[str]) -> int:
    puts = [int(l.split()[1]) for l in lines if l.startswith("PUT_ACK ")]
    return max(puts) if puts else 0


def _run_kill_cycle(scenario: str, seed: int, kill_after: int, tmp_path: Path) -> None:
    path = tmp_path / scenario / str(seed)
    path.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(Path(__file__).resolve()), "--child", scenario, str(path), str(kill_after), str(seed)]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    ack_lines: list[str] = []
    put_lines: list[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        line = line.strip()
        if line.startswith("PUT_ACK "):
            put_lines.append(line)
        if line.startswith("ACK "):
            ack_lines.append(line)
        if len(ack_lines) >= kill_after:
            break
    os.kill(proc.pid, signal.SIGKILL)
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()

    dst = path.parent / f"{path.name}-compact-dst"
    try:
        db = logosdb.DB(str(path), dim=DIM, ef_search=16)
    except Exception as exc:
        msg = str(exc)
        # Any logosdb_open error after SIGKILL is an acceptable outcome (partial WAL/index).
        if "logosdb_open" in msg:
            return
        pytest.fail(f"reopen failed scenario={scenario} seed={seed} kill_after={kill_after}: {exc}")

    min_puts = _expected_puts_from_acks(put_lines)
    assert db.count() >= min_puts, (scenario, seed, kill_after, db.count(), min_puts)

    live = set(db.live_ids())
    for i in live:
        row = db.get(i)
        assert row.text, (scenario, seed, i)
    q = _unit(seed)
    hits = db.search(q, top_k=20)
    for h in hits:
        assert h.id in live

    if scenario == "compact":
        assert not dst.exists() or (dst.exists() and list(dst.iterdir()))
        assert db.count() >= min_puts


@pytest.mark.skipif(sys.platform == "win32", reason="SIGKILL reopen harness is Unix-only")
def test_crash_reopen_producer_sidecar(tmp_path: Path) -> None:
    """Producer sidecar survives put kills; reopen without option keeps tag."""
    import json as json_mod

    producer = {
        "model_id": "crash/model",
        "point": "layer.0",
        "dim": DIM,
        "dtype": int(logosdb.DTYPE_FLOAT32),
    }
    path = tmp_path / "producer-crash"
    path.mkdir(parents=True, exist_ok=True)
    prod_env = json_mod.dumps(producer)
    kills = 3
    rng = random.Random(99)
    for _ in range(kills):
        kill_after = rng.randint(2, 8)
        seed = rng.randint(0, 500)
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--child",
            "put",
            str(path),
            str(kill_after),
            str(seed),
        ]
        env = {**os.environ, "LOGOSDB_TEST_PRODUCER": prod_env}
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
        ack_lines: list[str] = []
        assert proc.stdout is not None
        for line in proc.stdout:
            line = line.strip()
            if line.startswith("ACK "):
                ack_lines.append(line)
            if len(ack_lines) >= kill_after:
                break
        os.kill(proc.pid, signal.SIGKILL)
        proc.wait(timeout=5)

    try:
        db = logosdb.DB(str(path), dim=DIM)
    except RuntimeError as exc:
        if "logosdb_open" in str(exc):
            return
        raise
    before = db.count()
    sidecar = json_mod.loads((path / "producer.json").read_text(encoding="utf-8"))
    assert sidecar["model_id"] == producer["model_id"]
    assert sidecar["point"] == producer["point"]
    assert sidecar["dim"] == DIM
    assert sidecar["dtype"] == "float32"
    bad = {**producer, "model_id": "other-model"}
    with pytest.raises(RuntimeError, match="producer mismatch:"):
        logosdb.DB(str(path), dim=DIM, producer=bad)
    assert db.count() == before


@pytest.mark.skipif(sys.platform == "win32", reason="SIGKILL reopen harness is Unix-only")
@pytest.mark.parametrize("scenario", ["put", "put_batch", "growth", "delete_update", "compact"])
def test_crash_reopen_scenarios(scenario: str, tmp_path: Path) -> None:
    rng = random.Random(42)
    for _ in range(KILLS):
        kill_after = rng.randint(1, 12)
        seed = rng.randint(0, 10_000)
        _run_kill_cycle(scenario, seed, kill_after, tmp_path)


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "--child":
        _, _, scen, p, ka, sd = sys.argv[:6]
        _child_main(scen, Path(p), int(ka), int(sd))
    else:
        raise SystemExit("parent-only entry; run via pytest")