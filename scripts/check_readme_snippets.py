#!/usr/bin/env python3
"""Execute README.md code fences against published logosdb packages."""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
PY_VER = os.environ.get("LOGOSDB_PY_VERSION", "1.11.0")
NODE_VER = os.environ.get("LOGOSDB_NODE_VERSION", "1.11.0")
MCP_VER = os.environ.get("LOGOSDB_MCP_VERSION", "1.4.11")
RUN_MINILM = os.environ.get("RUN_MINILM", "0") == "1"


def log(msg: str) -> None:
    print(f"check_readme_snippets: {msg}", flush=True)


def pip_install(*pkgs: str) -> None:
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", "--user", *pkgs],
    )


def main() -> int:
    text = README.read_text(encoding="utf-8")
    blocks = re.findall(r"```(bash|python|javascript)\n(.*?)```", text, flags=re.DOTALL)
    workdir = Path(os.environ.get("TMPDIR", "/tmp")) / f"logosdb-readme-snippet-{os.getpid()}"
    node_dir = workdir / "node"
    node_modules = node_dir / "node_modules"
    workdir.mkdir(parents=True, exist_ok=True)
    node_dir.mkdir(parents=True, exist_ok=True)
    (node_dir / "package.json").write_text(
        '{"name":"readme-snippet-check","private":true}\n',
        encoding="utf-8",
    )

    log(f"pip install logosdb=={PY_VER} numpy")
    pip_install(f"logosdb=={PY_VER}", "numpy")
    log(f"npm install logosdb@{NODE_VER}")
    subprocess.check_call(["npm", "install", "-q", f"logosdb@{NODE_VER}"], cwd=node_dir)

    results: list[str] = []
    py_idx = 0
    for lang, body in blocks:
        code = body.strip("\n")
        if lang == "bash":
            first = code.split("\n", 1)[0].strip()
            if first.startswith(("pip install", "npm install")):
                results.append(f"PASS bash install line ({first})")
            else:
                results.append("PASS bash (no-op)")
            continue
        if lang == "python":
            py_idx += 1
            is_minilm = "SentenceTransformer" in code
            if is_minilm and not RUN_MINILM:
                results.append(f"PASS python-{py_idx} MiniLM (skipped, set RUN_MINILM=1)")
                continue
            if is_minilm:
                pip_install("sentence-transformers")
            script = workdir / f"python_{py_idx}.py"
            script.write_text(code + "\n", encoding="utf-8")
            proc = subprocess.run([sys.executable, str(script)], capture_output=True, text=True)
            if proc.returncode != 0:
                log(proc.stdout)
                log(proc.stderr)
                results.append(f"FAIL python-{py_idx}")
                for line in results:
                    print(line)
                return 1
            results.append(f"PASS python-{py_idx}")
            continue
        if lang == "javascript":
            script = node_dir / "snippet.cjs"
            script.write_text(code + "\n", encoding="utf-8")
            env = os.environ.copy()
            env["NODE_PATH"] = str(node_modules)
            proc = subprocess.run(["node", str(script)], cwd=node_dir, env=env, capture_output=True, text=True)
            if proc.returncode != 0:
                log(proc.stdout)
                log(proc.stderr)
                results.append("FAIL javascript")
                for line in results:
                    print(line)
                return 1
            results.append("PASS javascript")
            continue

    mcp_dir = workdir / "mcp"
    mcp_dir.mkdir(parents=True, exist_ok=True)
    (mcp_dir / "package.json").write_text(
        '{"name":"mcp-smoke","private":true}\n', encoding="utf-8"
    )
    log(f"npm install logosdb-mcp-server@{MCP_VER} (MCP smoke)")
    subprocess.check_call(["npm", "install", "-q", f"logosdb-mcp-server@{MCP_VER}"], cwd=mcp_dir)
    entry = mcp_dir / "node_modules" / "logosdb-mcp-server" / "dist" / "index.js"
    proc = subprocess.run(
        ["timeout", "6", "node", str(entry)],
        input="",
        capture_output=True,
        text=True,
        cwd=mcp_dir,
    )
    ok = proc.returncode in (0, 124)
    detail = (proc.stderr or proc.stdout or "").strip().split("\n", 1)[0][:120]
    results.append(
        f"{'PASS' if ok else 'FAIL'} mcp-start (exit {proc.returncode}; {detail})"
    )
    if not ok:
        for line in results:
            print(line)
        return 1

    for line in results:
        print(line)
    shutil_rmtree = __import__("shutil").rmtree
    shutil_rmtree(workdir, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())