#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export LOGOSDB_PY_VERSION="${LOGOSDB_PY_VERSION:-1.10.0}"
export LOGOSDB_NODE_VERSION="${LOGOSDB_NODE_VERSION:-1.10.0}"
export LOGOSDB_MCP_VERSION="${LOGOSDB_MCP_VERSION:-1.4.11}"
export RUN_MINILM="${RUN_MINILM:-0}"
exec python3 "$ROOT/scripts/check_readme_snippets.py"