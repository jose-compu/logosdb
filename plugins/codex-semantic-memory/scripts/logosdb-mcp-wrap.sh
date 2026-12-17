#!/usr/bin/env bash
# Launch logosdb-mcp-server 1.4.9+ with LOGOSDB_PATH and LOGOSDB_INDEX_ROOT.
#
# LOGOS_MEMORY_MODE (default: global)
#   global   — database at ${CODEX_HOME:-~/.codex}/.logosdb
#   project  — database at <project>/.logosdb
#
# Codex starts plugin MCP servers with the plugin folder as cwd and passes only
# variables listed in .mcp.json env_vars. The project directory is not known at
# launch. It arrives on every tool call in _meta["x-codex-turn-metadata"]
# .workspaces, which logosdb-mcp-server >= 1.4.9 accepts as an index root when
# LOGOSDB_TRUST_CLIENT_WORKSPACES=1.
#
# When the wrapper is started from inside a project (direct [mcp_servers]
# registration with the project as cwd), LOGOSDB_INDEX_ROOT is the git root of
# the cwd, or the cwd when there is no git root. Set LOGOSDB_INDEX_ROOT to
# override either case.

set -euo pipefail

PIN="1.4.13"

export LOGOSDB_TRUST_CLIENT_WORKSPACES="${LOGOSDB_TRUST_CLIENT_WORKSPACES:-1}"

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
plugin_dir="$(cd "${script_dir}/.." && pwd -P)"
here="$(pwd -P)"

# True when the cwd is the plugin folder itself (how Codex launches plugins).
launched_from_plugin=0
case "${here}/" in
  "${plugin_dir}/"*) launched_from_plugin=1 ;;
esac

if [ -z "${LOGOSDB_INDEX_ROOT:-}" ] && [ "$launched_from_plugin" = "0" ]; then
  if git rev-parse --show-toplevel >/dev/null 2>&1; then
    LOGOSDB_INDEX_ROOT="$(git rev-parse --show-toplevel)"
  else
    LOGOSDB_INDEX_ROOT="${here}"
  fi
  export LOGOSDB_INDEX_ROOT
fi

if [ -z "${LOGOSDB_PATH:-}" ]; then
  MODE="${LOGOS_MEMORY_MODE:-global}"
  if [ "$MODE" = "project" ] && [ -n "${LOGOSDB_INDEX_ROOT:-}" ]; then
    export LOGOSDB_PATH="${LOGOSDB_INDEX_ROOT}/.logosdb"
  else
    if [ "$MODE" = "project" ]; then
      echo "[logosdb-wrap] LOGOS_MEMORY_MODE=project needs LOGOSDB_INDEX_ROOT or LOGOSDB_PATH under Codex; using the global store" >&2
    fi
    export LOGOSDB_PATH="${CODEX_HOME:-${HOME}/.codex}/.logosdb"
  fi
fi

version_at_least() {
  # $1 = have, $2 = need. sort -V puts the older version first.
  [ "$(printf '%s\n%s\n' "$2" "$1" | sort -V | head -n 1)" = "$2" ]
}

if [ -n "${LOGOSDB_MCP_BIN:-}" ]; then
  exec "$LOGOSDB_MCP_BIN"
fi

if command -v logosdb-mcp-server >/dev/null 2>&1; then
  got="$(logosdb-mcp-server --version 2>/dev/null | head -n 1 | tr -d '[:space:]' || true)"
  if [ -n "$got" ] && version_at_least "$got" "$PIN"; then
    exec logosdb-mcp-server
  fi
fi

exec npx --yes "logosdb-mcp-server@${PIN}"
