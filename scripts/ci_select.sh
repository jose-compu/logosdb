#!/usr/bin/env bash
# Classify changed paths for CI and local hooks.
# Input: newline-separated paths on stdin, or FILES as a JSON array (GitHub path filter).
# Output: KEY=0|1 lines for full, native, python, fuzz, format, sanitize,
#         npm_logosdb, npm_mcp, version, plugin.

set -euo pipefail

read_paths() {
    if [[ -n "${FILES:-}" ]]; then
        python3 -c 'import json, os, sys; [print(p) for p in json.loads(os.environ["FILES"])]'
        return
    fi
    cat
}

path_matches_full() {
    local p="$1"
    case "$p" in
        src/* | include/* | third_party/* | nodejs/deps/core/*) return 0 ;;
        CMakeLists.txt) return 0 ;;
        *.cmake) return 0 ;;
        pyproject.toml | package-lock.json) return 0 ;;
        .github/workflows/* | scripts/ci_select.sh | .githooks/*) return 0 ;;
        tests/lsan.supp | tests/ubsan.supp) return 0 ;;
    esac
    return 1
}

is_cxx() {
    case "$1" in
        *.cpp | *.h | *.hpp) return 0 ;;
    esac
    return 1
}

path_native() {
    local p="$1"
    if [[ "$p" == tests/* ]] && is_cxx "$p"; then
        return 0
    fi
    if [[ "$p" == tools/fuzz_*.cpp ]]; then
        return 1
    fi
    if [[ "$p" == tools/* ]]; then
        return 0
    fi
    return 1
}

path_python() {
    local p="$1"
    case "$p" in
        python/* | tests/python/* | examples/*) return 0 ;;
    esac
    return 1
}

path_fuzz() {
    case "$1" in
        tools/fuzz_*.cpp | tools/fuzz-corpus/*) return 0 ;;
    esac
    return 1
}

path_format() {
    local p="$1"
    is_cxx "$p" || return 1
    case "$p" in
        src/* | include/* | tests/* | tools/*) return 0 ;;
    esac
    return 1
}

path_sanitize() {
    local p="$1"
    case "$p" in
        python/src/*) return 0 ;;
        tests/python/test_search_primitives.py | tests/python/test_capacity.py) return 0 ;;
    esac
  if [[ "$p" == tests/* ]] && is_cxx "$p"; then
    return 0
  fi
    return 1
}

path_npm_logosdb() {
    local p="$1"
    [[ "$p" == nodejs/* && "$p" != nodejs/deps/core/* ]]
}

path_npm_mcp() {
    [[ "$1" == mcp/* ]]
}

path_version() {
    local p="$1"
    case "$p" in
        pyproject.toml | CMakeLists.txt | include/logosdb/logosdb.h | nodejs/package.json | nodejs/deps/core/include/logosdb/logosdb.h | mcp/package.json | mcp/server.json | package-lock.json | SECURITY.md)
            return 0
            ;;
    esac
    return 1
}

path_plugin() {
    local p="$1"
    [[ "$p" == plugins/codex-semantic-memory/* || "$p" == mcp/package.json ]]
}

full=0
native=0
python=0
fuzz=0
format=0
sanitize=0
npm_logosdb=0
npm_mcp=0
version=0
plugin=0

while IFS= read -r p || [[ -n "${p:-}" ]]; do
    [[ -z "$p" ]] && continue
    if path_matches_full "$p"; then
        full=1
        break
    fi
    path_native "$p" && native=1
    path_python "$p" && python=1
    path_fuzz "$p" && fuzz=1
    path_format "$p" && format=1
    path_sanitize "$p" && sanitize=1
    path_npm_logosdb "$p" && npm_logosdb=1
    path_npm_mcp "$p" && npm_mcp=1
    path_version "$p" && version=1
    path_plugin "$p" && plugin=1
done < <(read_paths)

if [[ "$full" -eq 1 ]]; then
    native=1
    python=1
    fuzz=1
    format=1
    sanitize=1
    npm_logosdb=1
    npm_mcp=1
    version=1
    plugin=1
fi

printf 'full=%s\n' "$full"
printf 'native=%s\n' "$native"
printf 'python=%s\n' "$python"
printf 'fuzz=%s\n' "$fuzz"
printf 'format=%s\n' "$format"
printf 'sanitize=%s\n' "$sanitize"
printf 'npm_logosdb=%s\n' "$npm_logosdb"
printf 'npm_mcp=%s\n' "$npm_mcp"
printf 'version=%s\n' "$version"
printf 'plugin=%s\n' "$plugin"