# Local git hooks

Repo-tracked hooks live here so every contributor gets the same `pre-commit` autofix and `pre-push` tests without sharing `.git/hooks/`.

## Install (once per clone)

```bash
./.githooks/install.sh
```

That sets `core.hooksPath = .githooks` for **this clone only** (it never touches your global git config).

## `pre-commit`

Runs **`clang-format` 18.x** on staged `*.cpp` / `*.h` / `*.hpp` under `src/`, `include/`, `tests/`, `tools/`, **auto-fixes in place**, and **re-stages** any file it rewrote so the commit goes out already-formatted (matching CI: `.github/workflows/ci.yml`).

Then it runs `scripts/ci_select.sh` on staged paths. When version files changed, it runs `./scripts/check_versions.sh`. When plugin paths changed, it runs `validate-plugin.mjs`.

The hook prefers, in order:
1. `clang-format-18` on `$PATH`
2. `/opt/homebrew/opt/llvm@18/bin/clang-format` (macOS arm64, `brew install llvm@18`)
3. `/usr/local/opt/llvm@18/bin/clang-format` (macOS Intel)
4. Whatever `clang-format` is on `$PATH` (warns if it is not `18.x`)

## `pre-push`

Reads the commits you are pushing and runs the same `scripts/ci_select.sh` classifier as CI. Matching checks:

- `version` / `plugin`: same scripts as pre-commit
- `python`: `pytest` on changed `tests/python/` files, or the full `tests/python/` tree when `full=1` or a non-test Python path changed (skipped when `import logosdb` fails)
- `npm_logosdb` / `npm_mcp`: `npm test -w …` when `node_modules` exists
- `native`: `ctest --test-dir build -E stress` when `build/` exists
- `fuzz`, `sanitize`, `tidy`: CI and the daily schedule own these

A missing local build or install does not block the push. A test that runs and fails does.

## Skip hooks (rare)

```bash
LOGOSDB_SKIP_HOOK=1 git commit ...
LOGOSDB_SKIP_HOOK=1 git push ...
# or:
git commit --no-verify ...
git push --no-verify ...
```

Use sparingly — CI (`ci-ok`) still enforces the real gates on pull requests and pushes to `main`.

## Why not the global `~/.git/hooks/`?

`core.hooksPath` is a local config knob; it does not affect any other repo on your machine.