import { lstatSync, mkdirSync, realpathSync } from 'node:fs';
import { isAbsolute, join, relative, resolve, sep } from 'node:path';

/** Resolve the workspace root to its real path (creating it when asked). */
export function resolveRoot(dir: string, create = false): string {
  if (typeof dir !== 'string' || dir.length === 0) throw new TypeError('workspace path must be a non-empty string');
  const abs = resolve(dir);
  if (create) mkdirSync(abs, { recursive: true, mode: 0o700 });
  return realpathSync(abs);
}

function inside(root: string, p: string): boolean {
  const rel = relative(root, p);
  return rel === '' || (!rel.startsWith('..') && !isAbsolute(rel));
}

/**
 * Resolve a relative path inside the workspace. Rejects absolute paths, `..` segments,
 * and any existing component that is a symlink resolving outside the root.
 */
export function resolveInside(root: string, relPath: string): string {
  if (typeof relPath !== 'string' || relPath.length === 0) throw new TypeError('path must be a non-empty string');
  if (isAbsolute(relPath) || relPath.includes('\0')) throw new Error(`path escapes the workspace: ${relPath}`);
  const parts = relPath.split(/[\\/]+/).filter((s) => s.length > 0);
  if (parts.some((s) => s === '..' || s === '.')) throw new Error(`path escapes the workspace: ${relPath}`);
  let cur = root;
  for (const part of parts) {
    cur = join(cur, part);
    let st;
    try {
      st = lstatSync(cur);
    } catch {
      break; // the rest does not exist yet
    }
    if (st.isSymbolicLink()) {
      const real = realpathSync(cur);
      if (!inside(root, real)) throw new Error(`symlink escapes the workspace: ${relPath}`);
    }
  }
  const out = join(root, ...parts);
  if (!inside(root, out) || out === root + sep) throw new Error(`path escapes the workspace: ${relPath}`);
  return out;
}
