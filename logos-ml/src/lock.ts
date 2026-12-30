import { createRequire } from 'node:module';
import { join } from 'node:path';

const require = createRequire(import.meta.url);

export interface WorkspaceLock {
  readonly path: string;
  readonly held: boolean;
  release(): void;
}

/** Non-blocking exclusive flock (LockFileEx on Windows) on <root>/workspace.lock. */
export function lockWorkspace(root: string): WorkspaceLock {
  const logosdb = require('logosdb') as { lockFile?: (p: string) => WorkspaceLock };
  if (typeof logosdb.lockFile !== 'function') {
    throw new Error('logos-ml needs logosdb >= 1.16.0 (lockFile)');
  }
  const p = join(root, 'workspace.lock');
  try {
    return logosdb.lockFile(p);
  } catch (e) {
    const msg = e instanceof Error ? e.message : String(e);
    if (/locked by another holder/.test(msg)) {
      throw new Error(`workspace is locked by another process or handle: ${root}`);
    }
    throw e;
  }
}
