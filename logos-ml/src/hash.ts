import { createHash } from 'node:crypto';
import { createReadStream } from 'node:fs';

export async function sha256File(path: string): Promise<string> {
  const h = createHash('sha256');
  for await (const chunk of createReadStream(path)) h.update(chunk as Buffer);
  return h.digest('hex');
}

/** Embedding cache key: sha256 of model_revision || text (design doc section 3.7). */
export function embeddingCacheKey(revision: string, text: string): string {
  return createHash('sha256').update(revision, 'utf8').update(text, 'utf8').digest('hex');
}
