import { createHash } from 'node:crypto';
import { mkdtempSync, mkdirSync, writeFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

export function tmp(prefix) {
  return mkdtempSync(join(tmpdir(), 'logos-ml-' + prefix + '-'));
}

export function rm(p) {
  rmSync(p, { recursive: true, force: true });
}

const sha = (b) => createHash('sha256').update(b).digest('hex');

/** A fake model source dir plus a matching spec (no real ONNX: for manifest, jail and lock tests). */
export function fakeModel(dir, { dim = 4, repo = 'test-org/tiny-model' } = {}) {
  const files = { 'onnx/model_quantized.onnx': 'not-really-onnx', 'tokenizer.json': '{}', 'config.json': '{}' };
  const out = [];
  for (const [p, body] of Object.entries(files)) {
    const full = join(dir, repo, p);
    mkdirSync(join(full, '..'), { recursive: true });
    writeFileSync(full, body);
    out.push({ path: p, sha256: sha(body), bytes: Buffer.byteLength(body) });
  }
  return {
    key: 'tiny',
    hub_repo: repo,
    revision: 'a'.repeat(40),
    dim,
    dtype: 'q8',
    pooling: 'mean',
    normalize: true,
    max_tokens: 256,
    batch_size: 32,
    query_prefix: '',
    passage_prefix: '',
    files: out,
  };
}
