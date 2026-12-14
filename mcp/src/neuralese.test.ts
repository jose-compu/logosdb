import { describe, it, after } from 'node:test';
import assert from 'node:assert/strict';
import * as fs from 'node:fs';
import * as os from 'node:os';
import * as path from 'node:path';

import { NamespaceStore, type ProducerTag } from './store.js';
import { putVectors, queryVectors } from './neuralese.js';

const DIM = 8;
const PROD: ProducerTag = {
  modelId: 'org/model',
  point: 'layer.1',
  dim: DIM,
  dtype: 'float32',
};
const PROD_B: ProducerTag = {
  modelId: 'org/other',
  point: 'layer.1',
  dim: DIM,
  dtype: 'float32',
};

function unit(seed: number): number[] {
  const v = new Array(DIM).fill(0).map((_, i) => Math.sin(seed + i * 0.7));
  const n = Math.sqrt(v.reduce((s, x) => s + x * x, 0)) || 1;
  return v.map((x) => x / n);
}

describe('neuralese vectors', () => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'logosdb-neuralese-'));
  after(() => {
    fs.rmSync(root, { recursive: true, force: true });
  });

  it('putVectors without texts and query returns null text', () => {
    const store = new NamespaceStore(root);
    const ns = 'vec-only';
    const ids = putVectors(store, {
      namespace: ns,
      vectors: [unit(1), unit(2)],
      producer: PROD,
    });
    assert.equal(ids.length, 2);
    const hits = queryVectors(store, { namespace: ns, query: unit(1), producer: PROD, topK: 1 });
    assert.equal(hits[0]?.id, 0);
    assert.equal(hits[0]?.text, null);
  });

  it('two producers in one namespace throw', () => {
    const store = new NamespaceStore(root);
    const ns = 'two-prod';
    putVectors(store, { namespace: ns, vectors: [unit(3)], producer: PROD });
    assert.throws(
      () => putVectors(store, { namespace: ns, vectors: [unit(4)], producer: PROD_B }),
      /producer mismatch:/,
    );
  });
});