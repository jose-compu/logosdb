// Real ONNX run. Needs network (or a warm workspace) and the optional peer
// @huggingface/transformers. Opt in with LOGOS_ML_E2E=1.
import test from 'node:test';
import assert from 'node:assert/strict';
import { join } from 'node:path';
import { initWorkspace, Workspace } from '../dist/index.js';
import { tmp, rm } from './helpers.mjs';

test('MiniLM: init, embed, store, search', { skip: process.env.LOGOS_ML_E2E !== '1' }, async () => {
  const d = tmp('e2e');
  try {
    const { root } = await initWorkspace(join(d, 'w'));
    const ws = await Workspace.open(root);
    const emb = await ws.embedder();
    const texts = ['The cat sat on the mat.', 'A feline rested on a rug.', 'Stock markets fell sharply today.'];
    const v = await emb.embed(texts);
    assert.equal(v.length, 3);
    assert.equal(v[0].length, 384);
    const dot = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);
    assert.ok(Math.abs(dot(v[0], v[0]) - 1) < 1e-4);
    assert.ok(dot(v[0], v[1]) > dot(v[0], v[2]));
    const s = ws.store('passages');
    texts.forEach((t, i) => s.upsert(v[i], { v: 1, key: 'p' + i, text: t }));
    const [q] = await emb.embed(['cat on a rug'], { kind: 'query' });
    assert.ok(['p0', 'p1'].includes(s.search(q, 1)[0].envelope.key));
    await ws.close();
  } finally {
    rm(d);
  }
});
