import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, mkdirSync, readFileSync, symlinkSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { initWorkspace, Workspace, resolveInside, resolveRoot, lockWorkspace, validateManifest, embedderFromGate, loadGate } from '../dist/index.js';
import { tmp, rm, fakeModel } from './helpers.mjs';

test('init writes a manifest with runtime, Hub repo, revision and sha256; open verifies it', async () => {
  const src = tmp('src');
  const d = tmp('ws');
  try {
    const spec = fakeModel(src);
    const r = await initWorkspace(join(d, 'w'), { embedder: spec, modelsFrom: src });
    const m = JSON.parse(readFileSync(join(r.root, 'manifest.json'), 'utf8'));
    assert.equal(m.runtime, 'onnx');
    assert.equal(m.embedder.hub_repo, spec.hub_repo);
    assert.equal(m.embedder.revision, spec.revision);
    assert.deepEqual(m.embedder.files.map((f) => f.sha256), spec.files.map((f) => f.sha256));
    assert.equal(Object.keys(m.stores).length, 6);
    assert.equal(m.distance, 'cosine');
    await assert.rejects(initWorkspace(join(d, 'w'), { embedder: spec, modelsFrom: src }), /already initialized/);
    const ws = await Workspace.open(join(d, 'w'));
    assert.equal(ws.manifest.embedder.key, 'tiny');
    await ws.close();
  } finally {
    rm(src);
    rm(d);
  }
});

test('init refuses a source file whose sha256 differs from the pin', async () => {
  const src = tmp('src');
  const d = tmp('ws');
  try {
    const spec = fakeModel(src);
    writeFileSync(join(src, spec.hub_repo, 'tokenizer.json'), '{"tampered":true}');
    await assert.rejects(initWorkspace(join(d, 'w'), { embedder: spec, modelsFrom: src }), /sha256 mismatch/);
    assert.equal(existsSync(join(d, 'w', 'manifest.json')), false);
  } finally {
    rm(src);
    rm(d);
  }
});

test('open fails on a model sha256 mismatch', async () => {
  const src = tmp('src');
  const d = tmp('ws');
  try {
    const spec = fakeModel(src);
    const { root } = await initWorkspace(join(d, 'w'), { embedder: spec, modelsFrom: src });
    writeFileSync(join(root, 'models', spec.hub_repo, 'onnx/model_quantized.onnx'), 'swapped');
    await assert.rejects(Workspace.open(root), /sha256 mismatch/);
    // The failed open released the lock.
    lockWorkspace(root).release();
  } finally {
    rm(src);
    rm(d);
  }
});

test('the Node open path rejects runtime "breadbowl"', async () => {
  const src = tmp('src');
  const d = tmp('ws');
  try {
    const spec = fakeModel(src);
    const { root } = await initWorkspace(join(d, 'w'), { embedder: spec, modelsFrom: src });
    const p = join(root, 'manifest.json');
    const m = JSON.parse(readFileSync(p, 'utf8'));
    m.runtime = 'breadbowl';
    writeFileSync(p, JSON.stringify(m));
    await assert.rejects(Workspace.open(root), /breadbowl.*not supported by the Node package/);
    assert.throws(() => validateManifest(m), /not supported by the Node package/);
    assert.throws(() => embedderFromGate(loadGate(), 'breadbowl'), /Python only/);
  } finally {
    rm(src);
    rm(d);
  }
});

test('workspace lock: a second open is refused until the first closes', async () => {
  const src = tmp('src');
  const d = tmp('ws');
  try {
    const spec = fakeModel(src);
    const { root } = await initWorkspace(join(d, 'w'), { embedder: spec, modelsFrom: src });
    const a = await Workspace.open(root);
    await assert.rejects(Workspace.open(root), /locked by another process/);
    await a.close();
    const b = await Workspace.open(root);
    await b.close();
  } finally {
    rm(src);
    rm(d);
  }
});

test('realpath jail: rejects .., absolute paths and symlinks that escape', () => {
  const d = tmp('jail');
  const outside = tmp('outside');
  try {
    const root = resolveRoot(join(d, 'w'), true);
    assert.equal(resolveInside(root, 'stores/passages'), join(root, 'stores', 'passages'));
    assert.throws(() => resolveInside(root, '../x'), /escapes/);
    assert.throws(() => resolveInside(root, '/etc/passwd'), /escapes/);
    symlinkSync(outside, join(root, 'stores'));
    assert.throws(() => resolveInside(root, 'stores/passages'), /symlink escapes/);
    mkdirSync(join(root, 'inner'));
    symlinkSync(join(root, 'inner'), join(root, 'alias'));
    assert.equal(resolveInside(root, 'alias/x'), join(root, 'alias', 'x'));
  } finally {
    rm(d);
    rm(outside);
  }
});

test('stores: upsert by key, replace in place, search, delete, keymap persists', async () => {
  const src = tmp('src');
  const d = tmp('ws');
  try {
    const spec = fakeModel(src, { dim: 4 });
    const { root } = await initWorkspace(join(d, 'w'), { embedder: spec, modelsFrom: src });
    let ws = await Workspace.open(root);
    const s = ws.store('passages');
    assert.throws(() => ws.store('nope'), /unknown store/);
    const id = s.upsert([1, 0, 0, 0], { v: 1, key: 'a', text: 'alpha' });
    s.upsert([0, 1, 0, 0], { v: 1, key: 'b', text: 'beta' });
    assert.equal(s.upsert([0, 0, 1, 0], { v: 1, key: 'a', text: 'alpha2' }), id);
    assert.equal(s.db.count(), 2);
    const hit = s.search([0, 0, 1, 0], 1)[0];
    assert.equal(hit.envelope.key, 'a');
    assert.equal(hit.envelope.text, 'alpha2');
    assert.throws(() => s.upsert([1, 1, 0, 0], { v: 1, key: 'big', text: 'x'.repeat(9000) }), /cap is 8192/);
    await ws.close();
    ws = await Workspace.open(root);
    const s2 = ws.store('passages');
    assert.equal(s2.getByKey('b').envelope.text, 'beta');
    assert.equal(s2.deleteByKey('b'), true);
    assert.equal(s2.getByKey('b'), undefined);
    await ws.close();
  } finally {
    rm(src);
    rm(d);
  }
});

test('the shipped model gate makes MiniLM the default ONNX embedder', () => {
  const g = loadGate();
  assert.equal(g.decision.default_embedder, 'all-MiniLM-L6-v2');
  const spec = embedderFromGate(g);
  assert.equal(spec.hub_repo, 'Xenova/all-MiniLM-L6-v2');
  assert.match(spec.revision, /^[0-9a-f]{40}$/);
  assert.ok(spec.files.some((f) => f.path === 'onnx/model_quantized.onnx' && /^[0-9a-f]{64}$/.test(f.sha256)));
});
