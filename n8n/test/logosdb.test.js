'use strict';

const assert = require('assert');
const fs = require('fs');
const os = require('os');
const path = require('path');
const { test, before, after, beforeEach, afterEach } = require('node:test');
const logosdb = require('logosdb');

const opened = [];
const OriginalDB = logosdb.DB;
logosdb.DB = class extends OriginalDB {
  constructor(...args) {
    super(...args);
    opened.push(this);
  }
};

const { LogosDb } = require('../dist');
const node = new LogosDb();
const originalFetch = global.fetch;
let dir;
let calls;
let provider;

before(() => {
  global.fetch = async (_url, options) => {
    const body = JSON.parse(options.body);
    calls.push(body);
    if (body.input[0] === 'fail') {
      return new Response('embedding unavailable', { status: 500 });
    }
    const data = body.input.map((text, index) => ({
      index,
      embedding: text.startsWith('y') ? [0, 1, 0] : text.startsWith('z') ? [0, 0, 1] : [1, 0, 0],
    }));
    return new Response(JSON.stringify({ data }), {
      status: 200,
      headers: { 'Content-Type': 'application/json' },
    });
  };
});

after(() => {
  global.fetch = originalFetch;
  logosdb.DB = OriginalDB;
});

beforeEach(() => {
  dir = fs.mkdtempSync(path.join(os.tmpdir(), 'n8n-logosdb-'));
  calls = [];
  provider = 'openai';
});

afterEach(() => {
  while (opened.length) opened.pop().close();
  fs.rmSync(dir, { recursive: true, force: true });
});

function defaults(operation) {
  const params = { operation };
  for (const prop of node.description.properties) {
    const show = prop.displayOptions && prop.displayOptions.show;
    if (show && show.operation && !show.operation.includes(operation)) continue;
    if (!(prop.name in params)) {
      params[prop.name] = structuredClone(prop.default);
    }
  }
  params.dim = 3;
  return params;
}

async function run(operation, params = {}, continueOnFail = false) {
  return runMany(operation, [params], continueOnFail);
}

async function runMany(operation, list, continueOnFail = false) {
  const context = {
    getInputData: () => list.map(() => ({ json: {} })),
    getCredentials: async () => ({
      dbPath: path.join(dir, 'db'),
      embeddingProvider: provider,
      openAiApiKey: 'test',
      voyageApiKey: 'test',
    }),
    getNodeParameter: (name, index, fallback) => {
      const params = { ...defaults(operation), ...list[index] };
      if (name in params) return params[name];
      if (arguments.length >= 3) return fallback;
      throw new Error('Missing parameter: ' + name);
    },
    getNode: () => ({ name: 'LogosDB', type: 'n8n-nodes-logosdb.logosDb', typeVersion: 1 }),
    continueOnFail: () => continueOnFail,
  };
  const [result] = await node.execute.call(context);
  // Every output must be serializable as n8n JSON.
  JSON.stringify(result);
  return result.map((item) => item.json);
}

async function one(operation, params) {
  const result = await run(operation, params);
  assert.strictEqual(result.length, 1);
  return result[0];
}

test('insert, search, delete and info keep their existing behavior', async () => {
  const a = await one('insert', { text: 'x first' });
  const b = await one('insert', { text: 'y second' });
  assert.deepStrictEqual(a, { id: 0, text: 'x first', dim: 3 });
  const found = await one('search', { query: 'x query', topK: 1 });
  assert.strictEqual(found.results[0].id, a.id);
  assert.strictEqual(found.results[0].text, 'x first');
  assert.deepStrictEqual(await one('delete', { rowId: b.id }), { deleted: true, id: b.id });
  const info = await one('info');
  assert.strictEqual(info.count, 2);
  assert.strictEqual(info.countLive, 1);
});

test('replace updates text, vector and timestamp without changing the row ID', async () => {
  const { id } = await one('insert', { text: 'x original' });
  const replaced = await one('replace', {
    rowId: id,
    text: 'y replaced',
    timestamp: '2026-01-02T00:00:00Z',
  });
  assert.deepStrictEqual(replaced, { id, text: 'y replaced', dim: 3 });
  const row = opened[0].get(id);
  assert.strictEqual(row.text, 'y replaced');
  assert.strictEqual(row.timestamp, '2026-01-02T00:00:00Z');
  assert.deepStrictEqual(Array.from(row.embedding), [0, 1, 0]);
  assert.strictEqual((await one('info')).count, 1);

  await assert.rejects(run('replace', { rowId: 99, text: 'x missing' }));
  await assert.rejects(run('replace', { rowId: -1, text: 'x invalid' }), /rowId/);
  await assert.rejects(run('replace', { rowId: 0.5, text: 'x invalid' }), /rowId/);
  await assert.rejects(run('replace', { rowId: id, text: '' }), /text/);
  await one('delete', { rowId: id });
  await assert.rejects(run('replace', { rowId: id, text: 'x deleted' }));
});

test('external keys support upsert, lookup and deletion across multiple items', async () => {
  const inserted = await runMany('upsertByKey', [
    { externalKey: 'doc:1', text: 'x first', timestamp: '2026-01-01T00:00:00Z' },
    { externalKey: 'doc:2', text: 'y second' },
  ]);
  assert.strictEqual(inserted.length, 2);
  assert.notStrictEqual(inserted[0].id, inserted[1].id);

  const updated = await one('upsertByKey', {
    externalKey: 'doc:1',
    text: 'z updated',
    timestamp: '2026-01-03T00:00:00Z',
  });
  assert.strictEqual(updated.id, inserted[0].id);

  provider = 'none';
  calls = [];
  assert.deepStrictEqual(await one('getByKey', { externalKey: 'doc:1' }), {
    found: true,
    id: inserted[0].id,
    key: 'doc:1',
    text: 'z updated',
    timestamp: '2026-01-03T00:00:00Z',
    embedding: [0, 0, 1],
  });
  assert.deepStrictEqual(await one('getByKey', { externalKey: 'missing' }), {
    found: false,
    key: 'missing',
  });
  assert.deepStrictEqual(await one('deleteByKey', { externalKey: 'doc:1' }), {
    deleted: true,
    id: inserted[0].id,
    key: 'doc:1',
  });
  assert.deepStrictEqual(await one('deleteByKey', { externalKey: 'doc:1' }), {
    deleted: false,
    key: 'doc:1',
  });
  assert.strictEqual((await one('info')).countLive, 1);
  assert.strictEqual(calls.length, 0);
});

test('invalid external keys fail before requesting embeddings', async () => {
  for (const externalKey of [
    '',
    'a'.repeat(1025),
    'é'.repeat(513),
    'a' + String.fromCharCode(0) + 'b',
  ]) {
    await assert.rejects(run('upsertByKey', { externalKey, text: 'x' }), /externalKey/);
  }
  assert.strictEqual(calls.length, 0);
  const boundary = await one('upsertByKey', { externalKey: 'a'.repeat(1024), text: 'x' });
  assert.strictEqual(boundary.id, 0);
});

test('payloads preserve 64-bit tags and filter searches', async () => {
  const a = await one('upsertByKey', { externalKey: 'a', text: 'x a' });
  const b = await one('insert', { text: 'x b' });
  const c = await one('insert', { text: 'x c' });
  assert.deepStrictEqual(await one('getPayload', { rowId: a.id }), { id: a.id, payload: null });

  const high = (1n << 40n).toString();
  const saved = await one('setPayload', {
    payloadTarget: 'key',
    externalKey: 'a',
    payloadLabel: 0,
    payloadY: 1.5,
    payloadTagBits: '0x10000000001',
    payloadFlags: 2,
  });
  assert.deepStrictEqual(saved, {
    id: a.id,
    key: 'a',
    payload: { label: 0, y: 1.5, tagBits: ((1n << 40n) | 1n).toString(), flags: 3 },
  });
  await one('setPayload', { rowId: b.id, payloadLabel: 5, payloadTagBits: '2' });
  await one('setPayload', {
    rowId: c.id,
    payloadLabel: 5,
    payloadTagBits: '18446744073709551615',
  });

  assert.strictEqual(
    (await one('getPayload', { rowId: c.id })).payload.tagBits,
    '18446744073709551615',
  );

  const ids = async (payloadFilters) => {
    const result = await one('search', { query: 'x query', topK: 10, payloadFilters });
    return result.results.map((hit) => hit.id).sort((l, r) => l - r);
  };
  assert.deepStrictEqual(await ids({ label: 0 }), [a.id]);
  assert.deepStrictEqual(await ids({ label: 5 }), [b.id, c.id]);
  assert.deepStrictEqual(await ids({ tagBitsAll: high }), [a.id, c.id]);
  assert.deepStrictEqual(await ids({ tagBitsAny: '1' }), [a.id, c.id]);
  assert.deepStrictEqual(await ids({ label: 5, tagBitsNone: high }), [b.id]);
  assert.deepStrictEqual(await ids({}), [a.id, b.id, c.id]);
});

test('invalid payload values are rejected', async () => {
  const { id } = await one('insert', { text: 'x' });
  for (const invalid of [
    { payloadLabel: -1 },
    { payloadLabel: 4294967296 },
    { payloadY: Infinity },
    { payloadTagBits: '-1' },
    { payloadTagBits: '18446744073709551616' },
    { payloadTagBits: 'abc' },
    { payloadFlags: 256 },
  ]) {
    await assert.rejects(run('setPayload', { rowId: id, ...invalid }));
  }
  assert.deepStrictEqual(await one('getPayload', { rowId: id }), { id, payload: null });
  await assert.rejects(
    run('getPayload', { payloadTarget: 'key', externalKey: 'missing' }),
    /External key not found/,
  );
  calls = [];
  await assert.rejects(
    run('search', { query: 'x', payloadFilters: { tagBitsAll: 'invalid' } }),
    /tagBitsAll/,
  );
  assert.strictEqual(calls.length, 0);
});

test('continue on fail reports errors and processes later items', async () => {
  const result = await runMany(
    'upsertByKey',
    [
      { externalKey: 'bad', text: 'fail' },
      { externalKey: 'good', text: 'x good' },
    ],
    true,
  );
  assert.match(result[0].error, /OpenAI embed error 500/);
  assert.strictEqual(result[1].key, 'good');

  provider = 'none';
  await assert.rejects(run('upsertByKey', { externalKey: 'none', text: 'x' }), /none/);
  provider = 'voyage';
  const voyage = await one('upsertByKey', { externalKey: 'voyage', text: 'y voyage' });
  assert.strictEqual(voyage.text, 'y voyage');
});

test('every declared operation is available and unknown operations fail', async () => {
  const operation = node.description.properties.find((prop) => prop.name === 'operation');
  assert.deepStrictEqual(
    operation.options.map((option) => option.value),
    [
      'insert',
      'search',
      'delete',
      'info',
      'replace',
      'upsertByKey',
      'getByKey',
      'deleteByKey',
      'setPayload',
      'getPayload',
    ],
  );
  await assert.rejects(run('unknown'), /Unknown operation/);
});
