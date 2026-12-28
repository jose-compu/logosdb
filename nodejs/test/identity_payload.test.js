'use strict';

const assert = require('assert');
const fs = require('fs');
const os = require('os');
const path = require('path');
const { DB, DIST_COSINE } = require('..');

function tmpDir(prefix) {
  return fs.mkdtempSync(path.join(os.tmpdir(), 'logosdb-' + prefix + '-'));
}

describe('v1.14.0 core identity and payload (#170, #143, #171)', function () {
  it('replace overwrites in place without consuming maxElements (#170)', function () {
    const dir = tmpDir('replace');
    try {
      const db = new DB(dir, { dim: 4, maxElements: 2, maxCapacity: 2, distance: DIST_COSINE });
      const id0 = db.put([1, 0, 0, 0], 'r0', '2026-01-01T00:00:00Z');
      const id1 = db.put([0, 1, 0, 0], 'r1', '2026-01-01T00:00:01Z');
      assert.strictEqual(id0, 0);
      assert.strictEqual(id1, 1);

      db.replace(1, [0, 0, 1, 0], 'r1-replaced', '2026-01-02T00:00:00Z');
      assert.strictEqual(db.count(), 2);
      assert.strictEqual(db.countLive(), 2);
      assert.strictEqual(db.indexCapacity(), 2);
      const row = db.get(1);
      assert.strictEqual(row.text, 'r1-replaced');
      assert.strictEqual(row.embedding[2], 1);

      assert.throws(() => db.replace(99, [1, 0, 0, 0]));
      db.close();
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  });

  it('upsertByKey / getByKey / deleteByKey with slot reuse and reopen (#143)', function () {
    const dir = tmpDir('keys');
    try {
      let db = new DB(dir, { dim: 4, distance: DIST_COSINE });
      const id0 = db.upsertByKey('user:42', [1, 0, 0, 0], 'first', '2026-01-01T00:00:00Z');
      const id0b = db.upsertByKey('user:42', [0, 1, 0, 0], 'second', '2026-01-02T00:00:00Z');
      assert.strictEqual(id0b, id0);
      assert.strictEqual(db.count(), 1);
      assert.strictEqual(db.getIdByKey('user:42'), id0);
      assert.strictEqual(db.getIdByKey('missing'), null);
      assert.strictEqual(db.getByKey('user:42').text, 'second');
      db.close();

      db = new DB(dir, { dim: 4, distance: DIST_COSINE });
      assert.strictEqual(db.getByKey('user:42').text, 'second');
      db.deleteByKey('user:42');
      assert.strictEqual(db.getIdByKey('user:42'), null);
      db.close();
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  });

  it('setPayload / getPayload / searchPayload with BigInt tagBits (#171)', function () {
    const dir = tmpDir('payload');
    try {
      let db = new DB(dir, { dim: 4, distance: DIST_COSINE });
      db.put([1, 0, 0, 0], 'a');
      db.put([0.99, 0.1, 0, 0], 'b');
      db.put([0.98, 0, 0.2, 0], 'c');

      assert.strictEqual(db.getPayload(0), null);
      assert.deepStrictEqual(db.searchPayload([1, 0, 0, 0], { topK: 3, label: 5 }), []);

      const highBit = 1n << 40n;
      db.setPayload(0, { label: 5, y: 1.5, tagBits: highBit | 1n });
      db.setPayload(1, { label: 6, y: 2.5, tagBits: 2n });
      db.setPayload(2, { label: 5, y: 3.5, tagBits: highBit | 2n });

      const p0 = db.getPayload(0);
      assert.strictEqual(p0.label, 5);
      assert.strictEqual(p0.tagBits, highBit | 1n);

      const hits = db.searchPayload([1, 0, 0, 0], { topK: 3, label: 5, tagBitsAll: highBit });
      assert.strictEqual(hits.length, 2);
      assert.deepStrictEqual(hits.map((h) => h.id).sort(), [0, 2]);
      db.close();

      db = new DB(dir, { dim: 4, distance: DIST_COSINE });
      const hits2 = db.searchPayload([1, 0, 0, 0], { topK: 3, tagBitsAll: highBit | 2n });
      assert.deepStrictEqual(hits2.map((h) => h.id), [2]);
      db.close();
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  });
});
