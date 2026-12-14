'use strict';

const assert = require('assert');
const fs = require('fs');
const os = require('os');
const path = require('path');
const { DB, compact } = require('../lib');

function unitVectors(n, dim, seed = 0) {
  const out = [];
  let state = seed;
  for (let row = 0; row < n; row++) {
    const v = new Array(dim);
    let sum = 0;
    for (let d = 0; d < dim; d++) {
      state = (state * 9301 + 49297) % 233280;
      const x = (state / 233280) * 2 - 1;
      v[d] = x;
      sum += x * x;
    }
    const norm = Math.sqrt(sum);
    out.push(v.map((x) => x / norm));
  }
  return out;
}

function main() {
  const td = fs.mkdtempSync(path.join(os.tmpdir(), 'logosdb-guide-'));
  const dim = 4;
  const db = new DB(td, { dim, maxElements: 4, maxCapacity: 8 });
  const vecs = unitVectors(5, dim, 0);
  const flat = vecs.flat();
  const ids = db.putBatch(flat, 5);
  assert.strictEqual(db.indexCapacity(), 8);

  const hitsDeny = db.search(vecs[0], { k: 3, deny: [ids[0]] });
  for (const h of hitsDeny) {
    assert.notStrictEqual(h.id, ids[0]);
  }

  const allowed = db.search(vecs[0], {
    k: 2,
    allow: ids.slice(0, 2),
    minScore: 0.0,
  });
  assert.ok(allowed.length > 0);
  for (const h of allowed) {
    assert.ok(ids.slice(0, 2).includes(h.id));
  }

  const batch = db.searchBatch([vecs[0]], 4, { minScore: 2.0 });
  assert.strictEqual(batch.ids.length, 1);
  assert.strictEqual(batch.ids[0].length, 4);
  assert.ok(batch.ids[0].some((id) => id === null));
  assert.ok(batch.scores[0].some((s) => Number.isNaN(s)));

  const before = db.count();
  db.update(ids[1], vecs[1], 'replaced');
  assert.strictEqual(db.countLive(), 5);
  assert.strictEqual(db.count(), before + 1);

  const dst = td + '-compact';
  fs.mkdirSync(dst);
  compact(td, dst);
  const db2 = new DB(dst, { dim, maxElements: 4, maxCapacity: 8 });
  assert.strictEqual(db2.count(), 5);
  assert.strictEqual(db2.countLive(), 5);
}

main();