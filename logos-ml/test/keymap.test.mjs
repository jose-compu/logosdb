import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { createRequire } from 'node:module';
import { Keymap, encodeEnvelope } from '../dist/index.js';
import { tmp, rm } from './helpers.mjs';

const { DB, DIST_COSINE } = createRequire(import.meta.url)('logosdb');

test('saves durably (no temp files left) and reloads', () => {
  const d = tmp('km');
  try {
    const p = join(d, 'keymap.passages.json');
    const km = Keymap.load(p, 'passages');
    km.set('a', 0);
    km.set('b', 3);
    km.save();
    assert.deepEqual(readdirSync(d), ['keymap.passages.json']);
    const back = Keymap.load(p, 'passages');
    assert.equal(back.get('b'), 3);
    assert.equal(back.highWater, 4);
    assert.throws(() => Keymap.load(p, 'topics'), /not a logos-ml keymap/);
    assert.throws(() => Keymap.load(join(d, 'x.json'), '../evil'), /invalid store name/);
  } finally {
    rm(d);
  }
});

test('high-water scan recovers rows written after the last save', () => {
  const d = tmp('kmscan');
  try {
    const db = new DB(join(d, 'db'), { dim: 3, distance: DIST_COSINE });
    const p = join(d, 'keymap.passages.json');
    const km = Keymap.load(p, 'passages');
    const id0 = db.put([1, 0, 0], encodeEnvelope({ v: 1, key: 'k0' }));
    km.set('k0', id0);
    km.save();
    // Simulate a crash: two rows land in the DB, the keymap is not saved.
    db.put([0, 1, 0], encodeEnvelope({ v: 1, key: 'k1' }));
    db.put([0, 0, 1], 'not an envelope');
    const again = Keymap.load(p, 'passages');
    assert.equal(again.get('k1'), undefined);
    assert.equal(again.scan(db), 2);
    assert.equal(again.get('k1'), 1);
    assert.equal(again.highWater, 3);
    again.save();
    assert.equal(JSON.parse(readFileSync(p, 'utf8')).high_water, 3);
    db.close();
  } finally {
    rm(d);
  }
});

test('rejects a corrupted keymap', () => {
  const d = tmp('kmbad');
  try {
    const p = join(d, 'keymap.passages.json');
    writeFileSync(p, JSON.stringify({ format: 'logos-ml-keymap', version: 1, store: 'passages', high_water: -1, keys: {} }));
    assert.throws(() => Keymap.load(p, 'passages'), /high_water/);
  } finally {
    rm(d);
  }
});
