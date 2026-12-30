import test from 'node:test';
import assert from 'node:assert/strict';
import { encodeEnvelope, decodeEnvelope, ENVELOPE_HARD_MAX_BYTES } from '../dist/index.js';

test('round-trips a valid envelope', () => {
  const env = { v: 1, key: 'doc:1', text: 'hello', label: 'a', y: 0.5, tags: ['x'], meta: { n: 1, ok: true, s: 'z', none: null } };
  assert.deepEqual({ ...decodeEnvelope(encodeEnvelope(env)), meta: { ...decodeEnvelope(encodeEnvelope(env)).meta } }, env);
});

test('enforces the 8 KiB default cap and the 64 KiB hard cap', () => {
  const big = { v: 1, key: 'k', text: 'x'.repeat(9000) };
  assert.throws(() => encodeEnvelope(big), /cap is 8192/);
  assert.ok(encodeEnvelope(big, { maxBytes: 16384 }).length > 9000);
  assert.throws(() => encodeEnvelope(big, { maxBytes: ENVELOPE_HARD_MAX_BYTES + 1 }), /hard cap/);
  assert.throws(() => decodeEnvelope(JSON.stringify(big)), /cap is 8192/);
});

test('rejects unknown fields, nested meta, bad versions and prototype keys', () => {
  assert.throws(() => decodeEnvelope('{"v":1,"key":"k","extra":1}'), /unknown envelope field/);
  assert.throws(() => decodeEnvelope('{"v":2,"key":"k"}'), /version/);
  assert.throws(() => decodeEnvelope('{"v":1,"key":"k","meta":{"a":{"b":1}}}'), /meta.a/);
  assert.throws(() => decodeEnvelope('{"v":1,"key":"k","meta":{"__proto__":1}}'), /forbidden meta key/);
  assert.throws(() => decodeEnvelope('{"v":1,"key":""}'), /key/);
  assert.throws(() => decodeEnvelope('[1]'), /object/);
  assert.throws(() => decodeEnvelope('{"v":1,"key":"k","y":"1"}'), /finite/);
  assert.throws(() => decodeEnvelope('not json'));
});
