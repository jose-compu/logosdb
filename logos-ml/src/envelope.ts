/**
 * JSON envelopes stored in a LogosDB row's text field. The core never parses JSON;
 * the library parses it into one known schema, with a size cap.
 */

export const ENVELOPE_VERSION = 1;
export const ENVELOPE_DEFAULT_MAX_BYTES = 8 * 1024;
export const ENVELOPE_HARD_MAX_BYTES = 64 * 1024;

export type MetaValue = string | number | boolean | null;

export interface Envelope {
  v: 1;
  /** External key (also in the keymap). */
  key: string;
  /** Passage text, if stored. */
  text?: string;
  /** Class label (classifier). */
  label?: string;
  /** Numeric target (scoring). */
  y?: number;
  tags?: string[];
  /** Flat metadata. Nested objects are rejected. */
  meta?: Record<string, MetaValue>;
}

export interface EnvelopeOptions {
  /** Byte cap for one envelope (default 8 KiB, at most 64 KiB). */
  maxBytes?: number;
}

const ALLOWED = new Set(['v', 'key', 'text', 'label', 'y', 'tags', 'meta']);
const FORBIDDEN_KEYS = new Set(['__proto__', 'constructor', 'prototype']);
export const KEY_MAX_BYTES = 512;

function cap(opts?: EnvelopeOptions): number {
  const m = opts?.maxBytes ?? ENVELOPE_DEFAULT_MAX_BYTES;
  if (!Number.isInteger(m) || m <= 0) throw new RangeError('maxBytes must be a positive integer');
  if (m > ENVELOPE_HARD_MAX_BYTES) throw new RangeError(`maxBytes ${m} exceeds the hard cap ${ENVELOPE_HARD_MAX_BYTES}`);
  return m;
}

export function validateKey(key: unknown): string {
  if (typeof key !== 'string' || key.length === 0) throw new TypeError('envelope key must be a non-empty string');
  if (Buffer.byteLength(key, 'utf8') > KEY_MAX_BYTES) throw new RangeError(`envelope key exceeds ${KEY_MAX_BYTES} bytes`);
  if (/[\u0000-\u001f]/.test(key)) throw new TypeError('envelope key must not contain control characters');
  return key;
}

/** Validate an untrusted value into an Envelope. Unknown fields are rejected. */
export function validateEnvelope(x: unknown): Envelope {
  if (x === null || typeof x !== 'object' || Array.isArray(x)) throw new TypeError('envelope must be a JSON object');
  const o = x as Record<string, unknown>;
  for (const k of Object.keys(o)) {
    if (!ALLOWED.has(k)) throw new TypeError(`unknown envelope field: ${k}`);
  }
  if (o.v !== ENVELOPE_VERSION) throw new TypeError(`unsupported envelope version: ${String(o.v)}`);
  const env: Envelope = { v: 1, key: validateKey(o.key) };
  if (o.text !== undefined) {
    if (typeof o.text !== 'string') throw new TypeError('envelope text must be a string');
    env.text = o.text;
  }
  if (o.label !== undefined) {
    if (typeof o.label !== 'string') throw new TypeError('envelope label must be a string');
    env.label = o.label;
  }
  if (o.y !== undefined) {
    if (typeof o.y !== 'number' || !Number.isFinite(o.y)) throw new TypeError('envelope y must be a finite number');
    env.y = o.y;
  }
  if (o.tags !== undefined) {
    if (!Array.isArray(o.tags) || o.tags.some((t) => typeof t !== 'string')) {
      throw new TypeError('envelope tags must be an array of strings');
    }
    env.tags = [...(o.tags as string[])];
  }
  if (o.meta !== undefined) {
    if (o.meta === null || typeof o.meta !== 'object' || Array.isArray(o.meta)) {
      throw new TypeError('envelope meta must be a flat object');
    }
    const meta: Record<string, MetaValue> = Object.create(null);
    for (const [k, v] of Object.entries(o.meta as Record<string, unknown>)) {
      if (FORBIDDEN_KEYS.has(k)) throw new TypeError(`forbidden meta key: ${k}`);
      if (v !== null && typeof v !== 'string' && typeof v !== 'boolean' && !(typeof v === 'number' && Number.isFinite(v))) {
        throw new TypeError(`meta.${k} must be a string, finite number, boolean or null`);
      }
      meta[k] = v as MetaValue;
    }
    env.meta = meta;
  }
  return env;
}

/** Serialize an envelope, enforcing the schema and the byte cap. */
export function encodeEnvelope(env: Envelope, opts?: EnvelopeOptions): string {
  const max = cap(opts);
  const valid = validateEnvelope(env);
  const s = JSON.stringify(valid);
  const n = Buffer.byteLength(s, 'utf8');
  if (n > max) throw new RangeError(`envelope is ${n} bytes, cap is ${max}`);
  return s;
}

/** Parse an envelope from a row's text, checking the byte cap before JSON.parse. */
export function decodeEnvelope(text: string, opts?: EnvelopeOptions): Envelope {
  const max = cap(opts);
  if (typeof text !== 'string') throw new TypeError('envelope text must be a string');
  const n = Buffer.byteLength(text, 'utf8');
  if (n > max) throw new RangeError(`envelope is ${n} bytes, cap is ${max}`);
  return validateEnvelope(JSON.parse(text));
}
