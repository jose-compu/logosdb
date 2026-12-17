'use strict';

const TAGS_PREFIX = '\n[tags:';
const TAGS_SUFFIX = ']';
const MAX_TAG_KEYS = 32;
const MAX_TAG_KEY_LEN = 64;
const MAX_TAG_VAL_LEN = 256;
const RESERVED = new Set(['_id', '_ref']);

function stripTags(text) {
  const idx = text.lastIndexOf(TAGS_PREFIX);
  if (idx === -1) return text;
  return text.slice(0, idx);
}

function parseTags(text) {
  if (!text) return null;
  const idx = text.lastIndexOf(TAGS_PREFIX);
  if (idx === -1) return null;
  const payload = text.slice(idx + TAGS_PREFIX.length);
  if (!payload.endsWith(TAGS_SUFFIX)) return null;
  try {
    const parsed = JSON.parse(payload.slice(0, -TAGS_SUFFIX.length));
    if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) return parsed;
  } catch {
    return null;
  }
  return null;
}

function validateTags(raw) {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
    throw new Error('"tags" must be a plain object');
  }
  const keys = Object.keys(raw);
  if (keys.length > MAX_TAG_KEYS) {
    throw new Error(`"tags" must not exceed ${MAX_TAG_KEYS} keys`);
  }
  const result = {};
  for (const k of keys) {
    if (RESERVED.has(k)) {
      throw new Error(`Reserved tag key "${k}" is not allowed in caller metadata`);
    }
    if (k.length > MAX_TAG_KEY_LEN) {
      throw new Error(`Tag key "${k.slice(0, 20)}…" exceeds ${MAX_TAG_KEY_LEN} chars`);
    }
    const v = raw[k];
    if (v === null || typeof v === 'boolean' || typeof v === 'number') {
      result[k] = v;
    } else if (typeof v === 'string') {
      if (v.length > MAX_TAG_VAL_LEN) {
        throw new Error(`Tag value for key "${k}" exceeds ${MAX_TAG_VAL_LEN} chars`);
      }
      result[k] = v;
    } else {
      throw new Error(`Tag value for key "${k}" must be a string, number, boolean, or null`);
    }
  }
  return result;
}

function serializeTags(text, tags) {
  const base = stripTags(text);
  const keys = Object.keys(tags).sort();
  const sorted = {};
  for (const k of keys) sorted[k] = tags[k];
  return `${base}${TAGS_PREFIX}${JSON.stringify(sorted)}${TAGS_SUFFIX}`;
}

function compare(a, b) {
  if (typeof a === 'number' && typeof b === 'number') return a - b;
  const sa = String(a ?? '');
  const sb = String(b ?? '');
  if (sa < sb) return -1;
  if (sa > sb) return 1;
  return 0;
}

function evalScalar(tagVal, pred) {
  if (Object.prototype.hasOwnProperty.call(pred, '$exists')) {
    return !!pred.$exists === tagVal !== undefined;
  }
  if (tagVal === undefined) {
    if (Object.prototype.hasOwnProperty.call(pred, '$nin')) {
      return Array.isArray(pred.$nin) && !pred.$nin.includes(null);
    }
    return false;
  }
  if (Object.prototype.hasOwnProperty.call(pred, '$eq')) return tagVal === pred.$eq;
  if (Object.prototype.hasOwnProperty.call(pred, '$ne')) return tagVal !== pred.$ne;
  if (Object.prototype.hasOwnProperty.call(pred, '$in')) {
    return Array.isArray(pred.$in) && pred.$in.includes(tagVal);
  }
  if (Object.prototype.hasOwnProperty.call(pred, '$nin')) {
    return Array.isArray(pred.$nin) && !pred.$nin.includes(tagVal);
  }
  if (tagVal == null) return false;
  if (pred.$gt !== undefined && compare(tagVal, pred.$gt) <= 0) return false;
  if (pred.$gte !== undefined && compare(tagVal, pred.$gte) < 0) return false;
  if (pred.$lt !== undefined && compare(tagVal, pred.$lt) >= 0) return false;
  if (pred.$lte !== undefined && compare(tagVal, pred.$lte) > 0) return false;
  return true;
}

function matchesFilter(tags, filter) {
  const t = tags || {};
  for (const [key, predOrVal] of Object.entries(filter)) {
    const tagVal = Object.prototype.hasOwnProperty.call(t, key) ? t[key] : undefined;
    if (predOrVal !== null && typeof predOrVal === 'object' && !Array.isArray(predOrVal)) {
      if (!evalScalar(tagVal, predOrVal)) return false;
    } else if (tagVal !== predOrVal) {
      return false;
    }
  }
  return true;
}

module.exports = {
  stripTags,
  parseTags,
  validateTags,
  serializeTags,
  matchesFilter,
};