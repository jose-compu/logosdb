import { describe, it } from 'node:test';
import assert from 'node:assert/strict';

import { MAX_EF_SEARCH, parseEfSearch } from './search-limits.js';

describe('parseEfSearch', () => {
  it('returns undefined when omitted', () => {
    assert.equal(parseEfSearch(undefined), undefined);
    assert.equal(parseEfSearch(null), undefined);
  });

  it('accepts integers in range', () => {
    assert.equal(parseEfSearch(1), 1);
    assert.equal(parseEfSearch(200), 200);
    assert.equal(parseEfSearch(MAX_EF_SEARCH), MAX_EF_SEARCH);
    assert.equal(parseEfSearch(32.9), 32);
  });

  it('rejects out-of-range and non-numeric values', () => {
    assert.throws(() => parseEfSearch(0), /1 to/);
    assert.throws(() => parseEfSearch(MAX_EF_SEARCH + 1), /1 to/);
    assert.throws(() => parseEfSearch(NaN), /finite number/);
    assert.throws(() => parseEfSearch('64' as unknown as number), /finite number/);
  });
});