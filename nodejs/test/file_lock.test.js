'use strict';

const assert = require('assert');
const fs = require('fs');
const os = require('os');
const path = require('path');
const { lockFile } = require('..');

describe('lockFile (exclusive advisory file lock)', function () {
  let dir;
  beforeEach(function () {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'logosdb-lock-'));
  });
  afterEach(function () {
    fs.rmSync(dir, { recursive: true, force: true });
  });

  it('creates the file, refuses a second holder, and allows relock after release', function () {
    const p = path.join(dir, 'workspace.lock');
    const a = lockFile(p);
    assert.strictEqual(a.held, true);
    assert.strictEqual(a.path, p);
    assert.ok(fs.existsSync(p));
    assert.throws(() => lockFile(p), /locked by another holder/);
    a.release();
    assert.strictEqual(a.held, false);
    a.release();
    const b = lockFile(p);
    assert.strictEqual(b.held, true);
    b.release();
  });

  it('rejects a bad path argument', function () {
    assert.throws(() => lockFile(''), TypeError);
    assert.throws(() => lockFile(42), TypeError);
    assert.throws(() => lockFile(path.join(dir, 'missing-dir', 'x.lock')), /open/);
  });
});
