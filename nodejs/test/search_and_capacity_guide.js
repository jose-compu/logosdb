'use strict';

const assert = require('assert');
const { spawnSync } = require('child_process');
const path = require('path');

describe('search_and_capacity guide', function () {
  this.timeout(30000);

  it('runs examples/search_and_capacity.js', () => {
    const script = path.join(__dirname, '..', 'examples', 'search_and_capacity.js');
    const r = spawnSync(process.execPath, [script], { encoding: 'utf8' });
    if (r.status !== 0) {
      assert.fail(r.stderr || r.stdout || `exit ${r.status}`);
    }
  });
});