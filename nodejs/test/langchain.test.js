'use strict';

const assert = require('assert');
const fs = require('fs');
const os = require('os');
const path = require('path');

describe('logosdb/langchain', function () {
  let LogosDBVectorStore;
  let pkg;

  before(function () {
    try {
      ({ LogosDBVectorStore } = require('../lib/langchain'));
      pkg = require('../package.json');
    } catch (err) {
      if (
        String(err.message).includes('@langchain/core') ||
        String(err.message).includes('Cannot find module')
      ) {
        this.skip();
      }
      throw err;
    }
  });

  it('keeps @langchain/core optional in package.json', function () {
    assert.strictEqual(pkg.peerDependenciesMeta['@langchain/core'].optional, true);
    assert.ok(!pkg.dependencies || !pkg.dependencies['@langchain/core']);
  });

  class FakeEmbeddings {
    async embedDocuments(texts) {
      return texts.map((t, i) => {
        const v = new Array(8).fill(0);
        v[i % 8] = 1;
        return v;
      });
    }
    async embedQuery(text) {
      const v = new Array(8).fill(0);
      v[0] = 1;
      return v;
    }
  }

  it('addDocuments, search, delete, metadata', async function () {
    const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'ldb-lc-'));
    try {
      const emb = new FakeEmbeddings();
      const store = new LogosDBVectorStore(emb, { path: tmp, dim: 8 });
      const ids = await store.addDocuments([
        { pageContent: 'hello', metadata: { source: 'docs' } },
      ]);
      assert.strictEqual(ids.length, 1);
      const hits = await store.similaritySearch('hello', 1);
      assert.strictEqual(hits[0].pageContent, 'hello');
      assert.strictEqual(hits[0].metadata.source, 'docs');
      const scored = await store.similaritySearchWithScore('hello', 1);
      assert.ok(scored[0][1] >= 0);
      await store.delete({ ids });
      assert.strictEqual(store.db.countLive(), 0);
    } finally {
      fs.rmSync(tmp, { recursive: true, force: true });
    }
  });
});