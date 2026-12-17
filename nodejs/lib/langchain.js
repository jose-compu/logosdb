'use strict';

const fs = require('fs');
const path = require('path');
const crypto = require('crypto');
const { DB, DIST_COSINE } = require('./index');
const { serializeTags, parseTags, stripTags, validateTags, matchesFilter } = require('./tags');

let VectorStore;
try {
  ({ VectorStore } = require('@langchain/core/vectorstores'));
} catch {
  throw new Error(
    'Optional peer dependency @langchain/core is required for logosdb/langchain. ' +
      'Install it with: npm install @langchain/core',
  );
}

const NS_RE = /^[a-zA-Z0-9_.-]+$/;

function hasVectors(dbPath) {
  const p = path.join(dbPath, 'vectors.bin');
  try {
    return fs.statSync(p).size > 0;
  } catch {
    return false;
  }
}

function openDb(dbPath, dim, modelId, useCosine) {
  const opts = { dim, distance: useCosine ? DIST_COSINE : 0 };
  if (modelId) {
    opts.producer = {
      modelId,
      point: 'embedding',
      dim,
      dtype: 0,
    };
    if (!hasVectors(dbPath)) {
      return new DB(dbPath, opts);
    }
    if (fs.existsSync(path.join(dbPath, 'producer.json'))) {
      return new DB(dbPath, opts);
    }
    return new DB(dbPath, { dim, distance: opts.distance });
  }
  return new DB(dbPath, opts);
}

function metadataFromRow(text, timestamp) {
  const tags = parseTags(text) || {};
  const meta = {};
  for (const [k, v] of Object.entries(tags)) {
    if (k === '_id' || k === '_ref') continue;
    meta[k] = v;
  }
  if (timestamp) meta.timestamp = timestamp;
  return meta;
}

class LogosDBVectorStore extends VectorStore {
  constructor(embeddings, { path: dbPath, dim, namespace = 'default', modelId = null, useCosine = true }) {
    super(embeddings, {});
    if (!NS_RE.test(namespace)) {
      throw new Error(`Invalid namespace: "${namespace}"`);
    }
    this.embeddings = embeddings;
    this.dim = dim;
    this.root = dbPath;
    this.namespace = namespace;
    this._nsPath = path.join(dbPath, namespace);
    fs.mkdirSync(this._nsPath, { recursive: true });
    this.db = openDb(this._nsPath, dim, modelId, useCosine);
    this._extToRow = new Map();
    this._rowToExt = new Map();
    this._mapBuilt = false;
  }

  _vectorstoreType() {
    return 'logosdb';
  }

  _ensureMap() {
    if (this._mapBuilt) return;
    for (const rowId of this.db.liveIds()) {
      const row = this.db.get(rowId);
      const tags = parseTags(row.text || '');
      if (tags && tags._id) {
        this._extToRow.set(String(tags._id), rowId);
        this._rowToExt.set(rowId, String(tags._id));
      }
    }
    this._mapBuilt = true;
  }

  _prepareStored(extId, text, metadata) {
    const meta = validateTags({ ...(metadata || {}) });
    const timestamp = meta.timestamp != null ? String(meta.timestamp) : '';
    delete meta.timestamp;
    const tags = { ...meta, _id: extId };
    const stored = serializeTags(text || '', tags);
    return { stored, timestamp };
  }

  async addVectors(vectors, documents) {
    this._ensureMap();
    const ids = [];
    for (let i = 0; i < documents.length; i++) {
      const doc = documents[i];
      const extId = doc.id || crypto.randomUUID();
      const { stored, timestamp } = this._prepareStored(
        extId,
        doc.pageContent,
        doc.metadata,
      );
      const vec = vectors[i];
      if (this._extToRow.has(extId)) {
        const rowId = this._extToRow.get(extId);
        const newId = this.db.update(rowId, vec, stored, timestamp);
        if (newId !== rowId) {
          this._rowToExt.delete(rowId);
          this._extToRow.set(extId, newId);
          this._rowToExt.set(newId, extId);
        }
      } else {
        const rowId = this.db.put(vec, stored, timestamp);
        this._extToRow.set(extId, rowId);
        this._rowToExt.set(rowId, extId);
      }
      ids.push(extId);
    }
    return ids;
  }

  async addDocuments(documents) {
    const vectors = await this.embeddings.embedDocuments(
      documents.map((d) => d.pageContent),
    );
    return this.addVectors(vectors, documents);
  }

  async similaritySearchVectorWithScore(query, k, filter) {
    this._ensureMap();
    let allow;
    if (filter && Object.keys(filter).length) {
      allow = [];
      for (const rowId of this.db.liveIds()) {
        const row = this.db.get(rowId);
        const tags = parseTags(row.text || '');
        if (matchesFilter(tags, filter)) allow.push(rowId);
      }
      if (!allow.length) return [];
    }
    const opts = { k };
    if (allow) opts.allow = allow;
    const hits = this.db.search(query, opts);
    return hits.map((h) => {
      const ext = this._rowToExt.get(h.id) || String(h.id);
      const meta = metadataFromRow(h.text || '', h.timestamp || '');
      return [
        { pageContent: stripTags(h.text || ''), metadata: meta, id: ext },
        h.score,
      ];
    });
  }

  async similaritySearch(query, k, filter) {
    const qvec = await this.embeddings.embedQuery(query);
    const pairs = await this.similaritySearchVectorWithScore(qvec, k, filter);
    return pairs.map(([doc]) => doc);
  }

  async similaritySearchWithScore(query, k, filter) {
    const qvec = await this.embeddings.embedQuery(query);
    return this.similaritySearchVectorWithScore(qvec, k, filter);
  }

  async delete({ ids }) {
    if (!ids || !ids.length) return;
    this._ensureMap();
    for (const extId of ids) {
      const rowId = this._extToRow.get(extId);
      if (rowId !== undefined) {
        this.db.delete(rowId);
        this._extToRow.delete(extId);
        this._rowToExt.delete(rowId);
      }
    }
  }
}

module.exports = { LogosDBVectorStore };