/**
 * Namespace registry — one LogosDB instance per namespace, all rooted at LOGOSDB_PATH.
 *
 * Native `logosdb` is loaded lazily so the MCP process can complete initialize + tools/list
 * even when prebuilds are missing (clear error on first tool call instead of "0 tools").
 */

import * as fs from 'fs';
import * as path from 'path';
import type { Row, SearchHit } from 'logosdb';

export type { Row, SearchHit };

export interface ProducerTag {
  modelId: string;
  point: string;
  dim: number;
  dtype: 'float32' | 'float16';
}

type LogosDBCtor = new (
  p: string,
  opts?: {
    dim?: number;
    maxElements?: number;
    distance?: number;
    dtype?: number;
    producer?: { modelId: string; point: string; dim?: number; dtype?: number };
  },
) => LogosDB;

let nativeCache: { DB: LogosDBCtor; DIST_COSINE: number } | null = null;
let nativeLoadError: Error | null = null;

function getNative(): { DB: LogosDBCtor; DIST_COSINE: number } {
  if (nativeLoadError) throw nativeLoadError;
  if (nativeCache) return nativeCache;
  try {
    // eslint-disable-next-line @typescript-eslint/no-require-imports
    const mod = require('logosdb') as { DB: LogosDBCtor; DIST_COSINE: number };
    nativeCache = { DB: mod.DB, DIST_COSINE: mod.DIST_COSINE };
    return nativeCache;
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    nativeLoadError = err instanceof Error ? err : new Error(msg);
    process.stderr.write(
      `[logosdb-mcp] Native dependency "logosdb" failed to load (${msg}). ` +
        'Install logosdb@^0.7.12 (N-API prebuilds for this OS/arch; from source needs C++17). See nodejs/README.md.\n',
    );
    throw nativeLoadError;
  }
}

interface LogosDB {
  put(embedding: number[], text?: string, timestamp?: string): number;
  putBatch(
    embeddings: number[],
    n: number,
    texts?: (string | null | undefined)[],
    timestamps?: (string | null | undefined)[],
  ): number[];
  /** Fetch a live row by id (logosdb ≥ 1.2.0). Throws if OOB or tombstoned. */
  get(id: number): Row;
  search(queryEmbedding: number[], topK?: number): SearchHit[];
  search(
    queryEmbedding: number[],
    options: {
      k?: number;
      allow?: number[];
      deny?: number[];
      minScore?: number;
      tsFrom?: string;
      tsTo?: string;
      efSearch?: number;
    },
  ): SearchHit[];
  searchBatch(
    queries: number[][],
    k: number,
    filter?: {
      allow?: number[];
      deny?: number[];
      minScore?: number;
      tsFrom?: string;
      tsTo?: string;
      efSearch?: number;
    },
  ): { ids: (number | null)[][]; scores: number[][] };
  /** Live embeddings for the given ids (logosdb ≥ 1.7.0). One vector per id. */
  getMany(ids: number[]): number[][];
  searchTsRange(
    queryEmbedding: number[],
    options?: { topK?: number; tsFrom?: string; tsTo?: string; candidateK?: number },
  ): SearchHit[];
  update(id: number, embedding: number[], text?: string, timestamp?: string): number;
  delete(id: number): void;
  count(): number;
  countLive(): number;
  dim(): number;
  stats(): {
    rows_total: number;
    rows_live: number;
    tombstones: number;
    index_elements: number;
    wal_pending: number;
    distance_metric: number;
    storage_dtype: number;
    put_success: number;
    put_failed: number;
    put_batch_success: number;
    put_batch_failed: number;
    search_success: number;
    search_failed: number;
    search_ts_success: number;
    search_ts_failed: number;
    delete_success: number;
    delete_failed: number;
    update_success: number;
    update_failed: number;
    sync_calls: number;
    ef_search: number;
    index_capacity: number;
    max_capacity: number;
    grow_events: number;
    last_grow_ms: number;
    tombstone_ratio: number;
    compact_hint: boolean;
  };
  producer(): {
    modelId: string;
    point: string;
    dim: number;
    dtype: number;
  } | null;
  checkProducer(producer: {
    modelId: string;
    point: string;
    dim?: number;
    dtype?: number;
  }): void;
  close(): void;
}

type OpenEntry = {
  db: LogosDB;
  dim: number;
  producer: ProducerTag | null;
};

function producerTagKey(tag: ProducerTag): string {
  return `${tag.modelId}|${tag.point}|${tag.dim}|${tag.dtype}`;
}

function mismatchMessage(expected: ProducerTag, got: ProducerTag): string {
  return (
    `producer mismatch: expected model_id="${expected.modelId}" point="${expected.point}" ` +
    `dim=${expected.dim} dtype=${expected.dtype}, got model_id="${got.modelId}" point="${got.point}" ` +
    `dim=${got.dim} dtype=${got.dtype}`
  );
}

function producerFromDb(db: LogosDB): ProducerTag | null {
  const p = db.producer();
  if (!p) return null;
  const dtype: ProducerTag['dtype'] = p.dtype === 1 ? 'float16' : 'float32';
  return { modelId: p.modelId, point: p.point, dim: p.dim, dtype };
}

function tagFromOpenOpts(dim: number, opts?: { producer?: ProducerTag; dtype?: number }): ProducerTag | null {
  if (!opts?.producer) return null;
  return {
    modelId: opts.producer.modelId,
    point: opts.producer.point,
    dim: opts.producer.dim,
    dtype: opts.producer.dtype,
  };
}

export class NamespaceStore {
  private readonly root: string;
  private readonly dbs = new Map<string, OpenEntry>();

  constructor(root: string) {
    this.root = root;
    fs.mkdirSync(root, { recursive: true });
  }

  private nsPath(namespace: string): string {
    // Sanitise: only allow alphanumeric, hyphen, underscore, dot
    if (!/^[a-zA-Z0-9_\-\.]+$/.test(namespace)) {
      throw new Error(`Invalid namespace: "${namespace}". Use [a-z A-Z 0-9 _ - .] only.`);
    }
    return path.join(this.root, namespace);
  }

  open(
    namespace: string,
    dim: number,
    opts?: { producer?: ProducerTag; dtype?: number },
  ): LogosDB {
    const wantProducer = tagFromOpenOpts(dim, opts);
    const existing = this.dbs.get(namespace);
    if (existing) {
      const diskProducer = producerFromDb(existing.db);
      const effective = wantProducer ?? diskProducer;
      if (effective) {
        if (existing.dim !== effective.dim) {
          throw new Error(
            `producer mismatch: expected dim=${effective.dim}, got dim=${existing.dim}`,
          );
        }
        if (
          existing.producer &&
          producerTagKey(existing.producer) !== producerTagKey(effective)
        ) {
          throw new Error(mismatchMessage(existing.producer, effective));
        }
        if (!existing.producer && diskProducer) {
          existing.producer = diskProducer;
        }
      }
      return existing.db;
    }

    const { DB, DIST_COSINE } = getNative();
    const p = this.nsPath(namespace);
    fs.mkdirSync(p, { recursive: true });

    const dbOpts: {
      dim: number;
      distance: number;
      dtype?: number;
      producer?: { modelId: string; point: string; dim: number; dtype: number };
    } = { dim, distance: DIST_COSINE };
    if (opts?.dtype !== undefined) dbOpts.dtype = opts.dtype;
    if (wantProducer) {
      dbOpts.producer = {
        modelId: wantProducer.modelId,
        point: wantProducer.point,
        dim: wantProducer.dim,
        dtype: wantProducer.dtype === 'float16' ? 1 : 0,
      };
    }
    const db = new DB(p, dbOpts);
    const loaded = producerFromDb(db);
    const entry: OpenEntry = {
      db,
      dim,
      producer: wantProducer ?? loaded,
    };
    if (entry.producer && loaded && producerTagKey(entry.producer) !== producerTagKey(loaded)) {
      throw new Error(mismatchMessage(entry.producer, loaded));
    }
    if (!entry.producer && loaded) entry.producer = loaded;
    this.dbs.set(namespace, entry);
    return db;
  }

  get(namespace: string): LogosDB {
    const entry = this.dbs.get(namespace);
    if (!entry) throw new Error(`Namespace "${namespace}" is not open. Index something first.`);
    return entry.db;
  }

  list(): string[] {
    try {
      return fs.readdirSync(this.root).filter((entry) => {
        const stat = fs.statSync(path.join(this.root, entry));
        return stat.isDirectory();
      });
    } catch {
      return [];
    }
  }

  /**
   * Return live vector count and dim for every currently-open namespace.
   * Namespaces that have never been opened return no entry — callers can
   * present them as "not yet accessed" without forcing a DB open.
   */
  openStatsSnapshot(): Record<string, { countLive: number; dim: number }> {
    const out: Record<string, { countLive: number; dim: number }> = {};
    for (const [ns, entry] of this.dbs.entries()) {
      out[ns] = { countLive: entry.db.countLive(), dim: entry.db.dim() };
    }
    return out;
  }

  closeAll(): void {
    for (const entry of this.dbs.values()) entry.db.close();
    this.dbs.clear();
  }
}
