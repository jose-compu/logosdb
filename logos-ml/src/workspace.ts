import { copyFileSync, existsSync, mkdirSync, readFileSync, renameSync, unlinkSync } from 'node:fs';
import { createRequire } from 'node:module';
import { dirname, join } from 'node:path';
import { randomBytes } from 'node:crypto';
import { writeFile as writeFileAsync } from 'node:fs/promises';
import { writeFileDurable } from './durable.js';
import { embedderFromGate, loadGate, GATE_PATH } from './gate.js';
import { sha256File } from './hash.js';
import { resolveInside, resolveRoot } from './jail.js';
import { Keymap, STORE_NAME_RE } from './keymap.js';
import { lockWorkspace, type WorkspaceLock } from './lock.js';
import {
  DEFAULT_STORES,
  MANIFEST_FILE,
  assertNodeRuntime,
  readManifest,
  validateManifest,
  type EmbedderSpec,
  type Manifest,
} from './manifest.js';
import { ENVELOPE_DEFAULT_MAX_BYTES, decodeEnvelope, encodeEnvelope, type Envelope } from './envelope.js';
import { OnnxEmbedder, verifyModelFiles } from './embedder.js';

const require = createRequire(import.meta.url);
const VERSION: string = JSON.parse(readFileSync(new URL('../package.json', import.meta.url), 'utf8')).version;
const HF = 'https://huggingface.co';

export interface InitOptions {
  /** Gated model key (default: the gate's default, all-MiniLM-L6-v2). */
  model?: string;
  /** Model gate JSON (default: the one shipped with the package). */
  gatePath?: string;
  /** Use an explicit spec instead of the gate (tests, air-gapped setups). */
  embedder?: EmbedderSpec;
  /** Copy model files from <dir>/<hub_repo>/<path> instead of downloading. Still sha256-checked. */
  modelsFrom?: string;
  /** Envelope cap in bytes (default 8 KiB, at most 64 KiB). */
  envelopeMaxBytes?: number;
}

export interface InitResult {
  root: string;
  manifest: Manifest;
  downloadSeconds: number;
}

async function fetchVerified(url: string, dest: string, sha256: string): Promise<void> {
  const res = await fetch(url, { redirect: 'follow' });
  if (!res.ok) throw new Error(`download failed (${res.status}): ${url}`);
  const tmp = dest + '.' + randomBytes(6).toString('hex') + '.part';
  await writeFileAsync(tmp, Buffer.from(await res.arrayBuffer()), { mode: 0o600 });
  const got = await sha256File(tmp);
  if (got !== sha256) {
    unlinkSync(tmp);
    throw new Error(`sha256 mismatch for ${url}: pinned ${sha256}, downloaded ${got}`);
  }
  renameSync(tmp, dest);
}

/** Create a workspace: realpath jail, lock, pinned model files (sha256-checked), manifest.json. */
export async function initWorkspace(dir: string, opts: InitOptions = {}): Promise<InitResult> {
  const root = resolveRoot(dir, true);
  const lock = lockWorkspace(root);
  try {
    const manifestPath = join(root, MANIFEST_FILE);
    if (existsSync(manifestPath)) throw new Error(`workspace already initialized: ${root}`);
    const gate = opts.embedder ? null : loadGate(opts.gatePath ?? GATE_PATH);
    const spec = opts.embedder ?? embedderFromGate(gate!, opts.model);
    const modelsDir = resolveInside(root, 'models');
    const t0 = performance.now();
    for (const file of spec.files) {
      const dest = resolveInside(root, join('models', spec.hub_repo, file.path));
      mkdirSync(dirname(dest), { recursive: true, mode: 0o700 });
      if (existsSync(dest) && (await sha256File(dest)) === file.sha256) continue;
      if (opts.modelsFrom) {
        const src = join(opts.modelsFrom, spec.hub_repo, file.path);
        const tmp = dest + '.' + randomBytes(6).toString('hex') + '.part';
        copyFileSync(src, tmp);
        const got = await sha256File(tmp);
        if (got !== file.sha256) {
          unlinkSync(tmp);
          throw new Error(`sha256 mismatch for ${src}: pinned ${file.sha256}, file ${got}`);
        }
        renameSync(tmp, dest);
      } else {
        const url = `${HF}/${spec.hub_repo}/resolve/${spec.revision}/${file.path}`;
        await fetchVerified(url, dest, file.sha256);
      }
    }
    const downloadSeconds = (performance.now() - t0) / 1000;
    await verifyModelFiles(modelsDir, spec);
    const stores: Record<string, { dim: number }> = {};
    for (const s of DEFAULT_STORES) stores[s] = { dim: spec.dim };
    const manifest: Manifest = validateManifest({
      format: 'logos-ml-workspace',
      version: 1,
      logos_ml: VERSION,
      created_at: new Date().toISOString(),
      runtime: 'onnx',
      distance: 'cosine',
      embedder: spec,
      stores,
      limits: { envelope_max_bytes: opts.envelopeMaxBytes ?? ENVELOPE_DEFAULT_MAX_BYTES },
      ...(gate
        ? {
            gate: {
              source: 'bench/model-gate.json',
              generated_at: gate.generated_at,
              default_embedder: gate.decision.default_embedder,
              reranker: gate.decision.reranker,
            },
          }
        : {}),
    });
    writeFileDurable(manifestPath, JSON.stringify(manifest, null, 2) + '\n');
    return { root, manifest, downloadSeconds };
  } finally {
    lock.release();
  }
}

type LogosDB = {
  dim(): number;
  count(): number;
  put(v: Float32Array | number[], text?: string, ts?: string): number;
  get(id: number): { id: number; text: string | null; embedding: Float32Array | number[] };
  replace(id: number, v: Float32Array | number[], text?: string, ts?: string): void;
  delete(id: number): void;
  search(v: Float32Array | number[], k?: number): { id: number; score: number; text: string | null }[];
  sync(): void;
  close(): void;
};

/** One LogosDB store in the workspace plus its JSON keymap. */
export class Store {
  readonly name: string;
  readonly db: LogosDB;
  readonly keymap: Keymap;
  private readonly cap: number;

  constructor(name: string, db: LogosDB, keymap: Keymap, cap: number) {
    this.name = name;
    this.db = db;
    this.keymap = keymap;
    this.cap = cap;
  }

  /** Insert or replace the row for env.key. Returns the row id. */
  upsert(vector: Float32Array | number[], env: Envelope, timestamp?: string): number {
    const text = encodeEnvelope(env, { maxBytes: this.cap });
    const prev = this.keymap.get(env.key);
    if (prev !== undefined) {
      this.db.replace(prev, vector, text, timestamp);
      return prev;
    }
    const id = this.db.put(vector, text, timestamp);
    this.keymap.set(env.key, id);
    return id;
  }

  getByKey(key: string): { id: number; envelope: Envelope; embedding: Float32Array | number[] } | undefined {
    const id = this.keymap.get(key);
    if (id === undefined) return undefined;
    const row = this.db.get(id);
    return { id, envelope: decodeEnvelope(row.text ?? '', { maxBytes: this.cap }), embedding: row.embedding };
  }

  deleteByKey(key: string): boolean {
    const id = this.keymap.get(key);
    if (id === undefined) return false;
    this.db.delete(id);
    this.keymap.delete(key);
    return true;
  }

  search(vector: Float32Array | number[], k = 10): { id: number; score: number; envelope: Envelope | null }[] {
    return this.db.search(vector, k).map((h) => {
      let envelope: Envelope | null = null;
      try {
        envelope = h.text ? decodeEnvelope(h.text, { maxBytes: this.cap }) : null;
      } catch {
        envelope = null;
      }
      return { id: h.id, score: h.score, envelope };
    });
  }

  /** Make the DB and the keymap durable. */
  flush(): void {
    this.db.sync();
    this.keymap.save();
  }
}

/** An open workspace: holds workspace.lock until close(). */
export class Workspace {
  readonly root: string;
  readonly manifest: Manifest;
  private lock: WorkspaceLock | null;
  private stores = new Map<string, Store>();
  private embedderP: Promise<OnnxEmbedder> | null = null;

  private constructor(root: string, manifest: Manifest, lock: WorkspaceLock) {
    this.root = root;
    this.manifest = manifest;
    this.lock = lock;
  }

  /** Open an initialized workspace. Fails on a BreadBowl runtime or a model sha256 mismatch. */
  static async open(dir: string): Promise<Workspace> {
    const root = resolveRoot(dir, false);
    const lock = lockWorkspace(root);
    try {
      const manifest = readManifest(resolveInside(root, MANIFEST_FILE));
      assertNodeRuntime(manifest.runtime);
      await verifyModelFiles(resolveInside(root, 'models'), manifest.embedder);
      return new Workspace(root, manifest, lock);
    } catch (e) {
      lock.release();
      throw e;
    }
  }

  private assertOpen(): void {
    if (!this.lock) throw new Error('workspace is closed');
  }

  /** The ONNX embedder bound to this workspace (loaded on first call). */
  embedder(): Promise<OnnxEmbedder> {
    this.assertOpen();
    if (!this.embedderP) {
      this.embedderP = OnnxEmbedder.open(resolveInside(this.root, 'models'), this.manifest.embedder);
    }
    return this.embedderP;
  }

  /** Open one of the manifest's stores (DIST_COSINE, manifest dim) with its keymap. */
  store(name: string): Store {
    this.assertOpen();
    if (!STORE_NAME_RE.test(name) || !(name in this.manifest.stores)) {
      throw new Error(`unknown store ${name} (have: ${Object.keys(this.manifest.stores).join(', ')})`);
    }
    const open = this.stores.get(name);
    if (open) return open;
    const { DB, DIST_COSINE } = require('logosdb') as { DB: new (p: string, o: object) => LogosDB; DIST_COSINE: number };
    const dim = this.manifest.stores[name].dim;
    mkdirSync(resolveInside(this.root, 'stores'), { recursive: true, mode: 0o700 });
    const db = new DB(resolveInside(this.root, join('stores', name)), { dim, distance: DIST_COSINE });
    if (db.dim() !== dim) {
      db.close();
      throw new Error(`store ${name} has dim ${db.dim()}, manifest says ${dim}`);
    }
    const km = Keymap.load(resolveInside(this.root, `keymap.${name}.json`), name);
    km.scan(db);
    const s = new Store(name, db, km, this.manifest.limits.envelope_max_bytes);
    this.stores.set(name, s);
    return s;
  }

  /** Flush and close every store, dispose the embedder, release the lock. */
  async close(): Promise<void> {
    if (!this.lock) return;
    try {
      for (const s of this.stores.values()) {
        s.flush();
        s.db.close();
      }
      this.stores.clear();
      if (this.embedderP) {
        const e = await this.embedderP.catch(() => null);
        if (e) await e.dispose();
      }
    } finally {
      this.lock.release();
      this.lock = null;
    }
  }
}
