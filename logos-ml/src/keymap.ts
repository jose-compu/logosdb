import { existsSync, readFileSync, statSync } from 'node:fs';
import { writeFileDurable } from './durable.js';
import { decodeEnvelope, validateKey, ENVELOPE_HARD_MAX_BYTES } from './envelope.js';

export const STORE_NAME_RE = /^[a-z][a-z0-9_-]{0,62}$/;
const KEYMAP_MAX_BYTES = 256 * 1024 * 1024;

/** The subset of a logosdb DB the high-water scan needs. */
export interface ScanSource {
  count(): number;
  get(id: number): { text: string | null };
}

interface KeymapFile {
  format: 'logos-ml-keymap';
  version: 1;
  store: string;
  high_water: number;
  keys: Record<string, number>;
}

/**
 * JSON keymap `keymap.<store>.json`: external key -> row id. Durable writes
 * (temp + fsync + rename). `highWater` is the row count the file covers; rows past it
 * are recovered from their envelopes by scan().
 */
export class Keymap {
  readonly path: string;
  readonly store: string;
  private map = new Map<string, number>();
  private hw = 0;
  private dirty = false;

  private constructor(path: string, store: string) {
    this.path = path;
    this.store = store;
  }

  static load(path: string, store: string): Keymap {
    if (!STORE_NAME_RE.test(store)) throw new TypeError(`invalid store name: ${store}`);
    const km = new Keymap(path, store);
    if (!existsSync(path)) return km;
    if (statSync(path).size > KEYMAP_MAX_BYTES) throw new RangeError(`keymap too large: ${path}`);
    const raw = JSON.parse(readFileSync(path, 'utf8')) as Partial<KeymapFile>;
    if (raw.format !== 'logos-ml-keymap' || raw.version !== 1 || raw.store !== store) {
      throw new Error(`not a logos-ml keymap for store ${store}: ${path}`);
    }
    if (!Number.isInteger(raw.high_water) || (raw.high_water as number) < 0) throw new Error('keymap high_water is invalid');
    if (raw.keys === null || typeof raw.keys !== 'object') throw new Error('keymap keys is invalid');
    for (const [k, id] of Object.entries(raw.keys)) {
      if (!Number.isInteger(id) || id < 0) throw new Error(`keymap id for ${k} is invalid`);
      km.map.set(k, id);
    }
    km.hw = raw.high_water as number;
    return km;
  }

  get highWater(): number {
    return this.hw;
  }
  get size(): number {
    return this.map.size;
  }
  get(key: string): number | undefined {
    return this.map.get(key);
  }
  has(key: string): boolean {
    return this.map.has(key);
  }
  entries(): IterableIterator<[string, number]> {
    return this.map.entries();
  }

  set(key: string, id: number): void {
    validateKey(key);
    if (!Number.isInteger(id) || id < 0) throw new TypeError('id must be a non-negative integer');
    this.map.set(key, id);
    if (id + 1 > this.hw) this.hw = id + 1;
    this.dirty = true;
  }

  delete(key: string): boolean {
    const had = this.map.delete(key);
    if (had) this.dirty = true;
    return had;
  }

  /**
   * High-water scan: read rows [highWater, db.count()) and map each envelope key to its id.
   * Rows without a parsable envelope (or deleted rows) are skipped. Returns rows scanned.
   */
  scan(db: ScanSource): number {
    const n = db.count();
    let scanned = 0;
    for (let id = this.hw; id < n; id++) {
      scanned++;
      let text: string | null = null;
      try {
        text = db.get(id).text;
      } catch {
        continue; // deleted row
      }
      if (!text) continue;
      try {
        const env = decodeEnvelope(text, { maxBytes: ENVELOPE_HARD_MAX_BYTES });
        this.map.set(env.key, id);
      } catch {
        continue;
      }
    }
    if (n > this.hw) {
      this.hw = n;
      this.dirty = true;
    }
    return scanned;
  }

  save(): void {
    if (!this.dirty && existsSync(this.path)) return;
    const keys: Record<string, number> = {};
    for (const [k, v] of this.map) keys[k] = v;
    const body: KeymapFile = { format: 'logos-ml-keymap', version: 1, store: this.store, high_water: this.hw, keys };
    writeFileDurable(this.path, JSON.stringify(body) + '\n');
    this.dirty = false;
  }
}
