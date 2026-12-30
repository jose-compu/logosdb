import { existsSync, readFileSync, statSync } from 'node:fs';
import { ENVELOPE_DEFAULT_MAX_BYTES, ENVELOPE_HARD_MAX_BYTES } from './envelope.js';
import { STORE_NAME_RE } from './keymap.js';

export const MANIFEST_FILE = 'manifest.json';
export const MANIFEST_MAX_BYTES = 64 * 1024;

/** The six single-vector stores of a workspace (one row per passage, DIST_COSINE). */
export const DEFAULT_STORES = ['passages', 'centroids', 'clusters', 'topics', 'profiles', 'anchors'] as const;

export interface ModelFile {
  path: string;
  sha256: string;
  bytes?: number;
}

export interface EmbedderSpec {
  key: string;
  hub_repo: string;
  revision: string;
  dim: number;
  dtype: 'q8';
  pooling: 'mean';
  normalize: true;
  max_tokens: number;
  batch_size: number;
  query_prefix: string;
  passage_prefix: string;
  files: ModelFile[];
}

export interface Manifest {
  format: 'logos-ml-workspace';
  version: 1;
  logos_ml: string;
  created_at: string;
  runtime: 'onnx' | 'breadbowl';
  distance: 'cosine';
  embedder: EmbedderSpec;
  stores: Record<string, { dim: number }>;
  limits: { envelope_max_bytes: number };
  gate?: { generated_at?: string; default_embedder?: string; reranker?: string | null; source?: string };
}

const HEX64 = /^[0-9a-f]{64}$/;
const REPO_RE = /^[A-Za-z0-9][A-Za-z0-9._-]*\/[A-Za-z0-9][A-Za-z0-9._-]*$/;
const REV_RE = /^[0-9a-f]{40}$/;
const FILE_RE = /^(?:[A-Za-z0-9_.-]+\/)*[A-Za-z0-9_.-]+$/;

function fail(msg: string): never {
  throw new Error(`invalid manifest: ${msg}`);
}

/** Node only runs ONNX. BreadBowl is Python only and never loaded here. */
export function assertNodeRuntime(runtime: unknown): asserts runtime is 'onnx' {
  if (runtime === 'breadbowl') {
    throw new Error(
      'runtime "breadbowl" is not supported by the Node package: BreadBowl is Python only and opt-in. ' +
        'Use an ONNX embedder (the default is all-MiniLM-L6-v2).'
    );
  }
  if (runtime !== 'onnx') fail(`unknown runtime ${JSON.stringify(runtime)}`);
}

export function validateManifest(x: unknown): Manifest {
  if (x === null || typeof x !== 'object' || Array.isArray(x)) fail('not an object');
  const m = x as Record<string, unknown>;
  if (m.format !== 'logos-ml-workspace') fail('format');
  if (m.version !== 1) fail(`unsupported version ${String(m.version)}`);
  assertNodeRuntime(m.runtime);
  if (m.distance !== 'cosine') fail('distance must be "cosine"');
  const e = m.embedder as Record<string, unknown> | undefined;
  if (!e || typeof e !== 'object') fail('embedder');
  if (typeof e.key !== 'string' || !e.key) fail('embedder.key');
  if (typeof e.hub_repo !== 'string' || !REPO_RE.test(e.hub_repo)) fail('embedder.hub_repo');
  if (typeof e.revision !== 'string' || !REV_RE.test(e.revision)) fail('embedder.revision must be a 40-hex commit');
  if (!Number.isInteger(e.dim) || (e.dim as number) <= 0 || (e.dim as number) > 4096) fail('embedder.dim');
  if (e.dtype !== 'q8') fail('embedder.dtype must be "q8"');
  if (e.pooling !== 'mean' || e.normalize !== true) fail('embedder pooling must be mean + L2 normalize');
  if (!Number.isInteger(e.max_tokens) || (e.max_tokens as number) <= 0) fail('embedder.max_tokens');
  if (!Number.isInteger(e.batch_size) || (e.batch_size as number) <= 0) fail('embedder.batch_size');
  if (typeof e.query_prefix !== 'string' || typeof e.passage_prefix !== 'string') fail('embedder prefixes');
  if (!Array.isArray(e.files) || e.files.length === 0) fail('embedder.files');
  for (const file of e.files as Record<string, unknown>[]) {
    if (typeof file.path !== 'string' || !FILE_RE.test(file.path) || file.path.split('/').includes('..')) fail('file path');
    if (typeof file.sha256 !== 'string' || !HEX64.test(file.sha256)) fail(`sha256 for ${String(file.path)}`);
  }
  if (!(e.files as ModelFile[]).some((x) => x.path.endsWith('.onnx'))) fail('no ONNX file');
  const stores = m.stores as Record<string, { dim: number }> | undefined;
  if (!stores || typeof stores !== 'object') fail('stores');
  for (const [name, s] of Object.entries(stores)) {
    if (!STORE_NAME_RE.test(name)) fail(`store name ${name}`);
    if (!s || s.dim !== e.dim) fail(`store ${name} dim must equal embedder.dim`);
  }
  const lim = m.limits as { envelope_max_bytes?: unknown } | undefined;
  const cap = lim?.envelope_max_bytes ?? ENVELOPE_DEFAULT_MAX_BYTES;
  if (!Number.isInteger(cap) || (cap as number) <= 0 || (cap as number) > ENVELOPE_HARD_MAX_BYTES) fail('limits.envelope_max_bytes');
  return x as Manifest;
}

export function readManifest(path: string): Manifest {
  if (!existsSync(path)) throw new Error(`not a logos-ml workspace (no ${MANIFEST_FILE}): ${path}`);
  if (statSync(path).size > MANIFEST_MAX_BYTES) fail('larger than 64 KiB');
  return validateManifest(JSON.parse(readFileSync(path, 'utf8')));
}
