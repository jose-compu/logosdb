import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import type { EmbedderSpec } from './manifest.js';

/** Path of the model gate result shipped with the package (bench/model-gate.json). */
export const GATE_PATH = fileURLToPath(new URL('../bench/model-gate.json', import.meta.url));

export interface GateEmbedder {
  key: string;
  repo: string;
  dim: number;
  runtime: string;
  status: string;
  revision?: string;
  query_prefix: string;
  passage_prefix: string;
  files?: { path: string; sha256: string; bytes: number }[];
}

export interface GateResult {
  schema_version: number;
  generated_at: string;
  settings: { max_tokens: number; batch_size: number; dtype: string; pooling: string };
  embedders: GateEmbedder[];
  decision: { default_embedder: string; reranker: string | null };
}

export function loadGate(path: string = GATE_PATH): GateResult {
  const g = JSON.parse(readFileSync(path, 'utf8')) as GateResult;
  if (g.schema_version !== 1 || !Array.isArray(g.embedders) || !g.decision) {
    throw new Error(`unrecognized model gate file: ${path}`);
  }
  return g;
}

/** Turn a gated, measured ONNX embedder into a manifest embedder spec. */
export function embedderFromGate(g: GateResult, key?: string): EmbedderSpec {
  const want = key ?? g.decision.default_embedder;
  if (want === 'breadbowl' || /breadbowl/i.test(want)) {
    throw new Error('BreadBowl is Python only and opt-in; the Node package only runs ONNX embedders');
  }
  const e = g.embedders.find((x) => x.key === want);
  if (!e) throw new Error(`model ${want} is not in the model gate (have: ${g.embedders.map((x) => x.key).join(', ')})`);
  if (e.runtime !== 'onnx' || e.status !== 'measured' || !e.revision || !e.files) {
    throw new Error(`model ${want} was not measured by the gate (${e.status})`);
  }
  return {
    key: e.key,
    hub_repo: e.repo,
    revision: e.revision,
    dim: e.dim,
    dtype: 'q8',
    pooling: 'mean',
    normalize: true,
    max_tokens: g.settings.max_tokens,
    batch_size: g.settings.batch_size,
    query_prefix: e.query_prefix,
    passage_prefix: e.passage_prefix,
    files: e.files.map((x) => ({ path: x.path, sha256: x.sha256, bytes: x.bytes })),
  };
}
