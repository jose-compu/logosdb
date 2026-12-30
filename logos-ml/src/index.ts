export { initWorkspace, Workspace, Store, type InitOptions, type InitResult } from './workspace.js';
export {
  DEFAULT_STORES,
  MANIFEST_FILE,
  assertNodeRuntime,
  readManifest,
  validateManifest,
  type EmbedderSpec,
  type Manifest,
  type ModelFile,
} from './manifest.js';
export { OnnxEmbedder, verifyModelFiles, type EmbedOptions } from './embedder.js';
export {
  ENVELOPE_DEFAULT_MAX_BYTES,
  ENVELOPE_HARD_MAX_BYTES,
  ENVELOPE_VERSION,
  decodeEnvelope,
  encodeEnvelope,
  validateEnvelope,
  type Envelope,
  type EnvelopeOptions,
  type MetaValue,
} from './envelope.js';
export { Keymap, STORE_NAME_RE, type ScanSource } from './keymap.js';
export { lockWorkspace, type WorkspaceLock } from './lock.js';
export { resolveInside, resolveRoot } from './jail.js';
export { writeFileDurable } from './durable.js';
export { embedderFromGate, loadGate, GATE_PATH, type GateResult } from './gate.js';
export { embeddingCacheKey, sha256File } from './hash.js';
