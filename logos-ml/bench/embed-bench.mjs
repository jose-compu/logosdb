#!/usr/bin/env node
// logos-ml 0.1.0 light benchmark (CPU): embed 64 sentences with the gated ONNX model in
// batches of 32, confirm the pinned sha256, and time envelope, keymap and store operations.
// Download time is reported separately from compute time. Writes bench/embed-bench.json.
//
//   npm run bench -w logos-ml            (needs the optional peer @huggingface/transformers)
//   LOGOS_ML_BENCH_DIR=/path/ws          reuse a workspace so files are cached
import { existsSync, mkdtempSync, rmSync } from 'node:fs';
import { tmpdir, cpus, platform, arch } from 'node:os';
import { join } from 'node:path';
import { performance } from 'node:perf_hooks';
import { writeFileDurable, initWorkspace, Workspace, encodeEnvelope, decodeEnvelope, Keymap } from '../dist/index.js';

const OUT = new URL('./embed-bench.json', import.meta.url);
const REPEATS = 5;

function pct(xs, q) {
  const s = [...xs].sort((a, b) => a - b);
  const k = (s.length - 1) * q;
  const lo = Math.floor(k);
  const hi = Math.min(lo + 1, s.length - 1);
  return s[lo] + (s[hi] - s[lo]) * (k - lo);
}
const r3 = (x) => Math.round(x * 1000) / 1000;

const SUBJECTS = ['The archive', 'A small team', 'The index', 'Our parser', 'The scheduler', 'A new client', 'The cache', 'The model'];
const VERBS = ['stores', 'rebuilds', 'compresses', 'validates', 'ranks', 'streams', 'merges', 'filters'];
const OBJECTS = ['support tickets from last week', 'vectors for every passage', 'the nightly export', 'user profiles by region', 'release notes and changelogs', 'search logs after midnight', 'invoices with missing fields', 'sensor readings from the plant'];
const sentences = [];
for (let i = 0; i < 64; i++) sentences.push(`${SUBJECTS[i % 8]} ${VERBS[(i >> 3) % 8]} ${OBJECTS[(i * 3) % 8]} (case ${i}).`);

const own = !process.env.LOGOS_ML_BENCH_DIR;
const base = process.env.LOGOS_ML_BENCH_DIR || mkdtempSync(join(tmpdir(), 'logos-ml-bench-'));
const wsDir = join(base, 'ws');
try {
  let downloadSeconds = 0;
  if (!existsSync(join(wsDir, 'manifest.json'))) downloadSeconds = (await initWorkspace(wsDir)).downloadSeconds;

  const tOpen = performance.now();
  const ws = await Workspace.open(wsDir); // verifies every pinned sha256
  const openVerifyMs = performance.now() - tOpen;
  const tLoad = performance.now();
  const emb = await ws.embedder();
  const loadMs = performance.now() - tLoad;
  const spec = ws.manifest.embedder;

  // Fresh embedder runs use no cache hits: vary the text per repeat.
  await emb.embed(sentences.slice(0, 32).map((s) => 'warm ' + s));
  const batchMs = [];
  let total = 0;
  for (let r = 0; r < REPEATS; r++) {
    for (let i = 0; i < sentences.length; i += spec.batch_size) {
      const chunk = sentences.slice(i, i + spec.batch_size).map((s) => `${s} [${r}]`);
      const t0 = performance.now();
      await emb.embed(chunk);
      const dt = performance.now() - t0;
      batchMs.push(dt);
      total += dt;
    }
  }
  const vecs = await emb.embed(sentences);
  const tHit = performance.now();
  await emb.embed(sentences);
  const cacheHitMs = performance.now() - tHit;

  const store = ws.store('passages');
  const tPut = performance.now();
  vecs.forEach((v, i) => store.upsert(v, { v: 1, key: 's' + i, text: sentences[i] }));
  const upsertMs = performance.now() - tPut;
  const searchMs = [];
  for (const v of vecs.slice(0, 32)) {
    const t0 = performance.now();
    store.search(v, 10);
    searchMs.push(performance.now() - t0);
  }
  const self = vecs.slice(0, 32).filter((v, i) => store.search(v, 1)[0].envelope.key === 's' + i).length;
  const tFlush = performance.now();
  store.flush();
  const flushMs = performance.now() - tFlush;
  await ws.close();

  const env = { v: 1, key: 'doc:123', text: sentences[0], label: 'ops', tags: ['a', 'b'], meta: { n: 1 } };
  const N = 10000;
  let t0 = performance.now();
  let s = '';
  for (let i = 0; i < N; i++) s = encodeEnvelope(env);
  const encUs = ((performance.now() - t0) * 1000) / N;
  t0 = performance.now();
  for (let i = 0; i < N; i++) decodeEnvelope(s);
  const decUs = ((performance.now() - t0) * 1000) / N;
  const km = Keymap.load(join(base, 'keymap.bench.json'), 'bench');
  for (let i = 0; i < N; i++) km.set('key:' + i, i);
  t0 = performance.now();
  km.save();
  const kmSaveMs = performance.now() - t0;
  t0 = performance.now();
  Keymap.load(join(base, 'keymap.bench.json'), 'bench');
  const kmLoadMs = performance.now() - t0;

  const result = {
    schema_version: 1,
    generated_at: new Date().toISOString(),
    host: { node: process.version, platform: platform(), arch: arch(), cpus: cpus().length, cpu_model: cpus()[0]?.model ?? null },
    model: { key: spec.key, hub_repo: spec.hub_repo, revision: spec.revision, dtype: spec.dtype, dim: spec.dim, files: spec.files, sha256_verified: true },
    timing: { download_s: r3(downloadSeconds), open_verify_ms: r3(openVerifyMs), model_load_ms: r3(loadMs) },
    embed: {
      sentences: sentences.length,
      batch_size: spec.batch_size,
      repeats: REPEATS,
      batch_p50_ms: r3(pct(batchMs, 0.5)),
      batch_p95_ms: r3(pct(batchMs, 0.95)),
      sentences_per_sec: Math.round((sentences.length * REPEATS * 1000 * 10) / total) / 10,
      cache_hit_64_ms: r3(cacheHitMs),
    },
    store: { upsert_64_ms: r3(upsertMs), search_k10_p50_ms: r3(pct(searchMs, 0.5)), search_k10_p95_ms: r3(pct(searchMs, 0.95)), self_recall_at_1: self / 32, flush_ms: r3(flushMs) },
    envelope: { encode_us: r3(encUs), decode_us: r3(decUs), bytes: Buffer.byteLength(s) },
    keymap: { keys: N, save_ms: r3(kmSaveMs), load_ms: r3(kmLoadMs) },
  };
  writeFileDurable(OUT.pathname, JSON.stringify(result, null, 2) + '\n');
  console.log(JSON.stringify({ embed: result.embed, store: result.store, envelope: result.envelope, keymap: result.keymap, timing: result.timing }, null, 2));
} finally {
  if (own) rmSync(base, { recursive: true, force: true });
}
