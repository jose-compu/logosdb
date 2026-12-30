import { join } from 'node:path';
import { sha256File, embeddingCacheKey } from './hash.js';
import type { EmbedderSpec } from './manifest.js';

/** Verify every pinned model file under <modelsDir>/<hub_repo>/. Throws on mismatch. */
export async function verifyModelFiles(modelsDir: string, spec: EmbedderSpec): Promise<void> {
  for (const f of spec.files) {
    const p = join(modelsDir, spec.hub_repo, f.path);
    let got: string;
    try {
      got = await sha256File(p);
    } catch {
      throw new Error(`model file missing: ${spec.hub_repo}/${f.path}`);
    }
    if (got !== f.sha256) {
      throw new Error(`sha256 mismatch for ${spec.hub_repo}/${f.path}: manifest ${f.sha256}, file ${got}`);
    }
  }
}

type Transformers = {
  env: Record<string, unknown>;
  Tensor: new (type: string, data: BigInt64Array, dims: number[]) => unknown;
  AutoTokenizer: { from_pretrained(id: string, o?: Record<string, unknown>): Promise<any> };
  AutoModel: { from_pretrained(id: string, o?: Record<string, unknown>): Promise<any> };
};

async function loadTransformers(): Promise<Transformers> {
  try {
    const name = '@huggingface/transformers'; // optional peer, resolved at run time
    return (await import(name)) as unknown as Transformers;
  } catch (e) {
    throw new Error(
      'the ONNX embedder needs the optional peer @huggingface/transformers (npm install @huggingface/transformers): ' +
        (e instanceof Error ? e.message : String(e))
    );
  }
}

export interface EmbedOptions {
  /** "passage" (default) or "query": selects the model's prefix. */
  kind?: 'passage' | 'query';
}

/**
 * ONNX embedder (Transformers.js over onnxruntime-node). Local files only: the files are
 * sha256-checked against the manifest before the session is created, and remote loading
 * is turned off. Quantized weights, batches of the manifest size, mean pool, L2 normalize.
 */
export class OnnxEmbedder {
  readonly spec: EmbedderSpec;
  private tokenizer: any;
  private model: any;
  private T: Transformers;
  private cache = new Map<string, Float32Array>();
  private cacheMax: number;

  private constructor(T: Transformers, spec: EmbedderSpec, tokenizer: any, model: any, cacheMax: number) {
    this.T = T;
    this.spec = spec;
    this.tokenizer = tokenizer;
    this.model = model;
    this.cacheMax = cacheMax;
  }

  static async open(modelsDir: string, spec: EmbedderSpec, opts: { cacheEntries?: number } = {}): Promise<OnnxEmbedder> {
    await verifyModelFiles(modelsDir, spec);
    const t = await loadTransformers();
    t.env.allowRemoteModels = false;
    t.env.allowLocalModels = true;
    t.env.localModelPath = modelsDir.endsWith('/') ? modelsDir : modelsDir + '/';
    const common = { local_files_only: true };
    const tokenizer = await t.AutoTokenizer.from_pretrained(spec.hub_repo, common);
    const model = await t.AutoModel.from_pretrained(spec.hub_repo, { ...common, dtype: spec.dtype, device: 'cpu' });
    return new OnnxEmbedder(t, spec, tokenizer, model, opts.cacheEntries ?? 4096);
  }

  get dim(): number {
    return this.spec.dim;
  }

  private remember(k: string, v: Float32Array): void {
    if (this.cacheMax <= 0) return;
    if (this.cache.size >= this.cacheMax) {
      const first = this.cache.keys().next().value as string;
      this.cache.delete(first);
    }
    this.cache.set(k, v);
  }

  /** Embed texts into L2-normalized float32 rows (one Float32Array per text). */
  async embed(texts: string[], opts: EmbedOptions = {}): Promise<Float32Array[]> {
    const prefix = opts.kind === 'query' ? this.spec.query_prefix : this.spec.passage_prefix;
    const out: (Float32Array | undefined)[] = new Array(texts.length);
    const todo: { i: number; text: string; key: string }[] = [];
    texts.forEach((t, i) => {
      if (typeof t !== 'string') throw new TypeError('embed() takes strings');
      const text = prefix + t;
      const key = embeddingCacheKey(this.spec.revision, text);
      const hit = this.cache.get(key);
      if (hit) out[i] = new Float32Array(hit);
      else todo.push({ i, text, key });
    });
    const bs = this.spec.batch_size;
    for (let s = 0; s < todo.length; s += bs) {
      const chunk = todo.slice(s, s + bs);
      const rows = await this.forward(chunk.map((c) => c.text));
      chunk.forEach((c, j) => {
        out[c.i] = rows[j];
        this.remember(c.key, rows[j]);
      });
    }
    return out as Float32Array[];
  }

  /**
   * Tokenize like Hugging Face tokenizers with truncation: keep the first max_tokens - 1
   * ids and the closing special token. (Transformers.js truncation drops the closing
   * token, which changes long-text embeddings versus the Python gate.)
   */
  private tokenize(batch: string[]): { ids: number[][]; seq: number } {
    const max = this.spec.max_tokens;
    const ids = batch.map((text) => {
      // Bound tokenizer work on huge inputs: max_tokens tokens never need more characters.
      const clipped = text.length > max * 64 ? text.slice(0, max * 64) : text;
      const enc = this.tokenizer(clipped, { add_special_tokens: true });
      const row = Array.from(enc.input_ids.data as ArrayLike<number | bigint>, (x) => Number(x));
      return row.length > max ? [...row.slice(0, max - 1), row[row.length - 1]] : row;
    });
    return { ids, seq: Math.max(...ids.map((r) => r.length)) };
  }

  private async forward(batch: string[]): Promise<Float32Array[]> {
    const { ids, seq: seqLen } = this.tokenize(batch);
    const n0 = ids.length;
    const pad = Number(this.tokenizer.pad_token_id ?? 0);
    const idData = new BigInt64Array(n0 * seqLen);
    const maskData = new BigInt64Array(n0 * seqLen);
    ids.forEach((row, b) => {
      for (let t = 0; t < seqLen; t++) {
        const has = t < row.length;
        idData[b * seqLen + t] = BigInt(has ? row[t] : pad);
        maskData[b * seqLen + t] = has ? 1n : 0n;
      }
    });
    const dims = [n0, seqLen];
    const inputs: Record<string, any> = {
      input_ids: new this.T.Tensor('int64', idData, dims),
      attention_mask: new this.T.Tensor('int64', maskData, dims),
    };
    const names: string[] | undefined = this.model?.sessions?.model?.inputNames;
    if (!names || names.includes('token_type_ids')) {
      inputs.token_type_ids = new this.T.Tensor('int64', new BigInt64Array(n0 * seqLen), dims);
    }
    const res = await this.model(inputs);
    const hidden = res.last_hidden_state ?? res.token_embeddings ?? res[Object.keys(res)[0]];
    const [n, seq, dim] = hidden.dims as number[];
    if (dim !== this.spec.dim) throw new Error(`model output dim ${dim} does not match manifest dim ${this.spec.dim}`);
    const h = hidden.data as Float32Array;
    const mask = maskData;
    const rows: Float32Array[] = [];
    for (let b = 0; b < n; b++) {
      const v = new Float32Array(dim);
      let cnt = 0;
      for (let t = 0; t < seq; t++) {
        if (Number(mask[b * seq + t]) === 0) continue;
        cnt++;
        const off = (b * seq + t) * dim;
        for (let d = 0; d < dim; d++) v[d] += h[off + d];
      }
      let norm = 0;
      for (let d = 0; d < dim; d++) {
        v[d] /= Math.max(cnt, 1);
        norm += v[d] * v[d];
      }
      norm = Math.sqrt(norm) || 1;
      for (let d = 0; d < dim; d++) v[d] /= norm;
      rows.push(v);
    }
    return rows;
  }

  async dispose(): Promise<void> {
    if (this.model && typeof this.model.dispose === 'function') await this.model.dispose();
  }
}
