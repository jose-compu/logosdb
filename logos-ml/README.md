# logos-ml

Classical ML on top of [LogosDB](https://github.com/jose-compu/logosdb). Release 0.1.0 is the base layer: a workspace directory, a manifest that pins the embedding model, an ONNX embedder, JSON envelopes, a JSON keymap, and a workspace lock. The classifier, clustering, topics, recommender, scoring and Q-learning come in later releases (#174 to #181).

Status: 0.1.0 lives in this repository under `logos-ml/` and is not on npm yet. TypeScript ESM, Node 20 or newer.

## Model policy

- **MiniLM is the default embedder** (`Xenova/all-MiniLM-L6-v2`, 384-d, quantized ONNX). Another ONNX model replaces it only if the model gate measures a win of more than 0.02 absolute on each of classifier macro-F1, clustering ARI and STS-B Spearman.
- **Node runs ONNX only.** A manifest with `runtime: "breadbowl"` is rejected on open. There is no Python bridge and no subprocess.
- **BreadBowl-Embed is opt-in and Python only.** It is never a dependency here and never downloaded by default. The gate measures it only when you install the extra yourself and pass `--include-breadbowl`.

## Install (from this repository)

```bash
npm install                                   # at the repo root (workspaces)
npm install @huggingface/transformers         # optional peer, needed only for the embedder
npm run build -w logos-ml
```

## Use

```bash
npx logos-ml init ./my-ws          # downloads the pinned MiniLM files, checks sha256, writes manifest.json
npx logos-ml verify ./my-ws        # re-checks every pinned sha256
```

```js
import { Workspace } from 'logos-ml';

const ws = await Workspace.open('./my-ws');      // realpath jail + flock on workspace.lock
const emb = await ws.embedder();                  // ONNX, local files only, sha256 checked
const [v] = await emb.embed(['LogosDB stores vectors in one directory.']);
const passages = ws.store('passages');            // LogosDB store, DIST_COSINE, dim from the manifest
passages.upsert(v, { v: 1, key: 'doc:1', text: 'LogosDB stores vectors in one directory.' });
const [q] = await emb.embed(['where are vectors stored?'], { kind: 'query' });
console.log(passages.search(q, 5));
await ws.close();                                 // flushes stores and keymaps, releases the lock
```

## Workspace layout

| Path | What |
|---|---|
| `manifest.json` | `runtime`, Hub repo, revision (40-hex commit), sha256 of every model file, dim, pooling, batch size, the six stores, the envelope cap. Written by temp file, fsync and rename. |
| `models/<hub repo>/...` | Pinned model files. Open fails on any sha256 mismatch. |
| `stores/<name>/` | One LogosDB directory per store: `passages`, `centroids`, `clusters`, `topics`, `profiles`, `anchors`. One row per passage, `DIST_COSINE`. |
| `keymap.<store>.json` | External key to row id. Temp + fsync + rename. On open, rows past `high_water` are scanned and their envelope keys recovered. |
| `workspace.lock` | Exclusive non-blocking `flock` (LockFileEx on Windows) held while the workspace is open. Needs `logosdb` 1.16.0 or newer (`lockFile`). |

## Security

- Workspace paths are resolved with `realpath`. Absolute paths, `..` and symlinks that resolve outside the workspace are rejected.
- Model files are pinned by Hub revision and sha256 in the manifest. Downloads go to a temp file and are checked before they are renamed into place. Transformers.js runs with remote loading off.
- Envelopes are parsed into one known schema (`v`, `key`, `text`, `label`, `y`, `tags`, flat `meta`). Unknown fields, nested meta and prototype keys are rejected. Default cap 8 KiB, hard cap 64 KiB, checked before `JSON.parse`.
- No pickle, no BreadBowl import, no Python.

## Model gate (#200)

`bench/model_gate.py` writes `bench/model-gate.json`: Hub revision and sha256 of every file used, speed, quality, and the decision. `logos-ml init` reads its pins from that file.

```bash
python -m pip install -r logos-ml/bench/requirements-model-gate.txt
python logos-ml/bench/model_gate.py                     # ONNX candidates only
python logos-ml/bench/model_gate.py --include-breadbowl # also BreadBowl, if you installed the extra
```

Run of 2026-12-30T13:23:30Z on 8 CPU threads (x86_64, onnxruntime 1.32.0): compute 393.15 s, downloads 2.38 s (cached). Speed fixture: 64 passages of 126 tokens in batches of 32, 32 queries of 16 tokens one at a time. Quality: 20 newsgroups (4 classes, 1,600 texts), STS-B development split (1,500 pairs).

| Embedder (q8 ONNX) | passage p50 ms | passages/s | query p50 ms | macro-F1 | ARI | STS-B Spearman |
|---|---|---|---|---|---|---|
| `all-MiniLM-L6-v2` | 4.034 | 238.2 | 1.428 | 0.8774 | 0.6058 | 0.8659 |
| `bge-small-en-v1.5` | 4.04 | 235.6 | 2.591 | 0.8978 | 0.6247 | 0.8944 |
| `multilingual-e5-small` | 5.648 | 174.3 | 3.071 | 0.8798 | 0.5161 | 0.8718 |
| TF-IDF baseline | | | | 0.8547 | 0.1503 | 0.7554 |

Decision: MiniLM stays the default: no candidate beat all-MiniLM-L6-v2 by more than 0.02 on macro-F1, ARI and Spearman.

Rerank: BEIR SciFact test, first 50 queries, MiniLM top 20 reranked (unreranked NDCG@10 0.764). Speed is 100 query-passage pairs.

| Cross-encoder (q8 ONNX) | 100 pairs p50 ms | NDCG@10 |
|---|---|---|
| `ms-marco-MiniLM-L-6-v2` | 277.394 | 0.7826 |
| `bge-reranker-base` | 1520.232 | 0.7908 |

The gate recommends `bge-reranker-base` as the reranker and records it in new manifests. Reranking itself is not part of 0.1.0. BreadBowl was not measured in this run (the extra is not installed); its Python run belongs to #181.

## Light benchmark (Node)

`npm run bench -w logos-ml` embeds 64 sentences with the workspace model in batches of 32 and writes `bench/embed-bench.json`. Run of 2026-12-30T13:33:16.641Z (Node v24.24.0, 8 CPUs):

| Measure | Result |
|---|---|
| Embed, batch of 32 | p50 45.087 ms, p95 101.863 ms, 574.6 sentences/s |
| Open (sha256 of all model files) | 70.465 ms |
| Model load | 265.827 ms |
| Store search, k=10 | p50 0.041 ms |
| Envelope encode / decode | 2.469 / 1.193 µs |
| Keymap save / load, 10,000 keys | 10.664 / 9.559 ms |

## Node and Python parity

On the same input, Node (`onnxruntime-node` through Transformers.js) and the Python gate (`onnxruntime`) give the same MiniLM vectors to within 1.5e-8 for single texts and equal-length batches. Long texts keep the closing special token when truncated at 256 tokens, as Hugging Face tokenizers do. In a padded batch the quantized model's dynamic int8 activation scale depends on the batch, so a padded row can move by up to about 0.02 per component (cosine about 0.993) in either runtime. Embed one text at a time when bit-for-bit vectors matter.

## Tests

```bash
npm test -w logos-ml                         # no network, no model download
LOGOS_ML_E2E=1 npm test -w logos-ml          # adds a real MiniLM run (downloads about 23 MB)
python -m pytest tests/python/test_model_gate.py
```
