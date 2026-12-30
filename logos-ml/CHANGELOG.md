# logos-ml change log

## 0.1.0 (2026-12-30)

- Workspace: `initWorkspace` and `Workspace.open` with a realpath jail, symlink-escape rejection, and an exclusive `flock` on `workspace.lock` (#173).
- `manifest.json`: runtime, Hub repo, revision and sha256 of every model file. Open fails on a mismatch and rejects `runtime: "breadbowl"` (#173, #200).
- ONNX embedder over Transformers.js, local files only: quantized weights, batches of 32, mean pool, L2 normalize, MiniLM by default (#173).
- JSON envelopes with one schema and an 8 KiB default cap (64 KiB hard cap) (#173).
- JSON keymap `keymap.<store>.json` with temp + fsync + rename and a high-water scan (#173).
- Model gate `bench/model_gate.py` and its result `bench/model-gate.json`. MiniLM stays the default; BreadBowl is opt-in and measured only (#200).
- Light benchmark `bench/embed-bench.mjs` and its result `bench/embed-bench.json`.
