#!/usr/bin/env python3
"""logos-ml model-selection gate (design doc section 5.2, issue #200).

Writes bench/model-gate.json on CPU. MiniLM (all-MiniLM-L6-v2) stays the default
embedder unless another ONNX candidate beats it by more than 0.02 absolute on each
of classifier macro-F1, clustering ARI and STS-B Spearman in the same run.

BreadBowl-Embed is opt-in and measured only. Without --include-breadbowl this script
never imports breadbowl_embed and never downloads its weights. It never installs it.

Candidates without a published ONNX file are skipped, not bridged.

Usage:
    python -m pip install -r logos-ml/bench/requirements-model-gate.txt
    python logos-ml/bench/model_gate.py --out logos-ml/bench/model-gate.json

Python 3.9+ for the ONNX path. The BreadBowl extra needs Python 3.12+.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

SCHEMA_VERSION = 1
DEFAULT_KEY = "all-MiniLM-L6-v2"
QUALITY_MARGIN = 0.02  # section 5.2, rule 2
SPEED_FACTOR_BREADBOWL = 10.0  # section 5.2, speed fail
BREADBOWL_REPO = "dotproductx/breadbowl-embed-v1.3"
BREADBOWL_REVISION = "v1.3.0"
MAX_TOKENS = 256
BATCH = 32
COMPUTE_LIMIT_S = 600.0

# Section 3.7 candidates. Every ONNX model uses mean pooling and L2 normalization.
EMBEDDERS: List[Dict[str, Any]] = [
    {"key": "all-MiniLM-L6-v2", "repo": "Xenova/all-MiniLM-L6-v2", "dim": 384,
     "query_prefix": "", "passage_prefix": ""},
    {"key": "bge-small-en-v1.5", "repo": "Xenova/bge-small-en-v1.5", "dim": 384,
     "query_prefix": "", "passage_prefix": ""},
    {"key": "multilingual-e5-small", "repo": "Xenova/multilingual-e5-small", "dim": 384,
     "query_prefix": "query: ", "passage_prefix": "passage: "},
]
RERANKERS: List[Dict[str, Any]] = [
    {"key": "ms-marco-MiniLM-L-6-v2", "repo": "Xenova/ms-marco-MiniLM-L-6-v2"},
    {"key": "bge-reranker-base", "repo": "Xenova/bge-reranker-base"},
]
ONNX_FILE = "onnx/model_quantized.onnx"
SIDE_FILES = ["tokenizer.json", "tokenizer_config.json", "config.json"]

NEWSGROUPS = ["alt.atheism", "comp.graphics", "sci.med", "soc.religion.christian"]
STSB_REPO = "sentence-transformers/stsb"
STSB_FILE = "data/validation-00000-of-00001.parquet"
SCIFACT_REPO = "BeIR/scifact"
SCIFACT_QRELS_REPO = "BeIR/scifact-qrels"
RERANK_QUERIES = 50
RERANK_MAX_TOKENS = 512
RERANK_DEPTH = 20


# ---------------------------------------------------------------- decision rules


def select_default(quality: Dict[str, Dict[str, Optional[float]]],
                   default_key: str = DEFAULT_KEY,
                   margin: float = QUALITY_MARGIN) -> Tuple[str, str]:
    """Rule 2: keep MiniLM unless a candidate beats it by > margin on all three metrics.

    quality maps embedder key -> {"macro_f1", "ari", "spearman"}. Returns (key, reason).
    """
    base = quality.get(default_key)
    if not base or any(base.get(m) is None for m in ("macro_f1", "ari", "spearman")):
        return default_key, "default kept: MiniLM metrics missing, no replacement allowed"
    winners = []
    for key, q in quality.items():
        if key == default_key:
            continue
        if any(q.get(m) is None for m in ("macro_f1", "ari", "spearman")):
            continue
        # Round the gap so float noise at the exact margin never counts as a win.
        if all(round(float(q[m]) - float(base[m]), 6) > margin for m in ("macro_f1", "ari", "spearman")):
            winners.append((sum(float(q[m]) for m in ("macro_f1", "ari", "spearman")), key))
    if not winners:
        return default_key, (
            "default kept: no candidate beat %s by more than %.2f on macro-F1, ARI and Spearman"
            % (default_key, margin))
    winners.sort(reverse=True)
    return winners[0][1], "replaced: beat %s by more than %.2f on all three" % (default_key, margin)


def select_reranker(ndcg: Dict[str, Optional[float]], unreranked: Optional[float]) -> Tuple[Optional[str], str]:
    """Rule 3: the ONNX cross-encoder with the higher NDCG@10, or none if none beats unreranked."""
    scored = [(v, k) for k, v in ndcg.items() if v is not None]
    if unreranked is None or not scored:
        return None, "no reranker: missing measurements"
    scored.sort(reverse=True)
    best_v, best_k = scored[0]
    if best_v <= unreranked:
        return None, "no reranker: none beat the unreranked list (%.4f)" % unreranked
    return best_k, "highest NDCG@10 (%.4f vs unreranked %.4f)" % (best_v, unreranked)


def breadbowl_verdict(bb: Dict[str, Any], fastest_onnx_p50_ms: Optional[float],
                      fastest_ce_p50_ms: Optional[float],
                      best_quality: Dict[str, Optional[float]]) -> Dict[str, Any]:
    """Section 5.2 speed, rerank speed and quality fail rules. A pass never makes it the default."""
    out: Dict[str, Any] = {"default": False, "fails": [], "not_evaluated": []}
    p50 = bb.get("passage_p50_ms")
    if p50 is not None and fastest_onnx_p50_ms:
        if p50 > SPEED_FACTOR_BREADBOWL * fastest_onnx_p50_ms:
            out["fails"].append("speed: passage p50 %.2f ms > 10x fastest ONNX %.2f ms" % (p50, fastest_onnx_p50_ms))
    else:
        out["not_evaluated"].append("speed")
    r50 = bb.get("rerank_p50_ms")
    if r50 is not None and fastest_ce_p50_ms:
        if r50 > fastest_ce_p50_ms:
            out["fails"].append("rerank speed: model.score p50 %.2f ms > fastest cross-encoder %.2f ms" % (r50, fastest_ce_p50_ms))
    else:
        out["not_evaluated"].append("rerank_speed")
    margins = {"macro_f1": 0.02, "ari": 0.02, "spearman": 0.02, "rerank_ndcg10": 0.01}
    for metric, m in margins.items():
        mine = bb.get(metric)
        best = best_quality.get(metric)
        if mine is None or best is None:
            out["not_evaluated"].append(metric)
            continue
        if round(best - mine, 6) > m:
            out["fails"].append("quality: %s %.4f is more than %.2f below best %.4f" % (metric, mine, m, best))
    out["pass"] = not out["fails"] and not out["not_evaluated"]
    return out


def percentile(xs: Sequence[float], q: float) -> float:
    s = sorted(xs)
    if not s:
        return float("nan")
    k = (len(s) - 1) * q
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def maybe_load_breadbowl(include: bool):
    """Import breadbowl_embed only when the user passed --include-breadbowl."""
    if not include:
        return None
    try:
        import breadbowl_embed  # noqa: F401  (opt-in extra, never installed by this script)
    except ImportError as e:
        raise SystemExit(
            "--include-breadbowl needs the optional breadbowl-embed package (Python 3.12+). "
            "Install it yourself; this script never installs it. (%s)" % e)
    return breadbowl_embed


# ---------------------------------------------------------------- model files


class Downloads:
    def __init__(self, cache_dir: Optional[str]):
        self.cache_dir = cache_dir
        self.seconds = 0.0

    def resolve_revision(self, repo: str, repo_type: str = "model") -> Optional[str]:
        from huggingface_hub import HfApi
        t0 = time.perf_counter()
        try:
            if repo_type == "dataset":
                info = HfApi().dataset_info(repo)
            else:
                info = HfApi().model_info(repo, files_metadata=False)
            return info.sha
        except Exception:
            return None
        finally:
            self.seconds += time.perf_counter() - t0

    def fetch(self, repo: str, filename: str, revision: str, repo_type: str = "model") -> Optional[str]:
        from huggingface_hub import hf_hub_download
        t0 = time.perf_counter()
        try:
            return hf_hub_download(repo, filename, revision=revision, repo_type=repo_type,
                                   cache_dir=self.cache_dir)
        except Exception:
            return None
        finally:
            self.seconds += time.perf_counter() - t0


def load_model_files(dl: Downloads, repo: str, revision: Optional[str] = None) -> Optional[Dict[str, Any]]:
    rev = revision or dl.resolve_revision(repo)
    if not rev:
        return None
    onnx_path = dl.fetch(repo, ONNX_FILE, rev)
    if onnx_path is None:
        return None  # no ONNX file published: skipped, not bridged
    files = [{"path": ONNX_FILE, "local": onnx_path}]
    for name in SIDE_FILES:
        lp = dl.fetch(repo, name, rev)
        if lp is not None:
            files.append({"path": name, "local": lp})
    if not any(f["path"] == "tokenizer.json" for f in files):
        return None
    for f in files:
        f["sha256"] = sha256_file(f["local"])
        f["bytes"] = os.path.getsize(f["local"])
    return {"repo": repo, "revision": rev, "files": files,
            "local": {f["path"]: f["local"] for f in files}}


# ---------------------------------------------------------------- ONNX runtime


class OnnxEncoder:
    """Bi-encoder: tokenizer.json + ONNX, mean pool over the attention mask, L2 normalize."""

    def __init__(self, local: Dict[str, str], max_tokens: int = MAX_TOKENS):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        so = ort.SessionOptions()
        so.log_severity_level = 3
        # No custom-op libraries are registered on this session.
        self.sess = ort.InferenceSession(local[ONNX_FILE], sess_options=so,
                                         providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.sess.get_inputs()}
        self.tok = Tokenizer.from_file(local["tokenizer.json"])
        self.tok.enable_truncation(max_length=max_tokens)
        self.tok.no_padding()

    def _batch(self, texts: Sequence[str]):
        import numpy as np
        encs = self.tok.encode_batch(list(texts))
        n = max(len(e.ids) for e in encs)
        ids = np.zeros((len(encs), n), dtype=np.int64)
        mask = np.zeros((len(encs), n), dtype=np.int64)
        types = np.zeros((len(encs), n), dtype=np.int64)
        for i, e in enumerate(encs):
            ids[i, :len(e.ids)] = e.ids
            mask[i, :len(e.ids)] = 1
            types[i, :len(e.type_ids)] = e.type_ids
        feed = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in self.inputs:
            feed["token_type_ids"] = types
        return feed, mask

    def encode(self, texts: Sequence[str], batch: int = BATCH):
        import numpy as np
        out = []
        for i in range(0, len(texts), batch):
            feed, mask = self._batch(texts[i:i + batch])
            hidden = self.sess.run(None, feed)[0]
            m = mask[:, :, None].astype(np.float32)
            pooled = (hidden * m).sum(axis=1) / np.maximum(m.sum(axis=1), 1e-9)
            pooled /= np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12)
            out.append(pooled.astype(np.float32))
        return np.concatenate(out, axis=0)


class OnnxCrossEncoder:
    def __init__(self, local: Dict[str, str], max_tokens: int = RERANK_MAX_TOKENS):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        so = ort.SessionOptions()
        so.log_severity_level = 3
        self.sess = ort.InferenceSession(local[ONNX_FILE], sess_options=so,
                                         providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.sess.get_inputs()}
        self.tok = Tokenizer.from_file(local["tokenizer.json"])
        self.tok.enable_truncation(max_length=max_tokens)
        self.tok.no_padding()

    def score(self, query: str, passages: Sequence[str], batch: int = BATCH):
        import numpy as np
        scores = []
        for i in range(0, len(passages), batch):
            chunk = passages[i:i + batch]
            encs = self.tok.encode_batch([(query, p) for p in chunk])
            n = max(len(e.ids) for e in encs)
            ids = np.zeros((len(encs), n), dtype=np.int64)
            mask = np.zeros((len(encs), n), dtype=np.int64)
            types = np.zeros((len(encs), n), dtype=np.int64)
            for j, e in enumerate(encs):
                ids[j, :len(e.ids)] = e.ids
                mask[j, :len(e.ids)] = 1
                types[j, :len(e.type_ids)] = e.type_ids
            feed = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self.inputs:
                feed["token_type_ids"] = types
            logits = self.sess.run(None, feed)[0]
            scores.append(logits.reshape(len(chunk), -1)[:, 0])
        return np.concatenate(scores)


# ---------------------------------------------------------------- fixtures


def load_newsgroups(max_per_class: int = 400):
    """Section 5.1 classifier / clustering fixture."""
    from sklearn.datasets import fetch_20newsgroups
    from sklearn.model_selection import train_test_split
    data = fetch_20newsgroups(subset="all", categories=NEWSGROUPS,
                              remove=("headers", "footers", "quotes"),
                              shuffle=True, random_state=42)
    texts: List[str] = []
    labels: List[int] = []
    per = {i: 0 for i in range(len(data.target_names))}
    for t, y in zip(data.data, data.target):
        t = " ".join(t.split())
        if not t or per[int(y)] >= max_per_class:
            continue
        per[int(y)] += 1
        texts.append(t)
        labels.append(int(y))
    tr_x, te_x, tr_y, te_y = train_test_split(texts, labels, test_size=0.25,
                                              random_state=42, stratify=labels)
    return {"texts": texts, "labels": labels, "train": (tr_x, tr_y), "test": (te_x, te_y)}


def load_stsb(dl: Downloads):
    import pyarrow.parquet as pq
    rev = dl.resolve_revision(STSB_REPO, "dataset")
    path = dl.fetch(STSB_REPO, STSB_FILE, rev, "dataset") if rev else None
    if path is None:
        return None
    t = pq.read_table(path).to_pydict()
    return {"repo": STSB_REPO, "revision": rev, "file": STSB_FILE, "sha256": sha256_file(path),
            "s1": t["sentence1"], "s2": t["sentence2"], "score": [float(x) for x in t["score"]]}


def load_scifact(dl: Downloads, n_queries: int = RERANK_QUERIES):
    import pyarrow.parquet as pq
    rev = dl.resolve_revision(SCIFACT_REPO, "dataset")
    qrev = dl.resolve_revision(SCIFACT_QRELS_REPO, "dataset")
    if not rev or not qrev:
        return None
    cfile, qfile = "corpus/corpus-00000-of-00001.parquet", "queries/queries-00000-of-00001.parquet"
    cp = dl.fetch(SCIFACT_REPO, cfile, rev, "dataset")
    qp = dl.fetch(SCIFACT_REPO, qfile, rev, "dataset")
    rp = dl.fetch(SCIFACT_QRELS_REPO, "test.tsv", qrev, "dataset")
    if not (cp and qp and rp):
        return None
    c = pq.read_table(cp).to_pydict()
    corpus_ids = [str(x) for x in c["_id"]]
    corpus = [(t + ". " + x).strip() if t else x for t, x in zip(c["title"], c["text"])]
    q = pq.read_table(qp).to_pydict()
    queries = {str(i): t for i, t in zip(q["_id"], q["text"])}
    qrels: Dict[str, Dict[str, int]] = {}
    with open(rp, encoding="utf-8") as f:
        next(f)
        for line in f:
            qi, ci, s = line.rstrip("\n").split("\t")
            if int(s) > 0:
                qrels.setdefault(qi, {})[ci] = int(s)
    qids = sorted((x for x in qrels if x in queries), key=lambda x: int(x))[:n_queries]
    return {"repo": SCIFACT_REPO, "revision": rev, "qrels_repo": SCIFACT_QRELS_REPO,
            "qrels_revision": qrev, "sha256": {cfile: sha256_file(cp), qfile: sha256_file(qp),
                                               "test.tsv": sha256_file(rp)},
            "corpus_ids": corpus_ids, "corpus": corpus,
            "qids": qids, "queries": [queries[x] for x in qids], "qrels": qrels}


def speed_fixture(texts: Sequence[str], tok_local: Dict[str, str]):
    """64 passages of about 128 tokens and 32 short queries, from the newsgroups texts."""
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(tok_local["tokenizer.json"])
    passages, queries = [], []
    for t in texts:
        e = tok.encode(t, add_special_tokens=False)
        if len(passages) < 64 and len(e.ids) >= 128:
            passages.append(tok.decode(e.ids[:126]))
        elif len(queries) < 32 and 12 <= len(e.ids):
            queries.append(tok.decode(e.ids[:16]))
        if len(passages) >= 64 and len(queries) >= 32:
            break
    return passages, queries


def ndcg_at_10(ranked: Sequence[str], rel: Dict[str, int]) -> float:
    import math
    dcg = sum((1.0 / math.log2(i + 2)) for i, d in enumerate(ranked[:10]) if rel.get(d, 0) > 0)
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(10, len(rel))))
    return dcg / ideal if ideal else 0.0


# ---------------------------------------------------------------- measurements


def measure_speed(encode_fn, passages, queries, repeats: int = 5, batch: int = BATCH):
    encode_fn(passages[:batch], batch)  # warm-up, not recorded
    per_batch_ms, total = [], 0.0
    for _ in range(repeats):
        for i in range(0, len(passages), batch):
            t0 = time.perf_counter()
            encode_fn(passages[i:i + batch], batch)
            dt = time.perf_counter() - t0
            total += dt
            per_batch_ms.append(dt * 1000.0)
    q_ms = []
    for q in queries:
        t0 = time.perf_counter()
        encode_fn([q], 1)
        q_ms.append((time.perf_counter() - t0) * 1000.0)
    per_passage = [x / batch for x in per_batch_ms]
    return {"batch_size": batch, "repeats": repeats, "passages": len(passages), "queries": len(queries),
            "passage_batch_p50_ms": round(percentile(per_batch_ms, 0.5), 3),
            "passage_batch_p95_ms": round(percentile(per_batch_ms, 0.95), 3),
            "passage_p50_ms": round(percentile(per_passage, 0.5), 3),
            "passage_p95_ms": round(percentile(per_passage, 0.95), 3),
            "passages_per_sec": round(len(passages) * repeats / total, 1),
            "query_p50_ms": round(percentile(q_ms, 0.5), 3),
            "query_p95_ms": round(percentile(q_ms, 0.95), 3)}


def measure_quality(emb_fn, ng, stsb):
    import numpy as np
    from scipy.stats import spearmanr
    from sklearn.cluster import KMeans
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, adjusted_rand_score, f1_score, normalized_mutual_info_score
    from sklearn.neighbors import NearestCentroid
    out: Dict[str, Any] = {}
    t0 = time.perf_counter()
    tr_x, tr_y = ng["train"]
    te_x, te_y = ng["test"]
    xtr, xte = emb_fn(tr_x), emb_fn(te_x)
    lr = LogisticRegression(max_iter=2000).fit(xtr, tr_y)
    pred = lr.predict(xte)
    nc = NearestCentroid().fit(xtr, tr_y).predict(xte)
    out["classifier"] = {"logreg_accuracy": round(float(accuracy_score(te_y, pred)), 4),
                         "macro_f1": round(float(f1_score(te_y, pred, average="macro")), 4),
                         "nearest_centroid_macro_f1": round(float(f1_score(te_y, nc, average="macro")), 4),
                         "train": len(tr_x), "test": len(te_x)}
    xall = emb_fn(ng["texts"])
    km = KMeans(n_clusters=4, n_init=10, random_state=42).fit(xall)
    out["clustering"] = {"ari": round(float(adjusted_rand_score(ng["labels"], km.labels_)), 4),
                         "nmi": round(float(normalized_mutual_info_score(ng["labels"], km.labels_)), 4),
                         "n": len(ng["texts"])}
    if stsb is not None:
        a, b = emb_fn(stsb["s1"]), emb_fn(stsb["s2"])
        cos = (a * b).sum(axis=1)
        rho = spearmanr(cos, np.asarray(stsb["score"])).correlation
        out["sts_b_dev"] = {"spearman": round(float(rho), 4), "pairs": len(stsb["score"])}
    out["wall_s"] = round(time.perf_counter() - t0, 2)
    return out


def tfidf_baselines(ng, stsb):
    import numpy as np
    from scipy.stats import spearmanr
    from sklearn.cluster import KMeans
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import adjusted_rand_score, f1_score, normalized_mutual_info_score
    from sklearn.neighbors import NearestCentroid
    from sklearn.preprocessing import normalize
    t0 = time.perf_counter()
    tr_x, tr_y = ng["train"]
    te_x, te_y = ng["test"]
    vec = TfidfVectorizer(max_features=20000).fit(tr_x)
    xtr, xte = vec.transform(tr_x), vec.transform(te_x)
    pred = LogisticRegression(max_iter=2000).fit(xtr, tr_y).predict(xte)
    nc = NearestCentroid().fit(xtr, tr_y).predict(xte)
    xall = normalize(TfidfVectorizer(max_features=20000).fit_transform(ng["texts"]))
    km = KMeans(n_clusters=4, n_init=10, random_state=42).fit(xall)
    out = {"classifier": {"macro_f1": round(float(f1_score(te_y, pred, average="macro")), 4),
                          "nearest_centroid_macro_f1": round(float(f1_score(te_y, nc, average="macro")), 4)},
           "clustering": {"ari": round(float(adjusted_rand_score(ng["labels"], km.labels_)), 4),
                          "nmi": round(float(normalized_mutual_info_score(ng["labels"], km.labels_)), 4)}}
    if stsb is not None:
        v = TfidfVectorizer().fit(list(stsb["s1"]) + list(stsb["s2"]))
        a, b = normalize(v.transform(stsb["s1"])), normalize(v.transform(stsb["s2"]))
        cos = np.asarray(a.multiply(b).sum(axis=1)).ravel()
        out["sts_b_dev"] = {"spearman": round(float(spearmanr(cos, np.asarray(stsb["score"])).correlation), 4)}
    out["wall_s"] = round(time.perf_counter() - t0, 2)
    return out


# ---------------------------------------------------------------- main


def public_files(files: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [{"path": f["path"], "sha256": f["sha256"], "bytes": f["bytes"]} for f in files]


def run(args) -> Dict[str, Any]:
    import numpy as np
    import onnxruntime as ort
    bb_mod = maybe_load_breadbowl(args.include_breadbowl)
    dl = Downloads(args.cache_dir)
    t_start = time.perf_counter()

    # Downloads first, timed separately (section 5: download time is not compute time).
    emb_files: Dict[str, Optional[Dict[str, Any]]] = {}
    for c in EMBEDDERS:
        emb_files[c["key"]] = load_model_files(dl, c["repo"])
    ce_files: Dict[str, Optional[Dict[str, Any]]] = {}
    for c in RERANKERS:
        ce_files[c["key"]] = load_model_files(dl, c["repo"])
    stsb = load_stsb(dl)
    scifact = load_scifact(dl)
    t_ng = time.perf_counter()
    ng = load_newsgroups()
    ng_fetch_s = time.perf_counter() - t_ng
    download_s = dl.seconds + ng_fetch_s

    compute_t0 = time.perf_counter()
    if emb_files.get(DEFAULT_KEY) is None:
        raise SystemExit("MiniLM ONNX files are unavailable; the gate cannot run")
    passages, queries = speed_fixture(ng["texts"], emb_files[DEFAULT_KEY]["local"])

    result: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "policy": {"default_embedder": DEFAULT_KEY, "replace_margin": QUALITY_MARGIN,
                   "breadbowl": "opt-in, Python only, measured only; never the default"},
        "host": {"python": platform.python_version(), "platform": platform.platform(),
                 "machine": platform.machine(), "cpu_count": os.cpu_count(),
                 "onnxruntime": ort.__version__, "device": "cpu"},
        "settings": {"onnx_file": ONNX_FILE, "dtype": "q8", "pooling": "mean", "normalize": "l2",
                     "max_tokens": MAX_TOKENS, "batch_size": BATCH,
                     "custom_ops": "none registered on the ONNX Runtime session"},
        "fixtures": {
            "speed": {"source": "20 newsgroups texts, MiniLM tokenizer", "passages": len(passages),
                      "passage_tokens": 126, "queries": len(queries), "query_tokens": 16},
            "newsgroups": {"categories": NEWSGROUPS, "remove": ["headers", "footers", "quotes"],
                           "max_per_class": 400, "n": len(ng["texts"]), "test_size": 0.25,
                           "random_state": 42},
            "sts_b_dev": None if stsb is None else {k: stsb[k] for k in ("repo", "revision", "file", "sha256")},
            "rerank": None if scifact is None else {
                "dataset": "BEIR SciFact test", "repo": scifact["repo"], "revision": scifact["revision"],
                "qrels_repo": scifact["qrels_repo"], "qrels_revision": scifact["qrels_revision"],
                "sha256": scifact["sha256"], "queries": len(scifact["qids"]), "corpus": len(scifact["corpus"]),
                "first_stage": DEFAULT_KEY, "depth": RERANK_DEPTH,
                "cross_encoder_max_tokens": RERANK_MAX_TOKENS},
        },
        "embedders": [], "rerankers": [], "baselines": {},
    }
    result["baselines"]["tfidf"] = tfidf_baselines(ng, stsb)

    quality_for_rule: Dict[str, Dict[str, Optional[float]]] = {}
    fastest_p50: Optional[float] = None
    encoders: Dict[str, OnnxEncoder] = {}
    for c in EMBEDDERS:
        files = emb_files[c["key"]]
        entry: Dict[str, Any] = {"key": c["key"], "repo": c["repo"], "dim": c["dim"], "runtime": "onnx",
                                 "query_prefix": c["query_prefix"], "passage_prefix": c["passage_prefix"]}
        if files is None:
            entry["status"] = "skipped: no ONNX file published"
            result["embedders"].append(entry)
            continue
        enc = OnnxEncoder(files["local"])
        encoders[c["key"]] = enc
        entry["revision"] = files["revision"]
        entry["files"] = public_files(files["files"])
        pp, qp = c["passage_prefix"], c["query_prefix"]
        entry["speed"] = measure_speed(lambda xs, b, _e=enc, _p=pp: _e.encode([_p + x for x in xs], b),
                                       passages, [qp + q for q in queries])
        sym = qp  # symmetric tasks use the query prefix (e5 convention)
        entry["quality"] = measure_quality(lambda xs, _e=enc, _p=sym: _e.encode([_p + x for x in xs]), ng, stsb)
        q = entry["quality"]
        quality_for_rule[c["key"]] = {"macro_f1": q["classifier"]["macro_f1"], "ari": q["clustering"]["ari"],
                                      "spearman": q.get("sts_b_dev", {}).get("spearman")}
        p50 = entry["speed"]["passage_p50_ms"]
        fastest_p50 = p50 if fastest_p50 is None else min(fastest_p50, p50)
        entry["status"] = "measured"
        result["embedders"].append(entry)

    # Reranker quality on SciFact: MiniLM first stage, top RERANK_DEPTH reranked.
    unreranked = None
    ce_ndcg: Dict[str, Optional[float]] = {}
    fastest_ce: Optional[float] = None
    first_stage = None
    if scifact is not None:
        t0 = time.perf_counter()
        enc = encoders[DEFAULT_KEY]
        dvec = enc.encode(scifact["corpus"])
        qvec = enc.encode(scifact["queries"])
        sims = qvec @ dvec.T
        top = np.argsort(-sims, axis=1)[:, :RERANK_DEPTH]
        first_stage = [[scifact["corpus_ids"][j] for j in row] for row in top]
        unreranked = round(float(np.mean([ndcg_at_10(r, scifact["qrels"][q])
                                           for r, q in zip(first_stage, scifact["qids"])])), 4)
        result["first_stage"] = {"key": DEFAULT_KEY, "ndcg10": unreranked,
                                 "wall_s": round(time.perf_counter() - t0, 2)}
    for c in RERANKERS:
        files = ce_files[c["key"]]
        entry = {"key": c["key"], "repo": c["repo"], "runtime": "onnx"}
        if files is None:
            entry["status"] = "skipped: no ONNX file published"
            result["rerankers"].append(entry)
            continue
        ce = OnnxCrossEncoder(files["local"])
        entry["revision"] = files["revision"]
        entry["files"] = public_files(files["files"])
        pairs_q = queries[0]
        pairs_p = (passages + passages)[:100]
        ce.score(pairs_q, pairs_p[:BATCH])  # warm-up
        times = []
        for _ in range(5):
            t0 = time.perf_counter()
            ce.score(pairs_q, pairs_p)
            times.append((time.perf_counter() - t0) * 1000.0)
        entry["speed"] = {"pairs": 100, "batch_size": BATCH, "repeats": 5,
                          "p50_ms": round(percentile(times, 0.5), 3), "p95_ms": round(percentile(times, 0.95), 3)}
        fastest_ce = entry["speed"]["p50_ms"] if fastest_ce is None else min(fastest_ce, entry["speed"]["p50_ms"])
        if scifact is not None and first_stage is not None:
            t0 = time.perf_counter()
            idx = {d: i for i, d in enumerate(scifact["corpus_ids"])}
            scores = []
            for qid, qtext, cand in zip(scifact["qids"], scifact["queries"], first_stage):
                s = ce.score(qtext, [scifact["corpus"][idx[d]] for d in cand])
                order = [cand[i] for i in np.argsort(-s)]
                scores.append(ndcg_at_10(order, scifact["qrels"][qid]))
            entry["quality"] = {"ndcg10": round(float(np.mean(scores)), 4),
                                "wall_s": round(time.perf_counter() - t0, 2)}
            ce_ndcg[c["key"]] = entry["quality"]["ndcg10"]
        entry["status"] = "measured"
        result["rerankers"].append(entry)

    default_key, default_reason = select_default(quality_for_rule)
    rr_key, rr_reason = select_reranker(ce_ndcg, unreranked)

    if bb_mod is None:
        result["breadbowl"] = {"status": "not requested (pass --include-breadbowl with the extra installed)",
                               "imported": "breadbowl_embed" in sys.modules, "repo": BREADBOWL_REPO,
                               "revision": BREADBOWL_REVISION}
    else:
        result["breadbowl"] = run_breadbowl(bb_mod, passages, queries, ng, stsb, scifact, first_stage,
                                            fastest_p50, fastest_ce, quality_for_rule, ce_ndcg)

    best_q = {m: max((q[m] for q in quality_for_rule.values() if q.get(m) is not None), default=None)
              for m in ("macro_f1", "ari", "spearman")}
    result["decision"] = {
        "default_embedder": default_key, "default_embedder_reason": default_reason,
        "reranker": rr_key, "reranker_reason": rr_reason,
        "node_runtime": "onnx", "node_rejects_runtime": ["breadbowl"],
        "best_onnx_quality": best_q,
    }
    compute_s = time.perf_counter() - compute_t0
    result["timing"] = {"download_s": round(download_s, 2), "compute_s": round(compute_s, 2),
                        "total_s": round(time.perf_counter() - t_start, 2), "compute_limit_s": COMPUTE_LIMIT_S,
                        "within_limit": compute_s < COMPUTE_LIMIT_S}
    return result


def run_breadbowl(bb_mod, passages, queries, ng, stsb, scifact, first_stage, fastest_p50, fastest_ce,
                  quality_for_rule, ce_ndcg) -> Dict[str, Any]:
    """Opt-in path. Encodes with batch_size=1 and float32, as the design requires."""
    import numpy as np
    import inspect
    loader = bb_mod.BreadBowl.from_pretrained
    try:
        pinned = "revision" in inspect.signature(loader).parameters
    except (TypeError, ValueError):
        pinned = False
    model = loader(BREADBOWL_REPO, revision=BREADBOWL_REVISION) if pinned else loader(BREADBOWL_REPO)
    out: Dict[str, Any] = {"status": "measured", "imported": True, "repo": BREADBOWL_REPO,
                           "revision": BREADBOWL_REVISION if pinned else "unpinned (loader takes no revision)", "batch_size": 1, "dtype": "float32",
                           "index_layout": "HNSW over 16 routing vectors per passage (256-d), rerank with stored value vectors"}

    def single(xs):
        enc = model.encode_documents(list(xs), batch_size=1)
        r = np.asarray(enc.routing, dtype=np.float32)  # [n, 16, 256], unit slots
        m = r.mean(axis=1)
        return m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-12)

    t = []
    for p in passages:
        t0 = time.perf_counter()
        model.encode_documents([p], batch_size=1)
        t.append((time.perf_counter() - t0) * 1000.0)
    out["passage_p50_ms"] = round(percentile(t, 0.5), 3)
    out["passage_p95_ms"] = round(percentile(t, 0.95), 3)
    out["passages_per_sec"] = round(1000.0 * len(t) / sum(t), 2)
    qenc = model.encode_queries([queries[0]], batch_size=1)
    denc = model.encode_documents((passages + passages)[:100], batch_size=1)
    rt = []
    for _ in range(5):
        t0 = time.perf_counter()
        model.score(qenc, denc)
        rt.append((time.perf_counter() - t0) * 1000.0)
    out["rerank_p50_ms"] = round(percentile(rt, 0.5), 3)
    q = measure_quality(single, ng, stsb)
    out["quality"] = q
    out["macro_f1"] = q["classifier"]["macro_f1"]
    out["ari"] = q["clustering"]["ari"]
    out["spearman"] = q.get("sts_b_dev", {}).get("spearman")
    if scifact is not None and first_stage is not None:
        idx = {d: i for i, d in enumerate(scifact["corpus_ids"])}
        scores = []
        for qid, qtext, cand in zip(scifact["qids"], scifact["queries"], first_stage):
            qe = model.encode_queries([qtext], batch_size=1)
            de = model.encode_documents([scifact["corpus"][idx[d]] for d in cand], batch_size=1)
            s = np.asarray(model.score(qe, de).combined, dtype=np.float32).reshape(-1)
            scores.append(ndcg_at_10([cand[i] for i in np.argsort(-s)], scifact["qrels"][qid]))
        out["rerank_ndcg10"] = round(float(np.mean(scores)), 4)
    best = {m: max((v[m] for v in quality_for_rule.values() if v.get(m) is not None), default=None)
            for m in ("macro_f1", "ari", "spearman")}
    best["rerank_ndcg10"] = max((v for v in ce_ndcg.values() if v is not None), default=None)
    out["verdict"] = breadbowl_verdict(out, fastest_p50, fastest_ce, best)
    out["not_measured_here"] = ["topics NPMI (#176)", "recommender NDCG@10 (#177)", "anomaly AUROC (#178)"]
    return out


def parse_args(argv: Optional[Sequence[str]] = None):
    here = os.path.dirname(os.path.abspath(__file__))
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out", default=os.path.join(here, "model-gate.json"))
    p.add_argument("--cache-dir", default=None, help="Hugging Face cache directory (default: HF default)")
    p.add_argument("--include-breadbowl", action="store_true",
                   help="Also measure BreadBowl-Embed v1.3. Needs the optional extra; never installed here.")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    result = run(args)
    tmp = args.out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, sort_keys=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, args.out)
    d = result["decision"]
    print("default embedder: %s (%s)" % (d["default_embedder"], d["default_embedder_reason"]))
    print("reranker: %s (%s)" % (d["reranker"], d["reranker_reason"]))
    print("timing: %s" % json.dumps(result["timing"]))
    return 0 if result["timing"]["within_limit"] else 1


if __name__ == "__main__":
    sys.exit(main())
