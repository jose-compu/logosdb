"""logos-ml model gate (#200): decision rules and the BreadBowl opt-in guard.

Runs without onnxruntime, scikit-learn or network: heavy imports in the gate are lazy.
"""

import importlib.util
import os
import sys
import types

import pytest

GATE = os.path.join(os.path.dirname(__file__), "..", "..", "logos-ml", "bench", "model_gate.py")


@pytest.fixture()
def gate():
    sys.modules.pop("breadbowl_embed", None)
    spec = importlib.util.spec_from_file_location("logos_ml_model_gate", GATE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_import_does_not_touch_breadbowl(gate):
    assert "breadbowl_embed" not in sys.modules
    args = gate.parse_args([])
    assert args.include_breadbowl is False
    assert gate.maybe_load_breadbowl(args.include_breadbowl) is None
    assert "breadbowl_embed" not in sys.modules


def test_flag_imports_only_an_installed_extra(gate, monkeypatch):
    monkeypatch.setitem(sys.modules, "breadbowl_embed", None)  # simulate "not installed"
    with pytest.raises(SystemExit, match="never installs it"):
        gate.maybe_load_breadbowl(True)
    fake = types.ModuleType("breadbowl_embed")
    monkeypatch.setitem(sys.modules, "breadbowl_embed", fake)
    assert gate.maybe_load_breadbowl(True) is fake


def test_minilm_stays_default_unless_all_three_margins_are_beaten(gate):
    base = {"macro_f1": 0.88, "ari": 0.60, "spearman": 0.86}
    # Beats two of three by more than 0.02: MiniLM stays.
    q = {"all-MiniLM-L6-v2": base, "bge-small-en-v1.5": {"macro_f1": 0.905, "ari": 0.619, "spearman": 0.89}}
    key, reason = gate.select_default(q)
    assert key == "all-MiniLM-L6-v2"
    assert "default kept" in reason
    # Exactly +0.02 is not "more than".
    q["bge-small-en-v1.5"] = {"macro_f1": 0.90, "ari": 0.62, "spearman": 0.88}
    assert gate.select_default(q)[0] == "all-MiniLM-L6-v2"
    q["bge-small-en-v1.5"] = {"macro_f1": 0.91, "ari": 0.63, "spearman": 0.89}
    assert gate.select_default(q)[0] == "bge-small-en-v1.5"
    # Missing MiniLM numbers never promote another model.
    assert gate.select_default({"bge-small-en-v1.5": q["bge-small-en-v1.5"]})[0] == "all-MiniLM-L6-v2"


def test_reranker_rule(gate):
    assert gate.select_reranker({"a": 0.70, "b": 0.72}, 0.65)[0] == "b"
    assert gate.select_reranker({"a": 0.60, "b": 0.64}, 0.65)[0] is None
    assert gate.select_reranker({}, 0.65)[0] is None


def test_breadbowl_pass_never_makes_it_default(gate):
    bb = {"passage_p50_ms": 20.0, "rerank_p50_ms": 1.0, "macro_f1": 0.9, "ari": 0.7,
          "spearman": 0.9, "rerank_ndcg10": 0.8}
    v = gate.breadbowl_verdict(bb, 2.7, 300.0, {"macro_f1": 0.9, "ari": 0.7, "spearman": 0.9,
                                                 "rerank_ndcg10": 0.8})
    assert v["pass"] is True
    assert v["default"] is False
    slow = dict(bb, passage_p50_ms=100.0)
    v = gate.breadbowl_verdict(slow, 2.7, 300.0, {"macro_f1": 0.9, "ari": 0.7, "spearman": 0.9,
                                                   "rerank_ndcg10": 0.8})
    assert any(f.startswith("speed") for f in v["fails"])


def test_percentile_and_ndcg(gate):
    assert gate.percentile([1, 2, 3, 4], 0.5) == 2.5
    assert gate.ndcg_at_10(["a", "x"], {"a": 1}) == 1.0
    assert gate.ndcg_at_10(["x", "a"], {"a": 1}) < 1.0
