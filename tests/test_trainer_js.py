"""docs/trainer.js (the in-browser trainer) must compute exactly what the Python package computes."""
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest

from transparent_transformer import GPT, paths
from transparent_transformer.config import Config
from transparent_transformer.loss import cross_entropy
from transparent_transformer.optimizer import AdamW, clip_gradients, cosine_schedule
from transparent_transformer.tokenizer import BPETokenizer

ROOT = Path(__file__).resolve().parent.parent
CASE_X = None
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")


@pytest.fixture(scope="module")
def case():
    text = (paths.DATA / "pretrain.txt").read_text()[:30000]
    tok = BPETokenizer()
    tok.train(text, 256 + 3 + 60)
    cfg = Config(vocab_size=tok.vocab_size, context_length=16, d_model=16, n_heads=2, n_layers=2, d_ff=64, seed=7)
    model = GPT(cfg)
    ids = np.array(tok.encode(text[:4000]), dtype=np.int64)
    B, T = 3, 16
    x = np.stack([ids[i * 40:i * 40 + T] for i in range(B)]); y = np.stack([ids[i * 40 + 1:i * 40 + T + 1] for i in range(B)])
    c = {"text": text, "vocab_size": tok.vocab_size, "probe": "What is Los Angeles like in summer? It is 88 degrees.",
         "cfg": cfg.to_dict(), "params": {k: v.ravel().tolist() for k, v in model.parameters().items()},
         "x": x.ravel().tolist(), "y": y.ravel().tolist(), "B": B, "steps": 3, "lr": 1e-2}
    # the Python side of the same computation
    opt, py = AdamW(model.parameters(), lr=1e-2), {"loss": [], "gnorm": []}
    for s in range(3):
        loss, dl = cross_entropy(model.forward(x), y)
        model.backward(dl)
        g = model.gradients()
        if s == 0:
            py["grads"] = {k: v.copy() for k, v in g.items()}
        py["loss"].append(loss); py["gnorm"].append(clip_gradients(g, 1.0))
        opt.step(g, lr=cosine_schedule(s, 3, 1e-2))
    py["params"] = {k: v.copy() for k, v in model.parameters().items()}
    py["merges"] = [list(m) for m in tok.merges]; py["encoded"] = tok.encode(c["probe"])
    global CASE_X
    CASE_X = x
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(c, f)
    js = json.loads(subprocess.run(["node", str(ROOT / "tests" / "js" / "check_trainer.js"), f.name],
                                   capture_output=True, text=True, check=True).stdout)
    return py, js


def test_same_tokenizer(case):
    py, js = case
    assert js["merges"] == py["merges"]
    assert js["encoded"] == py["encoded"]


def test_same_loss_and_gradients(case):
    py, js = case
    assert abs(js["loss"][0] - py["loss"][0]) < 1e-5
    for k, g in py["grads"].items():
        scale = max(1e-8, float(np.abs(g).max()))
        assert np.abs(np.array(js["grads"][k]).reshape(g.shape) - g).max() / scale < 1e-3, k


def test_same_weights_after_three_adamw_steps(case):
    py, js = case
    assert np.allclose(js["loss"], py["loss"], atol=1e-4)
    assert np.allclose(js["gnorm"], py["gnorm"], rtol=1e-4)
    for k, p in py["params"].items():
        assert np.abs(np.array(js["params"][k]).reshape(p.shape) - p).max() < 1e-4, k


def test_saved_model_opens_in_python(case):
    import sys
    sys.path.insert(0, str(ROOT / "tools"))
    from import_browser_model import load_json
    py, js = case
    model, tok = load_json(js["exported"])
    assert tok.merges == [tuple(m) for m in py["merges"]]
    logits_py = model.forward(np.array(CASE_X)).ravel()
    assert np.abs(logits_py - np.array(js["logits_after"])).max() < 1e-4


def test_multithreaded_training_matches_one_thread():
    out = json.loads(subprocess.run(["node", str(ROOT / "tests" / "js" / "check_parallel.js")], capture_output=True, text=True, check=True).stdout)
    assert np.allclose(out["loss_one"], out["loss_many"], atol=1e-5)
    assert out["max_param_diff"] < 1e-5
