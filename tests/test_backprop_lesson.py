"""Stage 10 lesson (docs/learn/backprop.html): the browser trainer's loss, gradients and gradient-descent steps on the
lesson model agree with the Python package (transformer.GPT.backward, loss.cross_entropy with a mask)."""
import json
import shutil
import subprocess

import numpy as np
import pytest

from transparent_transformer import paths
from transparent_transformer.loss import cross_entropy
from transparent_transformer.sampling import generate
from transparent_transformer.tokenizer import BPETokenizer
from transparent_transformer.transformer import GPT

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")
CASE = {"question": "What is the weather in Los Angeles?", "answer": " It is sunny and warm in Los Angeles today.", "lr": 0.05, "steps": 5}


def test_browser_backprop_matches_python():
    js = json.loads(subprocess.run(["node", str(paths.ROOT / "tests" / "js" / "check_backprop.js"), json.dumps(CASE)],
                                   capture_output=True, text=True, check=True, timeout=300).stdout)
    tok, model = BPETokenizer.load(paths.TOKENIZER), GPT.load(paths.ALIGNED_MODEL)
    prompt = f"<|user|>{CASE['question']}<|assistant|>"
    ids = tok.encode(prompt + CASE["answer"] + "<|end|>")
    P = len(tok.encode(prompt))
    assert ids == js["ids"] and P == js["P"]
    x, y = np.array([ids[:-1]]), np.array([ids[1:]])
    mask = np.zeros(y.shape); mask[0, P - 1:] = 1                 # the answer tokens only
    losses = []
    for step in range(CASE["steps"] + 1):
        loss, d = cross_entropy(model.forward(x), y, mask)
        losses.append(loss)
        model.backward(d)
        grads = model.gradients()
        if step == 0:
            for k, g in grads.items():
                assert abs(np.linalg.norm(g) - js["norms"][k]) <= 2e-3 * max(1.0, np.linalg.norm(g)), k
        if step < CASE["steps"]:
            model.set_parameters({k: v - CASE["lr"] * grads[k] for k, v in model.parameters().items()})
    assert np.allclose(losses, js["losses"], rtol=2e-3, atol=2e-3), (losses, js["losses"])
    said = tok.decode(generate(model, tok.encode(prompt), max_new_tokens=24, stop_id=tok.special["<|end|>"], temperature=0.0))
    assert said == js["said"] == CASE["answer"]
