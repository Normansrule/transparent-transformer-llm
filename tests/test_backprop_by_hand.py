"""Stage 7 by hand: the classic worked example matches the GeeksforGeeks article's numbers, the tape (our tiny
GradientTape) gives the same gradients as the hand-written delta formulas and as wiggling each weight, and, when
TensorFlow is installed, the same gradients as TensorFlow's GradientTape."""
import importlib.util
import json

import numpy as np
import pytest

from transparent_transformer import backprop_by_hand as bh
from transparent_transformer import paths


def test_classic_example_matches_the_article():
    f = bh.classic_by_formula()
    for k, v in bh.ARTICLE.items():
        if k in f:
            digits = len(str(v).split(".")[1])                      # the article cuts numbers off after a few decimals
            tol = 10 ** -digits + (2e-4 if k in ("w12", "w22", "delta4") else 0)   # and used delta4 = -0.0080 onwards
            if k == "y3":
                tol = 2e-4        # the article prints 0.5522; sigmoid(0.21) = 0.55231, so 0.5523: a slip in its last digit
            assert abs(f[k] - v) <= tol + 1e-9, (k, f[k], v)


def test_tape_equals_the_delta_formulas():
    f, t = bh.classic_by_formula(), bh.classic_by_tape()
    for k in ("w11", "w21", "w12", "w22", "w13", "w23"):
        assert abs(f[k] - t[k]) < 1e-12, k
    # the gradient of 1/2 (target - y)^2 is minus the article's delta times the input
    assert abs(t["grad_W2"][0][0] - (-f["delta5"] * f["y3"])) < 1e-12


def test_tape_equals_wiggling_each_weight():
    Xtr, ytr, _, _ = bh.load_iris()
    X, y, w = Xtr[:20], ytr[:20], bh.iris_init(1)
    tape = bh.Tape()
    params, _, loss = bh.iris_forward(tape, w, X, y)
    grads = dict(zip(params, tape.gradient(loss, list(params.values()))))
    rng = np.random.default_rng(0)
    for name in w:
        for _ in range(4):
            idx = tuple(rng.integers(0, s) for s in w[name].shape)
            plus, minus = {k: v.copy() for k, v in w.items()}, {k: v.copy() for k, v in w.items()}
            plus[name][idx] += 1e-6; minus[name][idx] -= 1e-6
            num = (bh.iris_forward(bh.Tape(), plus, X, y)[2].value - bh.iris_forward(bh.Tape(), minus, X, y)[2].value) / 2e-6
            assert abs(num - grads[name][idx]) < 1e-6, (name, idx)


def test_tensor_vocabulary():
    t = bh.Tensor(np.zeros((2, 3, 4)), "x")
    assert (t.rank, t.shape, str(t.dtype)) == (3, (2, 3, 4), "float64")
    assert bh.Tape().variable([1.0]).trainable and not bh.Tape().constant([1.0]).trainable


def test_iris_learns():
    r = bh.iris_train(epochs=300)
    assert r["curve"][-1][1] < r["curve"][0][1] / 5 and r["test_accuracy"] >= 0.9


@pytest.mark.skipif(importlib.util.find_spec("tensorflow") is None, reason="TensorFlow not installed (optional)")
def test_same_gradients_as_tensorflow():
    import tensorflow as tf
    x, W1, W2 = tf.constant(bh.X), tf.Variable(bh.W1), tf.Variable(bh.W2)
    with tf.GradientTape() as tape:
        loss = 0.5 * tf.reduce_sum((bh.TARGET - tf.sigmoid(tf.sigmoid(x @ W1) @ W2)) ** 2)
    g1, g2 = tape.gradient(loss, [W1, W2])
    t = bh.classic_by_tape()
    assert np.allclose(g1.numpy(), t["grad_W1"], atol=1e-12) and np.allclose(g2.numpy(), t["grad_W2"], atol=1e-12)


def test_recorded_tensorflow_check():
    """The result of tools/check_with_tensorflow.py, kept in the repository: agreement to machine precision."""
    f = paths.ARTIFACTS / "tensorflow_check.json"
    if not f.exists():
        pytest.skip("run tools/check_with_tensorflow.py")
    r = json.loads(f.read_text())
    assert r["classic"]["max_difference"] < 1e-12 and r["iris_first_step"]["max_gradient_difference"] < 1e-12
    assert abs(r["iris_after_1000_steps"]["loss_tensorflow"] - r["iris_after_1000_steps"]["loss_tape"]) < 1e-9


@pytest.mark.skipif(__import__("shutil").which("node") is None, reason="needs Node.js")
def test_math_lab_page_computes_the_same_numbers():
    """docs/math.html's 'backpropagation by hand' lab runs the function between its BP221 markers; run it in Node."""
    import subprocess
    src = (paths.ROOT / "docs" / "math.html").read_text()
    fn = src[src.index("// BP221-BEGIN"):src.index("// BP221-END")]
    script = fn + "\nconsole.log(JSON.stringify(bp221({x1:0.35,x2:0.7,t:0.5,lr:1,w:{w11:0.2,w21:0.2,w12:0.3,w22:0.3,w13:0.3,w23:0.9}})));"
    js = json.loads(subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True).stdout)
    f = bh.classic_by_formula()
    for k_js, k_py in (("y3", "y3"), ("y4", "y4"), ("y5", "y5"), ("err", "error"), ("d5", "delta5"), ("d3", "delta3"), ("d4", "delta4")):
        assert abs(js[k_js] - f[k_py]) < 1e-12, k_js
    for k in ("w11", "w21", "w12", "w22", "w13", "w23"):
        assert abs(js["nw"][k] - f[k]) < 1e-12, k
