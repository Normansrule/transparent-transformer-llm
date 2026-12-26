"""v81 "Every unit" on the Centurion page (web/public/js/units.js, drawn by cent-units.js).

1. The starter network (2 -> 4 -> 5 -> 3, sigmoid hidden units, softmax, full-batch gradient descent on iris petal
   length and width) is trained again here in NumPy from the same mulberry32 start; every weight and bias must match
   the browser's to 1e-9 (Math.exp and NumPy's exp may differ in the last bit), and so must the accuracies.
2. The twin's unit view: the recomputed sums agree with the model's own trace, a dense unit's z is the sum of its
   listed inputs times weights, the output unit's chances sum to 1 and pick what the logits pick, and the only
   stages with a bias are the ones the page names (the twin has no bias vectors in its linear maps).
3. v82, the backward pass (tests/js/check_slopes.js): the starter's slopes for one flower against NumPy; the twin's
   unit slopes against grad.js's tape (the chain rule around every norm, the feed-forward gates, the routers, the head),
   the tape against finite differences on the loss, and one step of gradient descent lowering the loss.
"""
import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="needs node")


@pytest.fixture(scope="module")
def out():
    r = subprocess.run(["node", str(ROOT / "tests" / "js" / "check_units.js")], capture_output=True, text=True, check=True, timeout=600)
    return json.loads(r.stdout)


def mulberry32(a):
    def r():
        nonlocal a
        a = (a + 0x6D2B79F5) & 0xFFFFFFFF
        t = a
        t = ((t ^ (t >> 15)) * (1 | t)) & 0xFFFFFFFF
        t = ((t + (((t ^ (t >> 7)) * (61 | t)) & 0xFFFFFFFF)) ^ t) & 0xFFFFFFFF
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296
    return r


def iris():
    rows = [l.split(",") for l in (ROOT / "data" / "iris.csv").read_text().strip().split("\n")[1:]]
    X = np.array([[float(r[2]), float(r[3])] for r in rows]); y = np.array([int(r[4]) for r in rows]); split = np.array([r[5].strip() for r in rows])
    tr = split == "train"
    mu = X[tr].mean(0); sd = X[tr].std(0)                                       # population sd, as in units.js
    Z = (X - mu) / sd
    return Z[tr], y[tr], Z[~tr], y[~tr], mu, sd


# v83: the hidden activations of units.js, and each one's slope da/dz from z and a
ACT = {
    "sigmoid": (lambda z: 1 / (1 + np.exp(-z)), lambda z, a: a * (1 - a)),
    "tanh": (np.tanh, lambda z, a: 1 - a * a),
    "relu": (lambda z: np.where(z > 0, z, 0.0), lambda z, a: (z > 0).astype(float)),
    "leaky": (lambda z: np.where(z > 0, z, 0.01 * z), lambda z, a: np.where(z > 0, 1.0, 0.01)),
    # v85: GELU in Hendrycks and Gimpel's tanh form, and SiLU
    "gelu": (lambda z: 0.5 * z * (1 + np.tanh(np.sqrt(2 / np.pi) * (z + 0.044715 * z ** 3))),
             lambda z, a: 0.5 * (1 + np.tanh(np.sqrt(2 / np.pi) * (z + 0.044715 * z ** 3))) + 0.5 * z * (1 - np.tanh(np.sqrt(2 / np.pi) * (z + 0.044715 * z ** 3)) ** 2) * np.sqrt(2 / np.pi) * (1 + 3 * 0.044715 * z ** 2)),
    "silu": (lambda z: z / (1 + np.exp(-z)), lambda z, a: (1 / (1 + np.exp(-z))) * (1 + z * (1 - 1 / (1 + np.exp(-z))))),
}


def py_train(cfg):
    sizes, seed, lr, epochs = cfg["sizes"], cfg["seed"], cfg["lr"], cfg["epochs"]
    acts = cfg.get("acts") or ["sigmoid"] * (len(sizes) - 2)
    he = cfg.get("init") == "he"
    r = mulberry32(seed); W = []; b = []
    for l in range(len(sizes) - 1):
        a = np.sqrt(6 / sizes[l]) if he else np.sqrt(6 / (sizes[l] + sizes[l + 1]))
        W.append(np.array([[(2 * r() - 1) * a for _ in range(sizes[l + 1])] for _ in range(sizes[l])])); b.append(np.zeros(sizes[l + 1]))
    Xtr, ytr, Xte, yte, mu, sd = iris()
    n = len(Xtr)

    def fwd(X):
        A = [X]; Z = [None]
        for l in range(len(W)):
            z = A[-1] @ W[l] + b[l]; Z.append(z)
            if l + 1 < len(W):
                A.append(ACT[acts[l]][0](z))
            else:
                e = np.exp(z - z.max(1, keepdims=True)); A.append(e / e.sum(1, keepdims=True))
        fwd.Z = Z
        return A

    for _ in range(epochs):
        A = fwd(Xtr); Z = fwd.Z
        d = A[-1].copy(); d[np.arange(n), ytr] -= 1; d /= n
        for l in range(len(W) - 1, -1, -1):
            gW = A[l].T @ d; gb = d.sum(0)
            if l > 0:
                d = (d @ W[l].T) * ACT[acts[l - 1]][1](Z[l], A[l])
            W[l] -= lr * gW; b[l] -= lr * gb
    acc = lambda X, y: float((fwd(X)[-1].argmax(1) == y).mean())
    return W, b, acc(Xtr, ytr), acc(Xte, yte), mu, sd


def test_starter_trains_the_same_in_python(out):
    st = out["starter"]
    W, b, tr, te, mu, sd = py_train(st["cfg"])
    assert np.allclose(mu, st["mu"], atol=1e-12) and np.allclose(sd, st["sd"], atol=1e-12)
    for l in range(len(W)):
        assert np.abs(W[l] - np.array(st["P"]["W"][l])).max() < 1e-9, l
        assert np.abs(b[l] - np.array(st["P"]["b"][l])).max() < 1e-9, l
    last = st["log"][-1]
    assert last["e"] == st["cfg"]["epochs"] and abs(last["train"] - tr) < 1e-12 and abs(last["test"] - te) < 1e-12
    assert te >= 0.9                                                            # the build stops below this too


def test_twin_units_match_the_trace(out):
    for t in out["twin"]:
        assert t["worst"] < 1e-4, t["worst"]
        assert abs(t["a0"]["z"] - t["a0"]["sum"]) < 1e-9
        assert abs(t["psum"] - 1) < 1e-9 and t["outTop"] == t["logitsTop"]
        assert t["steps"] > 1200 and t["units"] > 40000
        assert len(t["chosen"]) == 2


def test_only_the_named_stages_have_a_bias(out):
    allowed = re.compile(r"^(L\d+\.(z|conf|halt\d|ver|pass\d))$")
    for t in out["twin"]:
        for sid in t["biased"]:
            assert allowed.match(sid) or re.match(r"^L\d+\.r$", sid), sid
        assert any(s.endswith(".conf") for s in t["biased"]) and any(".halt" in s for s in t["biased"]) and any(s.endswith(".ver") for s in t["biased"])
    # the twin's weights: no bias vectors in its linear maps; the only named bias is the verifier head's
    assert [n for n in out["names"] if re.search(r"\.(b|bias)$", n)] == ["verifier.b"]


def test_page_has_the_units_section():
    html = (ROOT / "docs" / "learn" / "centurion.html").read_text(encoding="utf-8")
    for needle in ['id="units"', 'id="un-svg"', 'id="ua-map"', "js/units.js", "js/cent-units.js", "Every unit", 'id="ua-grad"', 'id="un-grad"', "Run it backward", 'id="un-arch"', 'id="un-race"', "Race the activations", 'id="ua-live"', "Train it live"]:
        assert needle in html, needle
    for f in ["units.js", "cent-units.js"]:
        assert (ROOT / "docs" / "learn" / "js" / f).read_text(encoding="utf-8") == (ROOT / "web" / "public" / "js" / f).read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def slopes():
    r = subprocess.run(["node", str(ROOT / "tests" / "js" / "check_slopes.js")], capture_output=True, text=True, check=True, timeout=900)
    return json.loads(r.stdout)


def test_starter_slopes_match_numpy(slopes):
    st = slopes["starter"]; W = [np.array(m) for m in st["P"]["W"]]; b = [np.array(v) for v in st["P"]["b"]]; x = np.array(st["x"])
    for run in st["runs"]:
        A = [x]; Z = [None]
        for l in range(len(W)):
            z = A[-1] @ W[l] + b[l]; Z.append(z)
            A.append(1 / (1 + np.exp(-z)) if l + 1 < len(W) else np.exp(z - z.max()) / np.exp(z - z.max()).sum())
        y = run["y"]; d = A[-1].copy(); d[y] -= 1
        assert abs(run["loss"] + np.log(A[-1][y])) < 1e-12
        for l in range(len(W) - 1, -1, -1):
            assert np.abs(np.array(run["dz"][l + 1]) - d).max() < 1e-12
            assert np.abs(np.array(run["gW"][l]) - np.outer(A[l], d)).max() < 1e-12 and np.abs(np.array(run["gb"][l]) - d).max() < 1e-12
            da = W[l] @ d
            assert np.abs(np.array(run["da"][l]) - da).max() < 1e-12
            d = da * A[l] * (1 - A[l])
        assert run["after"] < run["loss"]                                       # one step on this flower helps it


def test_twin_slopes_follow_the_tape(slopes):
    for r in slopes["twin"]:
        for k, v in r["worst"].items():
            assert v < 1e-6, (r["t"], r["passes"], k, v)
        assert r["withSlope"] > 40000 and len(r["zero"]) == 5                  # only the side heads get exactly 0
        assert all(re.search(r"\.(conf|halt\d|ver)$", z) for z in r["zero"])


def test_twin_tape_against_finite_differences(slopes):
    for r in slopes["twin"]:
        for f in r["fd"]:
            assert f["rel"] < 0.05, f


def test_one_step_lowers_the_loss(slopes):
    for r in slopes["twin"]:
        assert all(s["after"] < s["before"] for s in r["steps"]), r["steps"]


def test_other_shapes_and_activations_train_the_same_in_python(out):
    """v83: tanh, ReLU and leaky ReLU layers of other sizes, trained by units.js and again by NumPy from the same seed."""
    assert len(out["custom"]) == 5 and {"gelu", "silu"} <= {a for c in out["custom"] for a in c["acts"]}
    for c in out["custom"]:
        W, b, tr, te, _, _ = py_train(c)
        for l in range(len(W)):
            assert W[l].shape == np.array(c["P"]["W"][l]).shape
            assert np.abs(W[l] - np.array(c["P"]["W"][l])).max() < 1e-8, (c["sizes"], l)
            assert np.abs(b[l] - np.array(c["P"]["b"][l])).max() < 1e-8, (c["sizes"], l)
        last = c["log"][-1]
        assert abs(last["train"] - tr) < 1e-12 and abs(last["test"] - te) < 1e-12, c["sizes"]
        assert c["P"]["acts"] == c["acts"]


def test_other_activations_backprop_matches_numpy(out):
    for c in out["custom"]:
        W = [np.array(m) for m in c["P"]["W"]]; b = [np.array(v) for v in c["P"]["b"]]; bk = c["back"]
        A = [np.array(c["x"])]; Z = [None]
        for l in range(len(W)):
            z = A[-1] @ W[l] + b[l]; Z.append(z)
            A.append(ACT[c["acts"][l]][0](z) if l + 1 < len(W) else np.exp(z - z.max()) / np.exp(z - z.max()).sum())
        d = A[-1].copy(); d[bk["y"]] -= 1
        assert abs(bk["loss"] + np.log(A[-1][bk["y"]])) < 1e-12
        for l in range(len(W) - 1, -1, -1):
            assert np.abs(np.array(bk["dz"][l + 1]) - d).max() < 1e-12, (c["sizes"], l)
            assert np.abs(np.array(bk["gW"][l]) - np.outer(A[l], d)).max() < 1e-12
            da = W[l] @ d
            assert np.abs(np.array(bk["da"][l]) - da).max() < 1e-12
            if l > 0:
                d = da * ACT[c["acts"][l - 1]][1](Z[l], A[l])


def test_dead_share_and_race(out):
    for c in out["custom"]:
        assert len(c["share"]) == len(c["sizes"]) - 2 and all(0 <= v <= 1 for row in c["share"] for v in row)
    r = out["race"]
    assert set(r) == {"sigmoid", "tanh", "relu", "leaky", "gelu", "silu"}
    assert all(v < 1e-8 for v in out["slopeFD"].values()), out["slopeFD"]
    assert abs(r["sigmoid"]["loss"] - out["starter"]["log"][-1]["loss"]) < 1e-12   # the sigmoid racer is the default network
    assert all(v["test"] >= 0.9 for v in r.values())


@pytest.fixture(scope="module")
def live():
    r = subprocess.run(["node", str(ROOT / "tests" / "js" / "check_live.js")], capture_output=True, text=True, check=True, timeout=600)
    return json.loads(r.stdout)


def test_live_text_loss_is_the_mean_cross_entropy(live):
    """v84: training on the whole text uses the mean of the rows' cross-entropies, and its slopes match finite differences."""
    assert abs(live["gloss"] - live["mean"]) < 1e-6
    assert len(live["fd"]) == 3 and all(f["rel"] < 0.05 for f in live["fd"]), live["fd"]


def test_live_steps_lower_the_loss_and_undo_exactly(live):
    s = live["steps"]
    assert all(s[k]["text"] < s[k - 1]["text"] for k in range(1, len(s)))
    assert all(abs(s[k]["gloss"] - s[k - 1]["text"]) < 1e-6 for k in range(1, len(s)))   # each step's loss is the last one's text loss
    assert live["restored"] and live["back"] == live["mean"]                              # back to the trained weights, bit for bit
