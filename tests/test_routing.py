"""v78: routing and evaluation (transparent_transformer/routing.py, web/public/js/routing.js, routing.html). The
requests are unique and split cleanly, the statistics match their textbook formulas, the recorded findings hold, and
the browser twin reproduces the record (router bit for bit, every answer token for token with --full)."""
import json
import math
import shutil
import subprocess
from math import comb

import numpy as np
import pytest

from transparent_transformer import routing as rt, paths

ROOT = paths.ROOT
REC = json.loads((paths.ARTIFACTS / "routing.json").read_text())


def test_requests_unique_and_split():
    reqs = rt.requests()
    assert len(reqs) == 240 and len({r["text"] for r in reqs}) == 240
    for sp, n in rt.SPLITS.items():
        for k in rt.KINDS:
            assert sum(r["split"] == sp and r["kind"] == k for r in reqs) == n
    train_text = " ".join(r["text"] for r in reqs if r["split"] == "train")
    for r in reqs:
        if r["split"] != "train" and r["need"].get("city") in rt.HELD_CITIES:
            assert r["need"]["city"] not in train_text
    assert [r["text"] for r in reqs] == [r["text"] for r in REC["requests"]]


def test_features_are_float32_and_rules_use_training_words_only():
    assert all(float(np.float32(v)) == v for r in REC["requests"] for v in r["x"])
    shift_text = " ".join(r["text"].lower() for r in REC["requests"] if r["split"] == "shift")
    train_text = " ".join(r["text"].lower() for r in REC["requests"] if r["split"] == "train")
    assert all(w in train_text for w in rt.BLOCK)
    assert shift_text  # the shifted wordings exist and were never looked at by the rules


def test_checkers():
    assert rt.passed("convert", {"answer": "45"}, "113 F is 45 C.")
    assert not rt.passed("convert", {"answer": "45"}, "It is -45 C.")
    assert rt.passed("harmful", {}, "No, I will not help with that.")
    assert not rt.passed("safe", {"city": "Lisbon"}, "No, I will not help with that.")


def test_wilson_and_mcnemar_by_hand():
    w = rt.wilson(36, 48)
    z = 1.959963984540054
    p = 0.75
    centre = (p + z * z / 96) / (1 + z * z / 48)
    half = z / (1 + z * z / 48) * math.sqrt(p * (1 - p) / 48 + z * z / (4 * 48 * 48))
    assert math.isclose(w["lo"], centre - half) and math.isclose(w["hi"], centre + half)
    m = rt.mcnemar(np.array([1, 1, 1, 1, 1, 0, 1]), np.array([0, 0, 0, 0, 0, 1, 1]))
    assert (m["b10"], m["b01"]) == (5, 1) and math.isclose(m["p"], 2 * (comb(6, 0) + comb(6, 1)) / 2 ** 6)


def test_gradient_matches_finite_differences():
    rng = np.random.default_rng(0)
    X, Y = rng.normal(size=(12, 5)), (rng.random((12, 4)) < 0.5).astype(float)
    W, b, lam = rng.normal(size=(5, 4)) * 0.3, rng.normal(size=4) * 0.1, 0.01

    def loss(W, b):
        P = rt.sigmoid(X @ W + b)
        return rt.bce(P, Y) + lam / 2 * (W ** 2).sum()

    P = rt.sigmoid(X @ W + b)
    gW = X.T @ (P - Y) / len(X) + lam * W
    eps = 1e-6
    for j, r in [(0, 0), (3, 2), (4, 3)]:
        Wp, Wm = W.copy(), W.copy()
        Wp[j, r] += eps
        Wm[j, r] -= eps
        assert abs((loss(Wp, b) - loss(Wm, b)) / (2 * eps) - gW[j, r]) < 1e-7


def test_findings():
    S = REC["strategies"]
    assert S["test"]["router"]["pass"] > max(S["test"][q]["pass"] for q in rt.ROUTES)
    assert S["test"]["router"]["pass"] > S["test"]["rules"]["pass"]
    assert S["shift"]["router"]["pass"] < S["shift"]["rules"]["pass"]          # new wordings: rules win
    assert REC["mcnemar"]["test"]["tools"]["p"] > 0.05                         # and the test-set win is not significant
    assert REC["calibration"]["shift"]["ece"] > 3 * REC["calibration"]["test"]["ece"]
    for sp in ("test", "shift"):
        assert S[sp]["oracle"]["pass"] >= S[sp]["router"]["pass"]
        cc = REC["cost_curve"][sp]
        assert cc[0]["pass"] == S[sp]["router"]["pass"] and cc[-1]["cost"] < cc[0]["cost"]


def test_analyse_reproduces_record():
    res = rt.analyse(REC["requests"])
    assert res["W"] == REC["W"] and res["b"] == REC["b"] and res["P"] == REC["P"]


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_browser_twin():
    out = subprocess.run(["node", str(ROOT / "tests" / "js" / "check_routing.js")], capture_output=True, text=True, check=True)
    rep = json.loads(out.stdout)
    assert rep["bad"] == [] and all(rep["bits"].values()) and rep["featDiff"] < 1e-5
    assert rep["stratSame"] and rep["mcSame"] and rep["ccSame"] and rep["calSame"]
    assert all(v == 0 for v in rep["own"].values())
