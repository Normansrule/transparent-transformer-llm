"""The whole agent, part 1 (transparent_transformer/agent_math.py) and its browser twin (web/public/js/agentmath.js)."""
import json
import math
import shutil
import subprocess

import numpy as np
import pytest

from transparent_transformer import agent_math as A

R = json.load(open(f"{A.ROOT}/artifacts/agent_math.json"))


def test_exp_and_tanh_series_are_accurate():
    x = np.linspace(-30, 30, 20001)
    assert np.max(np.abs(A.xexp(x) / np.exp(x) - 1)) < 1e-15
    assert np.max(np.abs(A.xtanh(x) - np.tanh(x))) < 1e-15


@pytest.mark.parametrize("acts", [[a, a, a] for a in A.ACTS] + [A.WALK, ["sigmoid", "relu", "silu"]])
def test_backward_matches_finite_differences(acts):
    for key in ("xor", "ring"):
        T = A.tasks()[key]
        X, Y = np.array(T["x"]), np.array(T["y"])
        assert A.finite_diff(A.init(3), X, Y, acts) < 1e-8, (key, acts)


def test_output_delta_is_p_minus_y():
    """d/dz of the binary cross-entropy of sigmoid(z) is sigmoid(z) - y, the step the page derives by hand."""
    for z in (-2.0, 0.3, 1.7):
        for y in (0.0, 1.0):
            L = lambda v: y * A.softplus(np.array(-v)) + (1 - y) * A.softplus(np.array(v))
            e = 1e-6
            assert abs((L(z + e) - L(z - e)) / (2 * e) - (1 / (1 + math.exp(-z)) - y)) < 1e-8


def test_walk_is_current_and_solves_xor():
    W = A.walk()
    assert json.dumps(W, sort_keys=True) == json.dumps(R["walk"], sort_keys=True)
    assert W["first"] > 0 and W["loss_trained"] < A.SOLVED
    assert all((p > 0.5) == (y > 0.5) for p, y in zip(W["p_trained"], A.tasks()["xor"]["y"]))


def test_comparison_is_current_and_tells_the_story():
    T = A.tasks()
    fresh = A.train(T["checker"], ["tanh"] * 3, list(range(1, A.SEEDS + 1)))
    assert fresh["loss"].tolist() == R["compare"]["checker"]["tanh"]["loss"]
    solved = lambda k, a: sum(r == len(T[k]["y"]) and l < A.SOLVED for l, r in zip(R["compare"][k][a]["loss"], R["compare"][k][a]["right"]))
    # a linear network can only draw a straight border: AND yes, XOR never
    assert solved("and", "linear") == A.SEEDS and solved("xor", "linear") == 0
    # three sigmoid layers at this learning rate: the slopes (at most 1/4 each) shrink the signal, XOR stays unsolved
    assert solved("xor", "sigmoid") == 0
    assert R["mix"]["linear-linear-linear"]["solved"] == 0
    assert R["mix"]["tanh-leaky-gelu"]["solved"] == A.SEEDS


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_browser_twin_matches_python_bit_for_bit():
    out = json.loads(subprocess.run(["node", f"{A.ROOT}/tests/js/check_agent_math.js"], capture_output=True, text=True, check=True).stdout)
    assert out["labels"] == 0 and out["mismatch"] == []
    assert out["walkGap"] == 0 and out["trainGap"] < 1e-15 and out["cmpGap"] < 1e-15 and out["mixGap"] < 1e-15
    assert out["fd"] < 1e-8
