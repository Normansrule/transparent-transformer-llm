"""Lesson C1, neurons that learn logic (transparent_transformer/logic_gates.py, docs/learn/gates.html): the networks
reach every row of their truth tables, one neuron cannot do XOR, the backward pass matches finite differences, the
shipped data is exactly what the code produces, and the browser's gates.js retrains to Python's numbers."""
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from transparent_transformer import logic_gates as lg

ROOT = Path(__file__).resolve().parent.parent
node = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")


def shipped() -> dict:
    s = lg.OUT.read_text(encoding="utf-8")
    return json.loads(s[s.index("{"):s.rindex("}") + 1])


def test_truth_tables():
    X, Y = lg.table(2, lambda a, b: [a ^ b])
    assert X.tolist() == [[0, 0], [0, 1], [1, 0], [1, 1]] and Y.ravel().tolist() == [0, 1, 1, 0]
    X, Y = lg.table(4, lg.add2)
    for x, y in zip(X.astype(int), Y.astype(int)):
        assert (2 * x[0] + x[1]) + (2 * x[2] + x[3]) == 4 * y[0] + 2 * y[1] + y[2]


def test_backward_pass_matches_finite_differences():
    for key, _, ins, outs, hidden, fn, *_ in lg.NETWORKS:
        X, Y = lg.table(len(ins), fn)
        assert lg.gradient_check(lg.init([len(ins), *hidden, len(outs)], 3), X, Y) < 1e-5, key


def test_no_single_line_computes_xor():
    """Brute force over a grid of weights, as in math/verify.py: no (w1, w2, b) puts XOR's rows on the right sides."""
    X, Y = lg.table(2, lambda a, b: [a ^ b])
    g = np.linspace(-4, 4, 41)
    w1, w2, b = np.meshgrid(g, g, g, indexing="ij")
    out = (w1[..., None] * X[:, 0] + w2[..., None] * X[:, 1] + b[..., None]) > 0
    assert not np.any(np.all(out == (Y[:, 0] > 0.5), axis=-1))


def close(a, b, tol=1e-8, where="data"):
    """Same structure, same strings and whole numbers, floats equal to tol (other NumPy builds may sum in another order)."""
    if isinstance(a, dict):
        assert a.keys() == b.keys(), where
        for k in a:
            close(a[k], b[k], tol, f"{where}.{k}")
    elif isinstance(a, list):
        assert len(a) == len(b), where
        for i, (x, y) in enumerate(zip(a, b)):
            close(x, y, tol, f"{where}[{i}]")
    elif isinstance(a, float) or isinstance(b, float):
        assert abs(a - b) <= tol * max(1.0, abs(a), abs(b)), (where, a, b)
    else:
        assert a == b, (where, a, b)


def test_shipped_data_is_what_the_code_produces():
    """Retrains every network and reruns the seed sweep (about 40 s): every number must match the shipped file."""
    close(lg.build(), shipped())
    built = ROOT / "docs" / "learn" / "data" / "gates.js"
    assert built.read_text(encoding="utf-8") == lg.OUT.read_text(encoding="utf-8"), "run: cd web && npm run build"


def test_results_the_lesson_states():
    d = {n["key"]: n for n in shipped()["networks"]}
    for k, n in d.items():
        if k == "xor1":
            assert n["correct"] < n["rows"] and abs(n["final_loss"] - np.log(2)) < 1e-3     # stuck at ln 2: 0.5 everywhere
        else:
            assert n["correct"] == n["rows"] and n["final_loss"] < 0.01, k
        assert n["n_params"] == sum((a + 1) * b for a, b in zip(n["sizes"][:-1], n["sizes"][1:]))
    assert d["add2"]["sizes"] == [4, 8, 8, 3] and d["add2"]["n_params"] == 139
    assert d["xor"]["unit_gates"][-1] == ["a XOR b"] and all(g for g in d["xor"]["unit_gates"][0])
    s = shipped()["sweep"]
    assert s["xor_2_4_1"] >= s["xor_2_2_1"]                 # the wider network is easier to train


@node
def test_browser_trainer_reproduces_python():
    out = json.loads(subprocess.run(["node", str(ROOT / "tests" / "js" / "check_course.js")], capture_output=True, text=True, check=True, timeout=300).stdout)
    d = {n["key"]: n for n in shipped()["networks"]}
    for k, g in out["gates"].items():
        assert g["weights"] < 1e-10 and g["loss"] < 1e-12 and g["curve"] < 1e-12, (k, g)
        assert g["activations"] < 1e-12 and g["boundary"] < 1e-12, (k, g)
        assert g["correct"] == d[k]["correct"] and abs(g["trace_loss"] - d[k]["final_loss"]) < 1e-12
        assert g["trace_ops"] == 2 + 4 * (len(d[k]["sizes"]) - 1)
