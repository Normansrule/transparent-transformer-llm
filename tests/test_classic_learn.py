"""Track F, lesson 6: the Python reference (transparent_transformer/classic_learn.py) and its browser twin
(web/public/js/learn.js) must learn the same weights and make the same predictions. Math.exp and Python's exp may
differ in the last bit, so learned real numbers are compared to 1e-9; counts, mistakes and words must match exactly.
Also checks the facts the lesson states."""
import json
import shutil
import subprocess

import pytest

from transparent_transformer import classic_learn as L
from transparent_transformer import paths

NODE = shutil.which("node")
node_only = pytest.mark.skipif(NODE is None, reason="needs Node.js")


def node(js: str):
    pre = 'require("./web/public/js/learn.js"); const L = globalThis.LEARN;'
    return json.loads(subprocess.run([NODE, "-e", pre + js], capture_output=True, text=True, check=True, cwd=paths.ROOT).stdout)


def close(a, b, tol=1e-9):
    if isinstance(a, list):
        return len(a) == len(b) and all(close(x, y, tol) for x, y in zip(a, b))
    return abs(a - b) <= tol


def test_data_and_learning():
    train, test = L.split()
    assert len(train) == 60 and len(test) == 20 and {j for j, _ in test} == set(L.JOBS)
    s = L.softmax_regression()
    assert s["log"][-1]["train"] == 1.0 and s["log"][-1]["test"] > L.perceptron()["log"][-1]["test"]
    n = L.next_word()
    # gradient descent on one-hot inputs finds the counts: each row's chances approach the pair counts
    for a, row in enumerate(n["count"]):
        if sum(row):
            p = L.softmax(n["W"][a])
            assert max(abs(p[k] - row[k] / sum(row)) for k in range(len(row))) < 0.01
    assert n["log"][-1] - n["best"] < 0.05


@node_only
def test_browser_twin():
    js = node("""const p = L.perceptron(), s = L.softmaxRegression(), n = L.nextWord();
      console.log(JSON.stringify({ p: { V: p.V, W: p.W, b: p.b, log: p.log }, s: { W: s.W, b: s.b, log: s.log }, n: { V: n.V, W: n.W, log: n.log, best: n.best, count: n.count },
        w: ["go", "the", "where", "watch"].map(f => L.write(n, f)), r: [1, 2, 3].map(k => L.sample(n, "the", k)) }));""")
    p, s, n = L.perceptron(), L.softmax_regression(), L.next_word()
    assert js["p"] == {"V": p["V"], "W": p["W"], "b": p["b"], "log": p["log"]}
    assert close(js["s"]["W"], s["W"]) and close(js["s"]["b"], s["b"])
    assert [x["train"] for x in js["s"]["log"]] == [x["train"] for x in s["log"]] and [x["test"] for x in js["s"]["log"]] == [x["test"] for x in s["log"]]
    assert close([x["loss"] for x in js["s"]["log"]], [x["loss"] for x in s["log"]])
    assert js["n"]["V"] == n["V"] and js["n"]["count"] == n["count"]
    assert close(js["n"]["W"], n["W"], 1e-8) and close(js["n"]["log"], n["log"]) and close(js["n"]["best"], n["best"])
    assert js["w"] == [L.write(n, f) for f in ["go", "the", "where", "watch"]]
    assert js["r"] == [L.sample(n, "the", k) for k in [1, 2, 3]]


def test_commands_match():
    src = (paths.ROOT / "web/public/js/learn.js").read_text()
    for job, text in L.COMMANDS:
        assert f'["{job}", "{text}"]' in src
