"""Every step of a small network (transparent_transformer/net_steps.py) and its browser twin (web/public/js/netmath.js)."""
import json
import shutil
import subprocess

import numpy as np
import pytest

from transparent_transformer import net_steps as N


def test_backward_matches_finite_differences_for_every_activation_pair():
    D = N.load_iris()
    X, Y = np.array(D["train"]["x"][:10]), np.array(D["train"]["y"][:10])
    for f1 in N.ACTS:
        for f2 in N.ACTS:
            acts = [f1, f2]
            P = N.init()
            g = N.backward(P, N.forward(P, X, acts), Y, acts)
            for k in P:
                for idx in np.ndindex(P[k].shape):
                    e = 1e-6
                    P[k][idx] += e
                    a = N.loss(N.forward(P, X, acts), Y)
                    P[k][idx] -= 2 * e
                    b = N.loss(N.forward(P, X, acts), Y)
                    P[k][idx] += e
                    assert abs((a - b) / (2 * e) - g[k][idx]) < 1e-7, (acts, k, idx)


def test_record_is_current():
    R = json.load(open(f"{N.ROOT}/artifacts/net_steps.json"))
    fresh = N.record()
    assert json.dumps(R["runs"], sort_keys=True) == json.dumps(json.loads(json.dumps(fresh["runs"])), sort_keys=True)


def test_sgd_beats_full_batch_per_epoch():
    R = json.load(open(f"{N.ROOT}/artifacts/net_steps.json"))
    better = sum(r["sgd"][-1] < r["gd"][-1] for r in R["runs"].values())
    assert better >= 15


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_browser_twin_matches_python():
    out = subprocess.run(["node", f"{N.ROOT}/tests/js/check_net_steps.js", N.ROOT], capture_output=True, text=True, check=True).stdout
    assert json.loads(out)["worst"] < 1e-12
