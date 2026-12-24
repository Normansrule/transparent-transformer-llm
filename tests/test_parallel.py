"""v75: how bigger AIs run (transparent_transformer/parallel.py, web/public/js/parallel.js, parallel.html). Every split
must give the whole model's answer; the browser twin must equal engine.js bit for bit where the arithmetic is the same."""
import json
import math
import shutil
import subprocess

import numpy as np
import pytest

from transparent_transformer import parallel as par, paths

ROOT = paths.ROOT
REC = json.loads((paths.ARTIFACTS / "parallel.json").read_text())


@pytest.fixture(scope="module")
def model():
    return par.load()


def test_tensor_parallel_equals_the_whole(model):
    w, cfg = model
    ids = [765, 87, 362, 262, 278, 279, 259, 598, 559, 63, 766]
    base = par.forward(w, ids, cfg)
    for n in (2, 4):
        assert np.abs(par.forward_tp(w, ids, cfg, n) - base).max() < 1e-12
    assert all(r["ids"] == REC["tp"][0]["ids"] for r in REC["tp"])


def test_pipeline_is_the_same_operations(model):
    w, cfg = model
    ids = list(range(5, 20))
    logits, handoff = par.forward_pp(w, ids, cfg, 1)
    assert np.array_equal(logits, par.forward(w, ids, cfg)) and handoff.shape == (15, cfg["d_model"])


def test_gpipe_matches_the_formula_for_equal_stages():
    for p in (2, 3, 4):
        for m in (1, 2, 8, 16):
            s = par.gpipe([1.0] * p, m)
            assert math.isclose(s["bubble"], (p - 1) / (m + p - 1), abs_tol=1e-12)


def test_paged_decoding_equals_greedy(model):
    w, cfg = model
    assert REC["kv"]["same_as_full"] and REC["kv"]["max_diff"] < 1e-10
    assert REC["kv"]["table"] == list(range(len(REC["kv"]["table"])))


def test_memory_and_batching_by_hand():
    lens = [r["prompt"] + r["gen"] for r in REC["requests"]]
    m = par.memory(lens, REC["cfg"])
    assert m["per_token"] == 2 * 2 * 64 and m["used"] <= m["paged"] < m["contiguous"]
    b = par.batching([3, 1, 1, 1, 2], slots=2)
    assert b["static_steps"] == 3 + 1 + 2 and b["continuous_steps"] == 5
    assert REC["batching"]["continuous_steps"] < REC["batching"]["static_steps"]


def test_data_parallel_gradients_agree():
    for r in REC["dp"]["rows"]:
        assert r["max_diff"] < 1e-6 * r["max_grad"] * 100
    fresh = par.data_parallel(n_seq=4, T=16, workers=(2,))
    assert fresh["rows"][0]["max_diff"] < 1e-5


def test_record_reproduces():
    import io, contextlib
    before = (paths.ARTIFACTS / "parallel.json").read_text()
    with contextlib.redirect_stdout(io.StringIO()):
        par.main()
    assert (paths.ARTIFACTS / "parallel.json").read_text() == before


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_browser_twin():
    out = json.loads(subprocess.run(["node", str(ROOT / "tests/js/check_parallel_lesson.js")], capture_output=True, text=True, check=True, timeout=600).stdout)
    assert out["plain_bitwise"] and out["pp_bitwise"] and out["kv"]["bitwise"]       # same arithmetic, same bits
    assert out["tp"][0]["max_diff"] == 0 and all(0 < t["max_diff"] < 1e-5 for t in out["tp"][1:])   # reordered float32 sums
    assert [t["ids"] for t in out["tp"]] == [t["ids"] for t in REC["tp"]]
    assert out["kv"]["ids"] == REC["kv"]["ids"] and out["kv"]["table"] == REC["kv"]["table"]
    assert [(r["prompt"], r["ids"]) for r in out["requests"]] == [(r["prompt"], r["ids"]) for r in REC["requests"]]
