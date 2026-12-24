"""The Multi-token prediction lesson. mtp.py's second head has the right gradient, self-speculative writing gives
exactly greedy writing's text, the record says what the page says, and the browser's twin (web/public/js/mtp.js on
docs/mtp_models.js) gives the same two-ahead logits and the same passes as Python."""
import json
import shutil
import subprocess

import numpy as np
import pytest

from transparent_transformer import paths, mtp as T, reasoning as R
from transparent_transformer.config import Config
from transparent_transformer.loss import cross_entropy

NODE = shutil.which("node")
REC = paths.ARTIFACTS / "mtp.json"


def _small(seed=3):
    return T.MTPGPT(Config(**{**R.CFG, "d_model": 16, "n_heads": 2, "d_ff": 32}, seed=seed))


def test_second_head_gradient():
    model, rng = _small(), np.random.default_rng(0)
    x, y, m, y2, m2 = T.batch(rng, 2, 40)

    def loss():
        l1, l2 = model.forward2(x)
        return cross_entropy(l1, y, m)[0] + T.LAMBDA * cross_entropy(l2, y2, m2)[0]

    l1, l2 = model.forward2(x)
    model.backward2(cross_entropy(l1, y, m)[1], T.LAMBDA * cross_entropy(l2, y2, m2)[1])
    grads = model.gradients()
    for name in ("mtp.mlp.up.W", "mtp.ln.g", "embed.tok", "block0.attn.qkv.W", "block1.mlp.down.W"):
        if name not in grads:
            continue
        p, g = model.parameters()[name], grads[name]
        for idx in [tuple(rng.integers(0, s) for s in p.shape) for _ in range(3)]:
            old = p[idx]
            p[idx] = old + 1e-5; up = loss()
            p[idx] = old - 1e-5; dn = loss()
            p[idx] = old
            assert (up - dn) / 2e-5 == pytest.approx(g[idx], rel=1e-3, abs=1e-7), name


def test_two_ahead_targets():
    x, y, m, y2, m2 = T.batch(np.random.default_rng(1), 4, 40)
    assert (y2[:, :-1] == y[:, 1:]).all() and (m2[:, :-1] == m[:, 1:]).all() and not m2[:, -1].any()


def test_speculate_equals_greedy_even_untrained():
    model = _small(7)
    for p in ([1, 0], [1, 1, 0, 1], [0, 1, 1, 0, 1, 0, 1]):
        text, passes = T.speculate(model, p)
        assert text == R.greedy(model, R.prompt(p, "working")) and 1 <= passes <= len(text)


@pytest.mark.skipif(not REC.exists(), reason="run python -m transparent_transformer.mtp first")
def test_record_claims():
    rec = json.loads(REC.read_text())
    inside = [str(k) for k in range(rec["train_k"][0], rec["train_k"][1] + 1)]
    for run in rec["runs"]:
        assert all(run["results"][k]["accuracy"] == 1.0 for k in inside)
        if run["kind"] == "mtp":
            for k in inside:                       # every guess kept: 2n + 2 tokens in n + 2 passes
                r, n = run["results"][k], len(rec["tests"][k])
                assert r["tokens"] == n * (2 * int(k) + 2) and r["passes"] == n * (int(k) + 2)
    first = {(r["kind"], r["seed"]): next(c["step"] for c in r["curve"] if np.mean([c["acc"][k] for k in inside]) >= 0.99) for r in rec["runs"]}
    assert all(first[("mtp", s)] < first[("next", s)] for s in T.SEEDS)   # the page says so, for these two runs only


@pytest.mark.skipif(NODE is None or not (paths.ROOT / "docs" / "mtp_models.js").exists() or not (T.DIR / "mtp_0.npz").exists(), reason="needs Node.js, docs/mtp_models.js and artifacts/mtp/mtp_0.npz (python tools/unpack_models.py)")
def test_browser_heads_and_passes_like_python():
    model = T.MTPGPT.load(T.DIR / "mtp_0.npz")
    lists = ["1101", "0110101", "101101101011"]
    js = f"""
const fs = require("fs"), w = {{}}; w.Trainer = require("./docs/trainer.js");
new Function("window", fs.readFileSync("docs/mtp_models.js", "utf8"))(w);
new Function("window", fs.readFileSync("web/public/js/reason.js", "utf8"))(w);
new Function("window", fs.readFileSync("web/public/js/mtp.js", "utf8"))(w);
const R = w.REASON, M = w.MTP.load(w.MTPDATA.models.mtp);
console.log(JSON.stringify({json.dumps(lists)}.map(p => {{
  const ids = R.enc(R.prompt(p, "working")), h = w.MTP.heads(M, ids), s = w.MTP.speculate(M, p);
  return [h.next(ids.length - 1), h.ahead(ids.length - 1), s.text, s.passes.length];
}})));"""
    got = json.loads(subprocess.run([NODE, "-e", js], capture_output=True, text=True, check=True, cwd=paths.ROOT).stdout)
    for p, (nx, ah, text, passes) in zip(lists, got):
        q = [int(c) for c in p]
        l1, l2 = model.forward2(np.array([R.encode(R.prompt(q, "working"))]))
        assert nx == pytest.approx(l1[0, -1].tolist(), abs=2e-3) and ah == pytest.approx(l2[0, -1].tolist(), abs=2e-3)
        assert (text, passes) == T.speculate(model, q)
