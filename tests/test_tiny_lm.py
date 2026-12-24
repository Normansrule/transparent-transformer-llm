"""The tiny language model (transparent_transformer/tiny_lm.py) and its browser twin (web/public/js/slm.js)."""
import json
import shutil
import subprocess

import numpy as np
import pytest

from transparent_transformer import tiny_lm as T

ROOT = T.ROOT


def test_backward_matches_finite_differences():
    tok = T.Tokenizer("bpe")
    P = T.init(tok.size, seed=5)
    s = tok.encode(T.LINES[2])
    G = T.backward(P, T.forward(P, s[:-1]), s[1:])
    rng = np.random.default_rng(1)
    worst = 0.0
    for k in P:
        for _ in range(4):
            i = tuple(int(rng.integers(0, n)) for n in P[k].shape)
            e = 1e-6
            P[k][i] += e
            a = T.loss(T.forward(P, s[:-1]), s[1:])
            P[k][i] -= 2 * e
            b = T.loss(T.forward(P, s[:-1]), s[1:])
            P[k][i] += e
            worst = max(worst, abs((a - b) / (2 * e) - G[k][i]))
    assert worst < 1e-7


def test_tokenizers_round_trip_and_sao_paulo():
    for kind in T.ENCODINGS:
        tok = T.Tokenizer(kind)
        for line in T.LINES:
            assert tok.decode(tok.encode(line)) == line
    # "ã" is one character but two UTF-8 bytes
    assert len(T.Tokenizer("byte").encode("são")) == len(T.Tokenizer("char").encode("são")) + 1


def test_shipped_models_answer_and_match_record():
    data, M = T.load_models()
    R = json.load(open(f"{ROOT}/artifacts/tiny_lm.json"))
    assert data["cfg"] == T.CFG and data["lines"] == T.LINES
    for kind in T.ENCODINGS:
        tok = T.Tokenizer(kind)
        assert data["models"][kind]["pieces"] == tok.pieces
        rec = R["enc"][kind]
        assert all(a["right"] for a in rec["answers"])
        ex = rec["example_ids"]
        for name in ("untrained", "trained"):
            C = T.forward(M[kind][name], ex[:-1])
            assert abs(T.loss(C, ex[1:]) - rec[name]["loss"]) < 1e-12
        for q, line in zip(T.questions(), T.LINES):
            ids, _ = T.generate(M[kind]["trained"], tok, q)
            assert tok.decode(ids[len(tok.encode(q)):]) == line[len(q):]


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_browser_twin_matches_python():
    out = json.loads(subprocess.run(["node", f"{ROOT}/tests/js/check_slm.js"], capture_output=True, text=True, check=True).stdout)
    _, M = T.load_models()
    for kind in T.ENCODINGS:
        tok = T.Tokenizer(kind)
        o = out[kind]
        assert o["ids"] == [tok.encode(l) for l in T.LINES] and all(o["round"])
        assert o["pieces"] == [tok.pieces[i] for i in tok.encode(T.LINES[6])]
        for name in ("untrained", "trained"):
            P = M[kind][name]
            ex = tok.encode(T.LINES[1])
            C = T.forward(P, ex[:-1])
            G = T.backward(P, C, ex[1:])
            js = o[name]
            assert abs(js["loss"] - T.loss(C, ex[1:])) < 1e-9
            assert np.abs(np.array(js["logp"]) - C["logp"]).max() < 1e-9
            assert np.abs(np.array(js["x_mid1"]) - C["blocks"][1]["x_mid"]).max() < 1e-9
            assert np.abs(np.array(js["att0"]) - C["blocks"][0]["att"][1]).max() < 1e-12
            for k in P:
                assert np.abs(np.array(js["grads"][k]) - G[k]).max() < 1e-9, k
            assert np.abs(np.array(js["d_pre0"]) - G["blocks"][0]["pre"]).max() < 1e-9
            assert np.abs(np.array(js["d_scores1"]) - G["blocks"][1]["scores"][0]).max() < 1e-9
            assert np.abs(np.array(js["dx0"]) - G["dx0"]).max() < 1e-9
        assert o["answers"] == [l[len(q):] for q, l in zip(T.questions(), T.LINES)]
