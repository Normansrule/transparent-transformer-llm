"""Latent attention lesson (docs/learn/latent.html): latent.py's absorbed latent cache against the ordinary model,
the browser's split (web/public/js/latent.js) against NumPy's, and the shipped record."""
import json
import subprocess

import numpy as np
import pytest

from transparent_transformer import latent as LA, paths
from transparent_transformer.alignment import format_prompt
from transparent_transformer.inference import generate_cached
from transparent_transformer.tokenizer import BPETokenizer
from transparent_transformer.transformer import GPT


@pytest.fixture(scope="module")
def lm():
    return GPT.load(paths.ALIGNED_MODEL), BPETokenizer.load(paths.TOKENIZER)


def test_split_is_best_rank_r(lm):
    model, _ = lm
    M = LA.kv_weight(model, 0)
    for r in (8, 32, 64):
        A, B, s = LA.split(M, r)
        assert A.shape == (64, r) and B.shape == (r, 128)
        assert np.allclose(A.T @ A, np.eye(r), atol=1e-10)
        assert np.isclose(np.linalg.norm(M - A @ B) ** 2, (s[r:] ** 2).sum(), rtol=1e-8, atol=1e-10)   # Eckart-Young error
    assert np.allclose(LA.split(M, 64)[0] @ LA.split(M, 64)[1], M, atol=1e-10)


def test_latent_cache_matches_full_model(lm):
    model, tok = lm
    stop = tok.special["<|end|>"]
    for q in LA.prompts()[:6]:
        ids = tok.encode(format_prompt(q))
        want = generate_cached(model, ids, 20, stop)
        for r in (None, 64):
            got, n = LA.generate(model, ids, r, 20, stop)
            assert got == want
        assert n == 64 * 2 * (len(ids) + len(got))                     # 64 numbers per token per block


def test_absorbed_cache_equals_low_rank_weights(lm):
    """Reading the latents directly gives the same answer as the model with W_KV replaced by A·B."""
    model, tok = lm
    stop, r, d = tok.special["<|end|>"], 24, model.cfg.d_model
    low = GPT.load(paths.ALIGNED_MODEL)
    for i, b in enumerate(low.blocks):
        A, B, _ = LA.split(LA.kv_weight(model, i), r)
        b.attn.qkv.params["W"][:, d:] = (A @ B).astype(np.float32)
    for q in LA.prompts()[:4]:
        ids = tok.encode(format_prompt(q))
        assert LA.generate(model, ids, r, 20, stop)[0] == LA.generate(low, ids, None, 20, stop)[0]


def test_browser_split_matches_numpy(lm):
    model, _ = lm
    js = """
const fs = require("fs"); const L = {}; new Function("window", fs.readFileSync("web/public/js/latent.js", "utf8"))(L);
const M = JSON.parse(fs.readFileSync(0, "utf8")), d = 64, m = 128, F = Float64Array.from(M.flat());
const s = L.LATENT.svd(F, d, m), sp = L.LATENT.split(F, d, m, s.U, 16);
let e = 0; for (let i = 0; i < d; i++) for (let j = 0; j < m; j++) { let v = 0; for (let k = 0; k < 16; k++) v += sp.A[i * 16 + k] * sp.B[k * m + j]; e += (F[i * m + j] - v) ** 2; }
console.log(JSON.stringify({ sigma: s.sigma, err: e }));
"""
    M = LA.kv_weight(model, 1)
    out = json.loads(subprocess.run(["node", "-e", js], input=json.dumps(M.tolist()), capture_output=True, text=True, check=True, cwd=paths.ROOT).stdout)
    s = np.linalg.svd(M, compute_uv=False)
    assert np.allclose(out["sigma"], s, atol=1e-8)
    assert np.isclose(out["err"], (s[16:] ** 2).sum(), rtol=1e-6)


def test_record():
    D = json.loads((paths.ARTIFACTS / "latent.json").read_text())
    assert D["ranks"][0] == 64 and D["answers"]["64"] == D["full"]
    same = [sum(a == f for a, f in zip(D["answers"][str(r)], D["full"])) for r in D["ranks"]]
    assert same == sorted(same, reverse=True) and same[-1] < same[0]
    assert (paths.ROOT / "docs" / "learn" / "latent.html").exists()
