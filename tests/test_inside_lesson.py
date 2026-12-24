"""The Look inside lesson (docs/learn/inside.html) runs the sparse autoencoder that docs/inside.js ships, in float16.
Rebuilt here in NumPy on the same activations interpret.py used, it must reproduce every feature's recorded strongest
activation. (The causal tracing record is rerun by the page build itself, with TB.forward's patch option.)"""
import base64
import json

import numpy as np

from transparent_transformer import GPT, BPETokenizer, paths
from transparent_transformer.alignment import load_jsonl
from transparent_transformer.interpret import collect, run


def _inside():
    src = (paths.DOCS / "inside.js").read_text()
    return json.loads(src[src.index("{"):src.rindex("}") + 1])


def test_shipped_autoencoder_reproduces_every_recorded_top_activation():
    I = _inside()
    f16 = lambda s: np.frombuffer(base64.b64decode(s), np.float16).astype(np.float32)   # noqa: E731
    W, be, bd = f16(I["W_enc"]).reshape(I["d"], I["m"]), f16(I["b_enc"]), f16(I["b_dec"])
    tok, model = BPETokenizer.load(paths.TOKENIZER), GPT.load(paths.ALIGNED_MODEL)
    H, _ = collect(model, tok, load_jsonl("sft.jsonl"))
    F = np.maximum((H / I["scale"] - bd) @ W + be, 0)
    live = [k for k, f in enumerate(I["features"]) if f["freq"] > 0]
    rec = np.array([I["features"][k]["examples"][0]["act"] for k in live])
    assert np.abs(F.max(0)[live] - rec).max() < 0.02           # recorded to 2 decimals, weights in float16
    assert len(live) == I["m"]


def test_recorded_trace_rows_match_the_city_tokens():
    I = _inside()
    tr = I["trace"]
    assert len(tr["pairs"]) == 12
    for p in tr["pairs"]:
        assert len(p["resid"]) == 3 and len(p["attn"]) == len(p["mlp"]) == 2
        assert abs(p["resid"][2][-1] - 1) < 1e-6               # the whole last stream brings the whole answer back
        assert p["pieces"][4].strip() == p["corrupt"].split()[0]


def test_patching_with_nothing_changed_gives_the_clean_answer():
    tok, model = BPETokenizer.load(paths.TOKENIZER), GPT.load(paths.ALIGNED_MODEL)
    ids = tok.encode("<|user|>What is Seattle like in summer?<|assistant|> In summer Seattle is usually")
    la, cache = run(model, ids, keep=True)
    again = run(model, ids, ("resid", 1, len(ids) - 1, cache["resid"][1][-1]))
    assert np.allclose(la, again, atol=1e-6)
