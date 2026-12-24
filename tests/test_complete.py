"""The "Finish my sentence" server (transparent_transformer/complete.py) on a tiny random LLaMA-shaped model written
in the published layout, so no download is needed. Its records must agree with OpenModel's own greedy generation,
its chances must be the softmax of the real logits, and the HTTP endpoints must stream one JSON line per token."""
import json
import threading
import urllib.request

import numpy as np
import pytest

from transparent_transformer.complete import Completer, serve
from transparent_transformer.hf_tokenizer import bytes_to_unicode
from transparent_transformer.open_model import write_safetensors

V, D, F, L, H, HK = 258, 32, 64, 2, 4, 2


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    out = tmp_path_factory.mktemp("tiny-llama")
    cfg = dict(model_type="llama", hidden_size=D, intermediate_size=F, num_hidden_layers=L, num_attention_heads=H,
               num_key_value_heads=HK, vocab_size=V, tie_word_embeddings=True, rope_theta=10000.0, rms_norm_eps=1e-5,
               max_position_embeddings=256, eos_token_id=257, bos_token_id=256)
    (out / "config.json").write_text(json.dumps(cfg))
    rng, hd = np.random.default_rng(0), D // H
    t = {"model.embed_tokens.weight": rng.normal(0, 0.5, (V, D)), "model.norm.weight": np.ones(D)}
    for l in range(L):
        p = f"model.layers.{l}."
        t.update({p + "input_layernorm.weight": np.ones(D), p + "post_attention_layernorm.weight": np.ones(D),
                  p + "self_attn.q_proj.weight": rng.normal(0, 0.2, (H * hd, D)), p + "self_attn.k_proj.weight": rng.normal(0, 0.2, (HK * hd, D)),
                  p + "self_attn.v_proj.weight": rng.normal(0, 0.2, (HK * hd, D)), p + "self_attn.o_proj.weight": rng.normal(0, 0.2, (D, H * hd)),
                  p + "mlp.gate_proj.weight": rng.normal(0, 0.2, (F, D)), p + "mlp.up_proj.weight": rng.normal(0, 0.2, (F, D)),
                  p + "mlp.down_proj.weight": rng.normal(0, 0.2, (D, F))})
    write_safetensors(out / "model.safetensors", t)
    vocab = {ch: b for b, ch in bytes_to_unicode().items()}
    spec = {"model": {"type": "BPE", "vocab": vocab, "merges": []}, "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False, "use_regex": True},
            "added_tokens": [{"id": 256, "content": "<|im_start|>", "special": True}, {"id": 257, "content": "<|im_end|>", "special": True}]}
    (out / "tokenizer.json").write_text(json.dumps(spec))
    (out / "tokenizer_config.json").write_text(json.dumps({"eos_token": "<|im_end|>"}))
    return Completer(out)


def test_records_match_greedy_generation_and_softmax(tiny):
    recs = list(tiny.steps("The sky is", "complete", 12))
    assert recs[0]["prompt_tokens"] == len("The sky is")
    toks = [r["id"] for r in recs[1:]]
    ids = tiny.prompt_ids("The sky is", "complete")
    assert toks == tiny.model.generate(ids, 12, stop={257})[:len(toks)]
    z = tiny.model.forward(ids)[-1].astype(np.float64)              # the first chance, from a fresh full pass
    p = np.exp(z - z.max()) / np.exp(z - z.max()).sum()
    assert recs[1]["p"] == pytest.approx(p[toks[0]], rel=1e-5) and recs[1]["top"][0][1] == pytest.approx(p.max(), rel=1e-5)
    assert all(r["top"][0][1] >= r["top"][-1][1] and 0 < r["p"] <= 1 for r in recs[1:])
    assert recs[1]["entropy"] == pytest.approx(-(p * np.log(p)).sum(), rel=1e-5)


def test_answer_mode_uses_the_chat_template(tiny):
    ids = tiny.prompt_ids("Why?", "answer")
    assert ids[0] == 256 and 257 in ids                              # <|im_start|>user ... <|im_end|> <|im_start|>assistant
    with pytest.raises(ValueError):
        tiny.prompt_ids("x", "poem")


def test_sampling_is_reproducible_with_a_seed(tiny):
    a = [r["id"] for r in tiny.steps("Hello", "complete", 10, temperature=1.0, seed=3) if "id" in r]
    b = [r["id"] for r in tiny.steps("Hello", "complete", 10, temperature=1.0, seed=3) if "id" in r]
    assert len(a) >= 1
    assert a == b


def test_http_streams_one_line_per_token(tiny):
    srv = serve(tiny, 0)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        info = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/api/info", timeout=10).read())
        assert info["layers"] == L and info["vocab"] == V
        req = urllib.request.Request(f"http://127.0.0.1:{port}/api/complete", data=json.dumps({"text": "The sky is", "max_new": 6}).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            assert r.headers["Access-Control-Allow-Origin"] == "*"
            lines = [json.loads(x) for x in r.read().decode().splitlines()]
        toks = [x for x in lines if "id" in x]
        assert lines[-1]["done"] and lines[-1]["tokens"] == len(toks) >= 1
        assert [x["id"] for x in toks] == [x["id"] for x in tiny.steps("The sky is", "complete", 6) if "id" in x]
        bad = urllib.request.Request(f"http://127.0.0.1:{port}/api/complete", data=b'{"text": "  "}')
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(bad, timeout=10)
        assert e.value.code == 400
    finally:
        srv.shutdown()


def test_the_page_keeps_the_textbook_format_and_finds_the_server():
    import re
    from pathlib import Path
    from transparent_transformer.complete import PORT
    root = Path(__file__).resolve().parent.parent
    html = (root / "docs" / "learn" / "complete.html").read_text(encoding="utf-8")
    assert re.findall(r'data-angle-section="(\w+)"', html) == ["intuition", "picture", "math", "hand", "code", "try", "check"]
    assert '<form class="quiz"' in html and 'data-lesson="complete"' in html
    js = (root / "docs" / "learn" / "js" / "e-complete.js").read_text(encoding="utf-8")
    assert f'"http://127.0.0.1:{PORT}"' in js and "/api/complete" in js and "/api/info" in js


def test_looked_back_is_the_real_attention_row(tiny):
    recs = list(tiny.steps("The sky is", "complete", 3))
    assert recs[0]["pieces"] == list("The sky is")
    cap = {}
    tiny.model.forward(tiny.prompt_ids("The sky is", "complete"), capture=cap)
    a = np.mean([l["A"][:, -1, :].mean(0) for l in cap["layers"]], axis=0)
    assert recs[1]["first"] == pytest.approx(a[0], rel=1e-5)
    best = [int(j) for j in np.argsort(-a[1:])[:4] + 1]
    assert [x[0] for x in recs[1]["att"]] == best and recs[1]["att"][0][1] == pytest.approx(a[best[0]], rel=1e-5)
    assert all(0 < x[0] < len("The sky is") + i for i, r in enumerate(recs[1:]) for x in r["att"])


def test_one_server_several_models(tiny):
    srv = serve([tiny, tiny], 0)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        info = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/api/info", timeout=10).read())
        assert len(info["models"]) == 2 and info["name"] == info["models"][0]["name"]
        bad = urllib.request.Request(f"http://127.0.0.1:{port}/api/complete", data=json.dumps({"text": "Hi", "model": "nope"}).encode())
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(bad, timeout=10)
        assert e.value.code == 400 and "unknown model" in e.value.read().decode()
    finally:
        srv.shutdown()


def test_sentence_done_rule():
    from transparent_transformer.complete import sentence_done
    assert sentence_done(" Paris.") and sentence_done(' he said "no."') and sentence_done(" yes!") and sentence_done(" word\n")
    assert sentence_done(" about 3.14 m.") and sentence_done(" why?)")
    assert not sentence_done(" Paris") and not sentence_done(" is 3.") and not sentence_done(".") and not sentence_done("\n")


def test_until_sentence_stops_at_the_first_sentence_end(tiny):
    from transparent_transformer.complete import sentence_done
    for seed in range(4):
        recs = [r for r in tiny.steps("The sky is", "complete", 120, temperature=1.0, seed=seed, until="sentence") if "id" in r]
        said = [r["piece"] for r in recs]
        assert not any(sentence_done("".join(said[:i])) for i in range(1, len(said)))     # no earlier end was missed
        last = recs[-1]
        assert last.get("end") == "sentence" and sentence_done("".join(said)) or last["stop"] or len(recs) == 120
