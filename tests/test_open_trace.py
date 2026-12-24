"""Recorded traces and the step-by-step maths for open (LLaMA-family) models, end to end, with no downloads and no
third-party libraries: a tiny model with random weights and a hand-made byte-level tokenizer are written in the
published file formats, then open_trace builds every step and export_trace writes the files the web pages read.
Every worked number must equal the model's own tensor."""
import json

import numpy as np
import pytest

from transparent_transformer.hf_tokenizer import HFTokenizer, bytes_to_unicode
from transparent_transformer.open_model import OpenModel, write_safetensors
from transparent_transformer.open_trace import export_trace, open_steps

CHATML = "{% for m in messages %}{{ '<|im_start|>' + m['role'] + '\n' + m['content'] + '<|im_end|>\n' }}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"


def make(tmp_path, model_type="llama", d=32, H=4, Hk=2, hd=8, L=2, ff=48):
    tmp_path.mkdir(parents=True, exist_ok=True)
    b2u = bytes_to_unicode()
    vocab = {b2u[b]: b for b in range(256)}
    merges = []
    for word in [" the", " weather", " Los", " Angeles", "What", " is", " in"]:      # learn whole words, one merge at a time
        parts = ["".join(b2u[b] for b in ch.encode()) for ch in word]
        while len(parts) > 1:
            a, b = parts[0], parts[1]
            if a + b not in vocab:
                vocab[a + b] = len(vocab)
                merges.append(f"{a} {b}")
            parts = [a + b] + parts[2:]
    specials = ["<|im_start|>", "<|im_end|>"]
    added = [{"id": len(vocab) + k, "content": s, "special": True} for k, s in enumerate(specials)]
    V = len(vocab) + len(specials)
    spec = {"added_tokens": added, "normalizer": None, "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False, "use_regex": True},
            "model": {"type": "BPE", "vocab": vocab, "merges": merges}, "decoder": {"type": "ByteLevel"}}
    (tmp_path / "tokenizer.json").write_text(json.dumps(spec))
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"chat_template": CHATML}))
    cfg = {"model_type": model_type, "hidden_size": d, "num_attention_heads": H, "num_key_value_heads": Hk, "head_dim": hd,
           "num_hidden_layers": L, "intermediate_size": ff, "vocab_size": V, "rms_norm_eps": 1e-6, "rope_theta": 10000.0,
           "tie_word_embeddings": True, "eos_token_id": added[1]["id"], "max_position_embeddings": 256}
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    rng = np.random.default_rng(0)
    r = lambda *s: rng.normal(0, 0.3, s).astype(np.float32)
    W = {"model.embed_tokens.weight": r(V, d), "model.norm.weight": 1 + r(d)}
    for l in range(L):
        p = f"model.layers.{l}."
        W.update({p + "input_layernorm.weight": 1 + r(d), p + "post_attention_layernorm.weight": 1 + r(d),
                  p + "self_attn.q_proj.weight": r(H * hd, d), p + "self_attn.k_proj.weight": r(Hk * hd, d),
                  p + "self_attn.v_proj.weight": r(Hk * hd, d), p + "self_attn.o_proj.weight": r(d, H * hd),
                  p + "mlp.gate_proj.weight": r(ff, d), p + "mlp.up_proj.weight": r(ff, d), p + "mlp.down_proj.weight": r(d, ff)})
        if model_type == "qwen2":
            W.update({p + "self_attn.q_proj.bias": r(H * hd), p + "self_attn.k_proj.bias": r(Hk * hd), p + "self_attn.v_proj.bias": r(Hk * hd)})
        if model_type == "qwen3":
            W.update({p + "self_attn.q_norm.weight": 1 + r(hd), p + "self_attn.k_norm.weight": 1 + r(hd)})
    write_safetensors(tmp_path / "model.safetensors", W)
    return OpenModel(tmp_path), HFTokenizer.load(tmp_path)


def test_hand_made_tokenizer_and_chat_template(tmp_path):
    _, tok = make(tmp_path)
    ids = tok.encode("What is the weather in Los Angeles?")
    assert tok.decode(ids) == "What is the weather in Los Angeles?"
    assert [tok.readable(tok.id_to_token[i]) for i in ids][:3] == ["What", " is", " the"]
    text = tok.chat_prompt([{"role": "user", "content": "Hi"}])
    assert text == "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n"
    assert tok.encode(text)[0] == tok.added["<|im_start|>"]


@pytest.mark.parametrize("model_type", ["llama", "qwen2", "qwen3"])
def test_every_open_step_reproduces_the_models_tensor(tmp_path, model_type):
    model, tok = make(tmp_path, model_type)
    ids = tok.encode(tok.chat_prompt([{"role": "user", "content": "What is the weather in Los Angeles?"}]))
    cap = {}
    model.forward(ids, model.new_cache(), capture=cap)
    pieces = [tok.readable(tok.id_to_token[t]) for t in ids]
    for layer in (0, 1):
        for head in (0, 3):
            steps = open_steps(model, tok, cap, pieces, "What is the weather in Los Angeles?", layer=layer, head=head)
            assert len({s["id"] for s in steps}) == len(steps)
            for s in steps:
                if s["model"] is not None:
                    assert abs(s["value"] - s["model"]) <= 1e-4 * max(1, abs(s["value"])), (model_type, s["id"], s["value"], s["model"])
                assert {"eq", "work", "title", "plain", "op", "cells"} <= s.keys()
            assert ("qknorm" in {s["id"] for s in steps}) == (model_type == "qwen3")


def test_export_trace_writes_what_the_pages_read(tmp_path):
    model, tok = make(tmp_path / "m")
    out = export_trace(model, tok, "What is the weather in Los Angeles?", tmp_path / "traces" / "tiny", max_new=5, layers=[0, 1])
    meta = json.loads((out / "trace.json").read_text())
    data = np.frombuffer((out / "trace.bin").read_bytes(), dtype=np.float16)
    ops = {o["id"]: o for o in meta["ops"]}
    assert meta["format"] == "tt-trace/1" and set(meta["steps"]) == {"0", "1"}
    end = max(o["offset"] + int(np.prod(o["shape"])) for o in meta["ops"])
    assert end == data.size
    T = len(meta["ids"])
    assert ops["L1.x_out"]["shape"] == [T, 32] and ops["L0.A3"]["shape"] == [T, T] and ops["L0.q_rot"]["shape"] == [T, 32]
    probs = data[ops["probs"]["offset"]: ops["probs"]["offset"] + ops["probs"]["shape"][0]].astype(np.float64)
    assert abs(probs.sum() - 1) < 1e-2
    for steps in meta["steps"].values():                      # every step points at a tensor that was recorded
        assert all(s["op"] in ops for s in steps)
    idx = json.loads((tmp_path / "traces" / "index.json").read_text())
    assert idx[0]["folder"] == "tiny" and (tmp_path / "traces" / "index.js").exists()
