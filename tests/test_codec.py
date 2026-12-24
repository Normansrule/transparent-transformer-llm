"""v74: encode and decode, every decision measured (transparent_transformer/codec.py, web/public/js/codec.js, the
codec lesson) and trace-any-number (web/public/js/why.js, the lm-steps heat maps)."""
import json
import shutil
import subprocess

import pytest

from transparent_transformer import GPT, BPETokenizer, codec, paths
from transparent_transformer.sampling import sequence_score

ROOT = paths.ROOT
REC = json.loads((paths.ARTIFACTS / "codec.json").read_text())


def test_raw_input_is_utf8_exactly():
    rows = codec.raw("aé東🙂")
    assert [r["bytes"] for r in rows] == [[0x61], [0xC3, 0xA9], [0xE6, 0x9D, 0xB1], [0xF0, 0x9F, 0x99, 0x82]]
    assert [r["u"] for r in rows] == ["U+0061", "U+00E9", "U+6771", "U+1F642"]
    assert sum(len(r["bytes"]) for r in REC["raw"]) == len(codec.QUESTION.encode("utf-8")) == 35


def test_prefix_tokenizer_equals_training_with_fewer_merges():
    """Merges are learned greedily in order, so the first k merges of the shipped tokenizer are exactly what training
    with only k merges gives: the sweep is the real tokenizer at each size, not an approximation."""
    tok = BPETokenizer.load(paths.TOKENIZER)
    text = (paths.DATA / "pretrain.txt").read_text()
    small = BPETokenizer()
    small.train(text, 256 + 3 + 40)
    assert small.merges == tok.merges[:40]
    assert codec.prefix_tokenizer(tok, 40).encode(codec.QUESTION) == small.encode(codec.QUESTION)


def test_sweep_is_monotone_and_ends_at_the_lesson_tokenizer():
    sw = REC["sweep"]
    assert sw[0]["q_tokens"] == 35 and sw[0]["bytes_per_token"] == 1.0
    assert sw[-1]["vocab"] == 768
    assert all(a["q_tokens"] >= b["q_tokens"] and a["corpus_tokens"] > b["corpus_tokens"] for a, b in zip(sw, sw[1:]))
    tok = BPETokenizer.load(paths.TOKENIZER)
    assert sw[-1]["q_ids"] == tok.encode(codec.QUESTION)


def test_bits_per_byte_same_information_different_steps():
    b = REC["bits"]
    assert b["char"]["bytes"] == b["byte"]["bytes"] == b["bpe"]["bytes"]
    assert b["bpe"]["tokens"] < b["char"]["tokens"] / 1.5            # BPE writes the lines in far fewer steps
    assert max(x["bits_per_byte"] for x in b.values()) - min(x["bits_per_byte"] for x in b.values()) < 0.01


def test_beam_scores_are_true_log_probabilities_and_template_matters():
    d = REC["decode"]
    model = GPT.load(paths.ALIGNED_MODEL)
    for w, beams in d["beams"].items():
        assert [b["score"] for b in beams] == sorted((b["score"] for b in beams), reverse=True)
        best = beams[0]
        new = best["ids"] + ([767] if best["done"] else [])
        assert abs(best["score"] - sequence_score(model, d["prompt_ids"], new)) < 1e-4
    assert d["beams"]["1"][0]["ids"] == [i for i in d["greedy_ids"] if i != 767]
    assert d["beams"]["1"][0]["done"] and 767 not in d["greedy_ids"]  # with the template it ends by itself ...
    assert not d["bare_stopped"] and len(d["bare_new"]) == 40          # ... without it, it runs to the 40-token limit


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node")
def test_browser_twin_matches_python():
    js = r"""
    const fs = require("fs"), vm = require("vm"), R = process.argv[1];
    const ctx = { console, TextEncoder, TextDecoder, Float32Array, Float64Array, Uint8Array, Math, JSON, atob: s => Buffer.from(s, "base64").toString("binary") };
    ctx.window = ctx; vm.createContext(ctx);
    for (const f of ["docs/model.js", "docs/engine.js", "web/public/js/codec.js"]) vm.runInContext(fs.readFileSync(R + "/" + f, "utf8"), ctx);
    const E = ctx.Engine, C = ctx.CODEC, rec = JSON.parse(fs.readFileSync(R + "/artifacts/codec.json"));
    const out = { raw: JSON.stringify(C.raw(rec.question)) === JSON.stringify(rec.raw) };
    const sw = C.sweep(E, fs.readFileSync(R + "/data/pretrain.txt", "utf8"), rec.levels, 64, 64, rec.question);
    out.sweep = sw.every((r, i) => r.corpus_tokens === rec.sweep[i].corpus_tokens && JSON.stringify(r.q_ids) === JSON.stringify(rec.sweep[i].q_ids));
    let gap = 0, ok = true;
    for (const W of [1, 2, 4, 8]) C.beam(E, E.weights("aligned"), rec.decode.prompt_ids, W, 40, 767).beams.forEach((b, i) => {
      const p = rec.decode.beams[W][i]; ok = ok && JSON.stringify(b.ids) === JSON.stringify(p.ids); gap = Math.max(gap, Math.abs(b.score - p.score)); });
    out.beams = ok; out.gap = gap;
    console.log(JSON.stringify(out));
    """
    r = json.loads(subprocess.run(["node", "-e", js, str(ROOT)], capture_output=True, text=True, check=True).stdout)
    assert r["raw"] and r["sweep"] and r["beams"] and r["gap"] < 1e-4


def test_codec_lesson_built_and_traceable():
    html = (ROOT / "docs" / "learn" / "codec.html").read_text()
    for s in ["js/codec.js", "js/why.js", "js/c-codec.js", 'id="cd-data"', "Encode and decode"]:
        assert s in html
    assert 'class="bytes-mark"' in html                             # the signature in the header
    lm = (ROOT / "docs" / "learn" / "lm-steps.html").read_text()
    assert lm.find("js/why.js") < lm.find("js/c-lmsteps.js")
    src = (ROOT / "web" / "public" / "js" / "c-lmsteps.js").read_text()
    for name in ["tok", "pos", "x0", "n1", "qkv", "scores", "att", "mix", "proj", "x_mid", "pre", "up", "down", "logits", "logp"]:
        assert f'case "{name}"' in src, name
