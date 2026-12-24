"""Encode and decode: every decision on the way in and on the way out, measured on the course's own models.

On the way in:  the raw text -> code points -> UTF-8 bytes -> tokens. Which unit (characters, bytes, BPE with k merges)
                and which special tokens are decisions, each with a cost we can count.
On the way out: log-probabilities -> a choice of token (greedy, beam, temperature, top-k, top-p) -> ids -> bytes ->
                text. Each choice changes the answer, and we can score every answer with the model itself.

    python -m transparent_transformer.codec      writes artifacts/codec.json (about a minute)

The browser twin is web/public/js/codec.js (window.CODEC); the lesson docs/learn/codec.html reruns every number at
build time and stops if one differs from this file's record. tests/test_codec.py checks the two against each other.
"""
from __future__ import annotations

import json
import math

import numpy as np

from . import paths
from .tokenizer import WORD_PATTERN, BPETokenizer

QUESTION = "What is the weather in Los Angeles?"
LEVELS = (0, 32, 64, 128, 256, 509)                    # BPE merges: 0 = plain bytes, 509 = all the lesson tokenizer learned (768 - 256 - 3 special)
WIDTHS = (1, 2, 4, 8)                                  # beam widths; width 1 is greedy decoding
MAX_NEW = 40


# ============================================================================================ the raw input
def raw(text: str) -> list[dict]:
    """Every character exactly as stored: its Unicode code point and the UTF-8 bytes that carry it."""
    out = []
    for ch in text:
        b = ch.encode("utf-8")
        out.append({"ch": ch, "cp": ord(ch), "u": f"U+{ord(ch):04X}", "bytes": list(b),
                    "hex": " ".join(f"{x:02X}" for x in b), "bits": " ".join(f"{x:08b}" for x in b)})
    return out


# ============================================================================== choosing the unit: k merges
def prefix_tokenizer(tok: BPETokenizer, k: int) -> BPETokenizer:
    """The tokenizer as it was after only its first k merges (merges are learned in order, so this is exact)."""
    t = BPETokenizer()
    t.merges = list(tok.merges[:k])
    for i, (a, b) in enumerate(t.merges):
        t.vocab[256 + i] = t.vocab[a] + t.vocab[b]
    t._finish()
    return t


def merge_sweep(tok: BPETokenizer, text: str, d_model: int, ctx: int, levels=LEVELS) -> list[dict]:
    """For each number of merges: vocabulary size, tokens for the question, tokens for the whole corpus, and what that
    costs: embedding numbers (vocabulary x width, tied, so counted once), attention scores for the question (a causal
    T x T triangle per head per block) and how many bytes of text the context window holds on average."""
    nbytes = len(text.encode("utf-8"))
    rows = []
    for k in levels:
        t = prefix_tokenizer(tok, k)
        q = t.encode(QUESTION)
        n = sum(len(t._encode_word(w)) for w in WORD_PATTERN.findall(text))
        V = 256 + len(t.merges) + 3
        rows.append({"merges": k, "vocab": V, "q_tokens": len(q), "q_ids": q, "q_pieces": [t.token_str(i) for i in q],
                     "corpus_tokens": n, "bytes_per_token": nbytes / n, "embed_numbers": V * d_model,
                     "q_scores": len(q) * (len(q) + 1) // 2, "window_bytes": ctx * nbytes / n})
    return rows


# ========================================================== characters, bytes or BPE: bits per byte, measured
def bits_per_byte() -> dict:
    """The three tiny models of tiny_lm.py (same design, one per encoding) scored on their eight lines. Loss per token
    cannot be compared across encodings, since a token is a different amount of text in each; bits per byte can:
    the total surprise in bits, divided by the bytes of the same eight lines. (The first token of each line is given,
    not predicted, and is a bigger piece of text under BPE: a small edge for BPE, said on the page.)"""
    from . import tiny_lm
    data, models = tiny_lm.load_models()
    out = {}
    for kind in ("char", "byte", "bpe"):
        tok, P = tiny_lm.Tokenizer(kind), models[kind]["trained"]
        nats, nbytes, ntok = 0.0, 0, 0
        for line in tiny_lm.LINES:
            ids = tok.encode(line)
            C = tiny_lm.forward(P, ids[:-1])
            nats += tiny_lm.loss(C, ids[1:]) * (len(ids) - 1)
            nbytes += len(line.encode("utf-8"))                     # the same eight lines of text whatever the encoding
            ntok += len(ids) - 1
        out[kind] = {"vocab": tok.size, "tokens": ntok, "bytes": nbytes, "nats": nats,
                     "loss_per_token": nats / ntok, "bits_per_byte": nats / math.log(2) / nbytes}
    return out


# ========================================================================= the way out: greedy and beams
def greedy(model, ids: list[int], stop: int, max_new: int = MAX_NEW) -> list[int]:
    from .sampling import generate
    return generate(model, ids, max_new_tokens=max_new, stop_id=stop, temperature=0)


def decode_choices(model, tok: BPETokenizer) -> dict:
    from .sampling import beam_search, sequence_score
    stop = tok.special["<|end|>"]
    ids = tok.encode(f"<|user|>{QUESTION}<|assistant|>")
    g = greedy(model, ids, stop)
    gnew = [i for i in g if i != stop]
    beams = {}
    for w in WIDTHS:
        res = beam_search(model, ids, beam_width=w, max_new_tokens=MAX_NEW, stop_id=stop)
        beams[str(w)] = [{"score": s, "ids": new, "text": tok.decode(new), "done": done} for s, new, done in res]
    # the same question without the chat template: no <|user|>, no <|assistant|>
    bare = tok.encode(QUESTION)
    nb = greedy(model, bare, stop)
    return {"prompt_ids": ids, "greedy_ids": g, "greedy_text": tok.decode(gnew),
            "greedy_score": sequence_score(model, ids, g), "beams": beams,
            "bare_ids": bare, "bare_new": nb, "bare_text": tok.decode([i for i in nb if i != stop]),
            "bare_stopped": stop in nb}


def main() -> None:
    from . import GPT
    tok = BPETokenizer.load(paths.TOKENIZER)
    model = GPT.load(paths.ALIGNED_MODEL)
    text = (paths.DATA / "pretrain.txt").read_text()
    rec = {"question": QUESTION, "raw": raw(QUESTION), "levels": list(LEVELS),
           "sweep": merge_sweep(tok, text, model.cfg.d_model, model.cfg.context_length),
           "bits": bits_per_byte(), "decode": decode_choices(model, tok)}
    (paths.ARTIFACTS / "codec.json").write_text(json.dumps(rec, indent=1))
    for r in rec["sweep"]:
        print(f"merges {r['merges']:>3}: vocab {r['vocab']:>3}, question {r['q_tokens']:>2} tokens, "
              f"{r['bytes_per_token']:.2f} bytes/token, window {r['window_bytes']:.0f} bytes")
    for k, b in rec["bits"].items():
        print(f"{k:>4}: {b['bits_per_byte']:.4f} bits per byte, {b['loss_per_token']:.4f} nats per token")
    d = rec["decode"]
    print("greedy:", repr(d["greedy_text"]), round(d["greedy_score"], 4))
    for w, bs in d["beams"].items():
        print(f"beam {w}:", repr(bs[0]["text"]), round(bs[0]["score"], 4))
    print("no template:", repr(d["bare_text"]))


if __name__ == "__main__":
    main()
