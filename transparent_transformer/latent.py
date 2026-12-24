"""Latent attention on the lesson model: cache a short latent per token instead of its keys and values.

Multi-head latent attention (MLA, DeepSeek-V2, 2024) stores one vector c of d_c numbers per token per layer, and
rebuilds every head's keys and values from it with up-projections: K = c·B_K, V = c·B_V. DeepSeek-V2 learns the
down- and up-projections during training. Here the lesson model is already trained, so its own key and value
weights W_KV (d × 2d) are split after training by a singular value decomposition:

    W_KV = U Σ Vᵀ ≈ A · B,   A = U_r (d × r),   B = U_rᵀ W_KV (r × 2d)

A·B is the closest rank-r matrix to W_KV (Eckart and Young, 1936). The cache holds c = x·A: r numbers per token per
block instead of 2d. With r = d the split is exact.

The generator below never rebuilds a key or a value. As in DeepSeek-V2, the up-projections are "absorbed":
    q·kᵀ = q·(c B_K + b_K)ᵀ = (q B_Kᵀ)·cᵀ + q·b_K      (q·b_K is the same for every token, so softmax ignores it)
    Σ w·v = Σ w·(c B_V + b_V) = (Σ w·c) B_V + b_V        (the weights w add up to 1)
so attention reads the latents directly. web/public/js/latent.js does the same split in the browser.

    python -m transparent_transformer.latent      # about a minute; writes artifacts/latent.json
"""
from __future__ import annotations

import json

import numpy as np

from . import paths
from .alignment import format_prompt
from .tokenizer import BPETokenizer
from .transformer import GPT

RANKS = (64, 48, 32, 24, 16, 8)
OUT = paths.ARTIFACTS / "latent.json"


def kv_weight(model: GPT, layer: int) -> np.ndarray:
    """The key and value columns of one block's qkv weight: d × 2d."""
    d = model.cfg.d_model
    return model.blocks[layer].attn.qkv.params["W"][:, d:].astype(np.float64)


def split(M: np.ndarray, r: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A (d × r), B (r × 2d) with A·B the best rank-r copy of M, and all of M's singular values."""
    U, s, _ = np.linalg.svd(M, full_matrices=False)
    A = U[:, :r]
    return A, A.T @ M, s


def _ln(x, layer):
    g, b = layer.params["g"].astype(np.float64), layer.params["b"].astype(np.float64)
    return (x - x.mean()) / np.sqrt(x.var() + layer.eps) * g + b


def _gelu(x):
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))


def generate(model: GPT, ids: list[int], r: int | None, max_new: int, stop_id: int | None = None) -> tuple[list[int], int]:
    """Greedy answer with a latent cache of r numbers per token per block (r = None: cache the block's normalised
    input, d numbers, and use W_KV whole, which is exactly the ordinary model). Returns the new tokens and the
    numbers the cache holds at the end."""
    d, H = model.cfg.d_model, model.cfg.n_heads
    hd = d // H
    f = lambda a: a.astype(np.float64)
    emb = {k: f(v) for k, v in model.embed.params.items()}
    parts = []
    for i, b in enumerate(model.blocks):
        W, bias = f(b.attn.qkv.params["W"]), f(b.attn.qkv.params["b"])
        A, B = (np.eye(d), W[:, d:]) if r is None else split(kv_weight(model, i), r)[:2]
        parts.append((b, W[:, :d], bias[:d], A, B[:, :d], B[:, d:], bias[2 * d:]))
    cache = [[] for _ in model.blocks]

    def step(tok: int, pos: int) -> np.ndarray:
        x = emb["tok"][tok] + emb["pos"][pos]
        for (b, Wq, bq, A, BK, BV, bV), C in zip(parts, cache):
            h = _ln(x, b.ln1)
            q = h @ Wq + bq
            C.append(h @ A)                                         # the only thing this block keeps per token
            Cm, out = np.array(C), []
            for j in range(H):
                sl = slice(j * hd, (j + 1) * hd)
                s = Cm @ (BK[:, sl] @ q[sl]) / np.sqrt(hd)          # (q B_Kᵀ)·cᵀ, the key bias dropped
                w = np.exp(s - s.max()); w /= w.sum()
                out.append((w @ Cm) @ BV[:, sl] + bV[sl])            # (Σ w c) B_V + b_V
            x = x + np.concatenate(out) @ f(b.attn.proj.params["W"]) + f(b.attn.proj.params["b"])
            x = x + _gelu(_ln(x, b.ln2) @ f(b.mlp.up.params["W"]) + f(b.mlp.up.params["b"])) @ f(b.mlp.down.params["W"]) + f(b.mlp.down.params["b"])
        return _ln(x, model.ln_f) @ emb["tok"].T

    for pos, tok in enumerate(ids):
        logits = step(tok, pos)
    new = []
    while len(new) < max_new and len(ids) + len(new) < model.cfg.context_length:
        tok = int(np.argmax(logits))
        if tok == stop_id:
            break
        new.append(tok)
        logits = step(tok, len(ids) + len(new) - 1)
    return new, sum(len(C) * len(C[0]) for C in cache)


def prompts(every: int = 37) -> list[str]:
    """The lesson's test questions: every 37th of the fine-tuning set's distinct prompts, sorted."""
    rows = [json.loads(l)["prompt"] for l in (paths.ROOT / "data" / "sft.jsonl").read_text().strip().splitlines()]
    return sorted(set(rows))[::every]


def main() -> None:
    model, tok = GPT.load(paths.ALIGNED_MODEL), BPETokenizer.load(paths.TOKENIZER)
    stop, Q = tok.special["<|end|>"], prompts()
    answer = lambda q, r: tok.decode(generate(model, tok.encode(format_prompt(q)), r, 24, stop)[0]).strip()
    full = [answer(q, None) for q in Q]
    out = {"prompts": Q, "full": full, "ranks": list(RANKS), "answers": {}, "sigma": [], "d": model.cfg.d_model}
    for l in range(model.cfg.n_layers):
        out["sigma"].append([float(v) for v in split(kv_weight(model, l), 1)[2]])
    for r in RANKS:
        out["answers"][str(r)] = got = [answer(q, r) for q in Q]
        print(f"rank {r:>2}: same answer {sum(g == a for g, a in zip(got, full))}/{len(Q)}", flush=True)
    OUT.write_text(json.dumps(out, indent=1))
    print(f"wrote {OUT.relative_to(paths.ROOT)}")


if __name__ == "__main__":
    main()
