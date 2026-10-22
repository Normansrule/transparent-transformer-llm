"""
ADVANCED 3 AND 4 - FAST GENERATION: THE KV CACHE AND SPECULATIVE DECODING
=========================================================================
Run:  python -m transparent_transformer.inference

Stage 10's loop runs the WHOLE prompt through the model again for every new token. Two tricks every chat
service uses make that cheaper, and neither changes a single output token:

1. The KV cache. In a causal model, a token's keys and values never change once computed (later tokens cannot
   affect earlier ones). So keep them. Each new token then needs one row of work instead of a full re-run:

       without the cache:  step t processes t tokens          total work for n tokens ~ n^2 / 2
       with the cache:     step t processes 1 token            total work ~ n   (plus reading the cache)

   The price is memory: 2 (K and V) x layers x K/V heads x head width x tokens x bytes per number.

2. Speculative decoding. A small, fast DRAFT model guesses the next k tokens; the big TARGET model checks all k in
   ONE forward pass (checking is parallel; writing is not). Keep the guesses up to the first one the target
   disagrees with, then take the target's own token there. With greedy decoding the output is exactly the
   target's, token for token; the speed-up depends only on how often the draft guesses right.
"""
from __future__ import annotations

import json
import time

import numpy as np

from . import paths
from .attention import softmax
from .sampling import generate
from .tokenizer import BPETokenizer
from .transformer import GPT


# ------------------------------------------------------------------------------------------ the KV cache
def _ln(x, layer):
    mu, var = x.mean(-1, keepdims=True), x.var(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + layer.eps) * layer.params["g"] + layer.params["b"]


def _gelu(x):
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))


def prefill(model: GPT, ids: list[int]):
    """Run the prompt once, the normal way, and keep every block's keys and values: the cache."""
    logits = model.forward(np.array([ids]))
    cache = [[b.attn.k[0].copy(), b.attn.v[0].copy()] for b in model.blocks]       # each (heads, tokens, head width)
    return logits[0, -1], cache


def decode_step(model: GPT, tok: int, pos: int, cache) -> np.ndarray:
    """Push ONE new token through the model, reusing the cached keys and values of all earlier tokens."""
    p, H = model.embed.params, model.cfg.n_heads
    hd = model.cfg.d_model // H
    x = p["tok"][tok] + p["pos"][pos]                                               # (d_model,)
    for b, kv in zip(model.blocks, cache):
        qkv = _ln(x, b.ln1) @ b.attn.qkv.params["W"] + b.attn.qkv.params["b"]
        q, k, v = (qkv[i * model.cfg.d_model:(i + 1) * model.cfg.d_model].reshape(H, 1, hd) for i in range(3))
        kv[0], kv[1] = np.concatenate([kv[0], k], axis=1), np.concatenate([kv[1], v], axis=1)   # grow the cache
        w = softmax(q @ kv[0].transpose(0, 2, 1) / np.sqrt(hd), axis=-1)            # (heads, 1, tokens so far)
        x = x + (w @ kv[1]).reshape(-1) @ b.attn.proj.params["W"] + b.attn.proj.params["b"]
        h = _gelu(_ln(x, b.ln2) @ b.mlp.up.params["W"] + b.mlp.up.params["b"])
        x = x + h @ b.mlp.down.params["W"] + b.mlp.down.params["b"]
    return _ln(x, model.ln_f) @ p["tok"].T


def generate_cached(model: GPT, ids: list[int], max_new_tokens: int, stop_id: int | None = None) -> list[int]:
    """Greedy generation with a KV cache. Same tokens as sampling.generate(temperature=0) while everything fits in
    the context window (learned position vectors stop at context_length)."""
    assert len(ids) + max_new_tokens <= model.cfg.context_length, "the cache version stays inside one window"
    logits, cache = prefill(model, ids)
    new = []
    for _ in range(max_new_tokens):
        tok = int(np.argmax(logits))
        if tok == stop_id:
            break
        new.append(tok)
        logits = decode_step(model, tok, len(ids) + len(new) - 1, cache)
    return new


def kv_cache_bytes(layers: int, kv_heads: int, head_dim: int, tokens: int, bytes_per_number: int = 2) -> int:
    """Memory for one conversation's cache: K and V, for every layer, K/V head, number and token."""
    return 2 * layers * kv_heads * head_dim * tokens * bytes_per_number


# ------------------------------------------------- the same cache for the modern block (RoPE + grouped-query attention)
def prefill_modern(model, ids: list[int]):
    logits = model.forward(np.array([ids]))
    return logits[0, -1], [[b.attn.k[0].astype(np.float32), b.attn.v[0].astype(np.float32)] for b in model.blocks]  # (K/V heads, tokens, width)


def decode_step_modern(model, tok: int, pos: int, cache) -> np.ndarray:
    """One new token through a ModernGPT. Keys are cached AFTER their rotation, so old ones never need re-rotating;
    only the K/V groups are stored (2 here, not 4): grouped-query attention halves the cache."""
    from .modern import rope, rope_tables
    x = model.embed.params["tok"][[tok]][None]                                       # (1, 1, d_model)
    for b, kv in zip(model.blocks, cache):
        a = b.attn
        h = b.n1.forward(x)
        q = a.wq.forward(h).reshape(a.H, 1, a.hd)
        k = a.wk.forward(h).reshape(a.Hkv, 1, a.hd)
        v = a.wv.forward(h).reshape(a.Hkv, 1, a.hd)
        if a.use_rope:
            cos, sin = rope_tables(1, a.hd, a.base, start=pos, scale=a.scale)
            q, k = rope(q, cos, sin), rope(k, cos, sin)
        kv[0] = np.concatenate([kv[0], k.astype(np.float32)], axis=1)
        kv[1] = np.concatenate([kv[1], v.astype(np.float32)], axis=1)
        g = a.H // a.Hkv
        K, V = np.repeat(kv[0], g, axis=0), np.repeat(kv[1], g, axis=0)
        w = softmax(q @ K.transpose(0, 2, 1) / np.sqrt(a.hd), axis=-1)
        x = x + a.wo.forward((w @ V).reshape(1, 1, -1))
        x = x + b.mlp.forward(b.n2.forward(x))
    return (model.norm_f.forward(x) @ model.embed.params["tok"].T)[0, 0]


def generate_cached_modern(model, ids: list[int], max_new_tokens: int) -> tuple[list[int], int]:
    """Greedy generation with the cache; returns (tokens, bytes the cache holds at the end)."""
    logits, cache = prefill_modern(model, ids)
    new = []
    for _ in range(max_new_tokens):
        tok = int(np.argmax(logits)); new.append(tok)
        logits = decode_step_modern(model, tok, len(ids) + len(new) - 1, cache)
    return new, sum(k.nbytes + v.nbytes for k, v in cache)


# Published architectures (LLaMA 2 and 3 papers and model cards; Mistral 7B paper). ChatGPT's are not published.
REAL = {
    "GPT-2 small":   dict(layers=12, heads=12, kv_heads=12, head_dim=64, context=1024),
    "LLaMA 2 7B":    dict(layers=32, heads=32, kv_heads=32, head_dim=128, context=4096),
    "LLaMA 3 8B":    dict(layers=32, heads=32, kv_heads=8, head_dim=128, context=8192),
    "LLaMA 3 70B":   dict(layers=80, heads=64, kv_heads=8, head_dim=128, context=8192),
    "Mistral 7B":    dict(layers=32, heads=32, kv_heads=8, head_dim=128, context=8192),
}


# ------------------------------------------------------------------------------- speculative decoding
def speculative(target: GPT, draft: GPT, ids: list[int], max_new_tokens: int, k: int = 4, stop_id: int | None = None):
    """Greedy speculative decoding. Returns (new tokens, stats). The tokens equal target's own greedy output."""
    assert len(ids) + max_new_tokens + k <= target.cfg.context_length, "stay inside one window, as generate_cached"
    out, stats = list(ids), {"target_passes": 0, "proposed": 0, "accepted": 0, "rounds": []}
    while len(out) - len(ids) < max_new_tokens:
        want = min(k, max_new_tokens - (len(out) - len(ids)))
        guess = generate(draft, out, max_new_tokens=want, temperature=0)                 # cheap: the small model
        logits = target.forward(np.array([out + guess]))[0]                              # ONE pass of the big model
        stats["target_passes"] += 1
        best = np.argmax(logits[len(out) - 1:], axis=-1)                                # target's choice at each spot
        n_ok = 0
        while n_ok < len(guess) and guess[n_ok] == best[n_ok]:
            n_ok += 1
        fix = int(best[n_ok])                                                            # first disagreement, or a bonus
        stats["proposed"] += len(guess); stats["accepted"] += n_ok
        stats["rounds"].append({"guess": guess, "accepted": n_ok, "target": fix})
        out += guess[:n_ok]
        if len(out) - len(ids) < max_new_tokens:
            out.append(fix)
        if stop_id is not None and stop_id in out[len(ids):]:
            out = out[:out.index(stop_id, len(ids))]
            break
    return out[len(ids):len(ids) + max_new_tokens], stats


# ------------------------------------------------------- speculative SAMPLING: exact at any temperature
def _probs(logits, temperature):
    z = logits.astype(np.float64) / temperature
    z = np.exp(z - z.max())
    return z / z.sum()


def speculative_sample(target: GPT, draft: GPT, ids: list[int], max_new_tokens: int, k: int = 4,
                       temperature: float = 1.0, rng=None):
    """Leviathan et al. (2023) / Chen et al. (2023). The draft SAMPLES k tokens from its distribution q; the target
    computes its own p at every position in one pass. Keep guess x with probability min(1, p(x) / q(x)); at the first
    rejection, draw from the leftover max(0, p - q), renormalised. The result is distributed exactly as sampling from
    the target alone (tests/test_inference.py checks this statistically)."""
    rng = rng or np.random.default_rng()
    out, passes = list(ids), 0
    while len(out) - len(ids) < max_new_tokens:
        want = min(k, max_new_tokens - (len(out) - len(ids)))
        guess, qs = [], []
        for _ in range(want):                                                          # the draft samples
            q = _probs(draft.forward(np.array([out + guess]))[0, -1], temperature)
            guess.append(int(rng.choice(len(q), p=q))); qs.append(q)
        logits = target.forward(np.array([out + guess]))[0]; passes += 1                # one pass of the target
        ps = [_probs(logits[len(out) - 1 + i], temperature) for i in range(want + 1)]
        n_ok = 0
        for i, x in enumerate(guess):
            if rng.random() < min(1.0, ps[i][x] / qs[i][x]):
                n_ok += 1
                continue
            left = np.maximum(ps[i] - qs[i], 0)                                         # what the draft under-proposes
            out += guess[:i] + [int(rng.choice(len(left), p=left / left.sum()))]
            break
        else:
            out += guess + [int(rng.choice(len(ps[want]), p=ps[want]))]               # all kept: a bonus token
    return out[len(ids):len(ids) + max_new_tokens], passes


# --------------------------------------------------------------------------------------- measurements
PROMPTS = ["The climate of Oslo", "In winter Chicago", "People in Tokyo often", "The weather in Los Angeles is",
           "Summer in Madrid", "If you visit Seattle"]


def timed(fn, repeat: int = 3):
    best = np.inf
    for _ in range(repeat):
        t0 = time.perf_counter(); r = fn(); best = min(best, time.perf_counter() - t0)
    return r, best


def main() -> None:
    tok, model = BPETokenizer.load(paths.TOKENIZER), GPT.load(paths.BASE_MODEL)
    res = {"kv": [], "spec": [], "memory": {}}
    print("1. THE KV CACHE (lesson model, greedy, 50 new tokens)\n")
    for p in PROMPTS[:3]:
        ids = tok.encode(p)
        a, t_plain = timed(lambda: generate(model, ids, max_new_tokens=50, temperature=0))
        b, t_cache = timed(lambda: generate_cached(model, ids, 50))
        work_plain = sum(min(len(ids) + i, 64) for i in range(50))                     # tokens pushed through
        res["kv"].append({"prompt": p, "same": a == b, "plain_s": t_plain, "cached_s": t_cache,
                          "tokens_processed_plain": work_plain, "tokens_processed_cached": len(ids) + 49})
        print(f"   {p!r}: same tokens {a == b} | {t_plain * 1000:6.1f} ms -> {t_cache * 1000:5.1f} ms "
              f"({t_plain / t_cache:4.1f}x) | tokens pushed through the model {work_plain} -> {len(ids) + 49}")
    print("\n   cache memory for ONE conversation at full context, 16-bit numbers:")
    for name, a in REAL.items():
        mb = kv_cache_bytes(a["layers"], a["kv_heads"], a["head_dim"], a["context"]) / 2 ** 20
        mha = kv_cache_bytes(a["layers"], a["heads"], a["head_dim"], a["context"]) / 2 ** 20
        res["memory"][name] = {**a, "MiB": mb, "MiB_without_gqa": mha}
        note = f"  (without grouped-query attention: {mha:,.0f} MiB)" if a["kv_heads"] < a["heads"] else ""
        print(f"   {name:<14} {a['context']:>5} tokens: {mb:>8,.0f} MiB{note}")

    pairs = [("nano", paths.ARTIFACTS / "scaling" / "nano.npz", "lesson", paths.BASE_MODEL),
             ("lesson", paths.BASE_MODEL, "medium", paths.ARTIFACTS / "scaling" / "medium.npz")]
    for dname, dpath, tname, tpath in pairs:
        if not (dpath.exists() and tpath.exists()):
            continue
        draft, target = GPT.load(dpath), GPT.load(tpath)
        print(f"\n2. SPECULATIVE DECODING: draft = {dname} ({draft.num_parameters():,} parameters), "
              f"target = {tname} ({target.num_parameters():,}), 4 guesses per round, 40 new tokens\n")
        rows = []
        for p in PROMPTS:
            ids = tok.encode(p)
            ref, t_ref = timed(lambda: generate(target, ids, max_new_tokens=40, temperature=0), 2)
            (got, st), t_spec = timed(lambda: speculative(target, draft, ids, 40, k=4), 2)
            rows.append({"prompt": p, "same": got == ref, "target_passes": st["target_passes"], "accepted": st["accepted"],
                         "proposed": st["proposed"], "target_s": t_ref, "spec_s": t_spec, "text": tok.decode(got),
                         "rounds": [{"guess": [tok.decode([t]) for t in r["guess"]], "accepted": r["accepted"],
                                     "target": tok.decode([r["target"]])} for r in st["rounds"]]})
            print(f"   {p!r}: same tokens {got == ref} | target passes {st['target_passes']:>2} instead of 40 | "
                  f"guesses accepted {st['accepted']}/{st['proposed']} | {t_ref * 1000:5.0f} ms -> {t_spec * 1000:5.0f} ms")
        res["spec"].append({"draft": dname, "target": tname, "draft_params": draft.num_parameters(),
                            "target_params": target.num_parameters(), "rows": rows})
        print(f"\n   on average {40 / np.mean([r['target_passes'] for r in rows]):.1f} tokens per pass of the target; "
              f"{sum(r['accepted'] for r in rows)} of {sum(r['proposed'] for r in rows)} draft guesses accepted; "
              f"time {np.mean([r['target_s'] for r in rows]) * 1000:.0f} ms -> {np.mean([r['spec_s'] for r in rows]) * 1000:.0f} ms")
    # ---- the modern block's cache: exact, and grouped-query attention halves it
    modern_path = paths.ARTIFACTS / "scaling" / "modern.npz"
    if modern_path.exists():
        from .modern import ModernConfig, ModernGPT
        m = ModernGPT.load(modern_path)
        mha = ModernGPT(ModernConfig(**{**m.cfg.to_dict(), "n_kv_heads": 0}))
        ids = tok.encode(PROMPTS[0])
        got, size = generate_cached_modern(m, ids, 50)
        res["modern_kv"] = {"same": got == generate(m, ids, max_new_tokens=50, temperature=0), "bytes_gqa": size,
                            "bytes_mha": generate_cached_modern(mha, ids, 50)[1], "tokens": len(ids) + 49}
        print(f"\n3. MODERN BLOCK: cache with RoPE and grouped-query attention, same tokens {res['modern_kv']['same']}; "
              f"{size:,} bytes with 2 K/V groups vs {res['modern_kv']['bytes_mha']:,} with 4")
    # ---- speculative SAMPLING (temperature 1): how often the draft's sampled guesses survive
    nano = paths.ARTIFACTS / "scaling" / "nano.npz"
    if nano.exists():
        draft, rng, rows = GPT.load(nano), np.random.default_rng(0), []
        for p in PROMPTS:
            ids = tok.encode(p)
            got, passes = speculative_sample(model, draft, ids, 40, k=4, temperature=1.0, rng=rng)
            rows.append({"prompt": p, "passes": passes, "text": tok.decode(got)})
        res["spec_sample"] = {"temperature": 1.0, "rows": rows}
        print(f"\n4b. SPECULATIVE SAMPLING at temperature 1: {np.mean([r['passes'] for r in rows]):.1f} target passes per 40 tokens")
    (paths.ARTIFACTS / "inference_log.json").write_text(json.dumps(res, indent=1))
    print("\nwrote artifacts/inference_log.json")


if __name__ == "__main__":
    main()
