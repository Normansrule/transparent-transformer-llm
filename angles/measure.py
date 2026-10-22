"""
MEASURE EVERY ANGLE ON THE REAL MODEL
=====================================
Run:  python angles/measure.py          (about 60 seconds; exit code 1 if any claim fails)

The pages in angles/ look at each idea through many lenses: information theory, physics, statistics, linguistics,
neuroscience, computer systems, history, the critics. Wherever a lens makes a claim that can be MEASURED on this
repository's own model, this script measures it and checks the number printed on the page.

Measurements are cached in angles/measurements.json so tests and pages agree; delete the file to re-measure.
tests/test_angles.py runs the same checks under pytest.
"""
from __future__ import annotations

import bz2
import json
import lzma
import math
import sys
import time
import zlib
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from transparent_transformer import GPT, paths  # noqa: E402
from transparent_transformer.attention import softmax  # noqa: E402
from transparent_transformer.loss import cross_entropy, log_softmax  # noqa: E402
from transparent_transformer.sampling import generate  # noqa: E402
from transparent_transformer.tokenizer import BPETokenizer  # noqa: E402

OUT = Path(__file__).resolve().parent / "measurements.json"
T_CTX, STRIDE = 64, 32
LN2 = math.log(2)


# ============================================================================ shared setup
def setup():
    tok = BPETokenizer.load(paths.TOKENIZER)
    text = (paths.DATA / "pretrain.txt").read_text()
    ids = np.array(tok.encode(text), dtype=np.int64)
    split = int(len(ids) * 0.95)                       # exactly the split pretrain.py uses
    model = GPT.load(paths.BASE_MODEL)
    return tok, text, ids, ids[:split], ids[split:], model


def sliding_windows(val):
    """Every val token predicted once, each with at least STRIDE tokens of context (except the very first)."""
    out = []
    for s in range(0, len(val) - T_CTX, STRIDE):
        x, y = val[s:s + T_CTX], val[s + 1:s + T_CTX + 1]
        first = 0 if s == 0 else T_CTX - STRIDE
        out.append((x, y, first))
    return out


def ln_rows(x, g, b, eps=1e-5):
    mu, var = x.mean(-1, keepdims=True), x.var(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * g + b


def entropy_bits(p, axis=-1):
    return -(p * np.log2(np.clip(p, 1e-30, 1))).sum(axis)


# ============================================================================ measurements
def m_tokens(tok, text, ids, train, val):
    words = text.split()
    wc = np.array(sorted(Counter(words).values(), reverse=True), float)
    tc = np.array(sorted(Counter(ids.tolist()).values(), reverse=True), float)

    def zipf(c, top):
        r = np.arange(1, min(top, len(c)) + 1)
        return float(-np.polyfit(np.log(r), np.log(c[:len(r)]), 1)[0])

    used = len(set(ids.tolist()))
    return {
        "chars": len(text), "tokens": int(len(ids)), "chars_per_token": len(text) / len(ids),
        "distinct_words": len(wc), "vocab_used": used, "vocab": tok.vocab_size,
        "zipf_words": zipf(wc, 200), "zipf_tokens": zipf(tc, 200),
        "strawberry": [tok.token_str(i) for i in tok.encode(" strawberry")],
        "los_angeles": [tok.token_str(i) for i in tok.encode(" Los Angeles")],
        "train_tokens": int(len(train)), "val_tokens": int(len(val)),
    }


def m_prediction(tok, model, train, val):
    """Full validation loss, n-gram baselines, compressors: all in bits, on the same held-out text."""
    W = sliding_windows(val)
    lp_all, conf, correct, ent = [], [], [], []
    lens = {0: [], 1: [], 2: []}
    agree = {0: [], 1: []}
    echo = []
    g, b = model.ln_f.params["g"], model.ln_f.params["b"]
    E = model.embed.params["tok"]
    for x, y, first in W:
        logits = model.forward(x[None], capture=True)[0]
        lsm = log_softmax(logits)
        p = np.exp(lsm)
        lp = lsm[np.arange(T_CTX), y][first:]
        lp_all.append(lp)
        conf.append(p.max(-1)[first:]); correct.append((p.argmax(-1) == y)[first:])
        ent.append(entropy_bits(p)[first:])
        final_top = logits.argmax(-1)[first:]
        for depth, s in enumerate(model.captured["stream"]):           # the logit lens
            ll = log_softmax(ln_rows(s[0], g, b) @ E.T)
            lens[depth].append(-ll[np.arange(T_CTX), y][first:])
            if depth < 2:
                agree[depth].append(ll.argmax(-1)[first:] == final_top)
            if depth == 0:
                echo.append(ll.argmax(-1)[first:] == x[first:])         # tied embeddings: does it echo the input?
    lp_all = np.concatenate(lp_all)
    n = len(lp_all)
    nats = float(-lp_all.mean())
    # characters covered by the predicted tokens: decode each predicted target
    targets = np.concatenate([y[first:] for _, y, first in W])
    n_chars = sum(len(tok.decode([int(t)]).encode()) for t in targets)
    bits_total = float(-lp_all.sum() / LN2)

    # ---- calibration (10 equal-width bins on confidence)
    conf, correct = np.concatenate(conf), np.concatenate(correct)
    bins = np.minimum((conf * 10).astype(int), 9)
    ece = sum(abs(conf[bins == k].mean() - correct[bins == k].mean()) * (bins == k).mean()
              for k in range(10) if (bins == k).any())

    # ---- n-gram baselines, trained on the training tokens, scored on the SAME target tokens
    tr = train.tolist()
    V = 768
    uni = Counter(tr); bi = Counter(zip(tr, tr[1:])); tri = Counter(zip(tr, tr[1:], tr[2:]))
    ctx1 = Counter(tr[:-1]); ctx2 = Counter(zip(tr, tr[1:-1]))
    N = len(tr)

    def p_uni(w): return (uni[w] + 1) / (N + V)
    def p_bi(a, w): return bi[(a, w)] / ctx1[a] if ctx1[a] else 0.0
    def p_tri(a, c, w): return tri[(a, c, w)] / ctx2[(a, c)] if ctx2[(a, c)] else 0.0

    # positions of every scored target inside val (needed for n-gram history)
    pos = np.concatenate([np.arange(s + 1, s + T_CTX + 1)[first:] for s, (_, _, first) in
                          zip(range(0, len(val) - T_CTX, STRIDE), W)])
    vl = val.tolist()

    def ngram_bits(l1, l2, l3):
        tot = 0.0
        for i in pos:
            w = vl[i]
            a = vl[i - 1] if i >= 1 else None
            c2 = (vl[i - 2], vl[i - 1]) if i >= 2 else None
            p = l1 * p_uni(w) + l2 * (p_bi(a, w) if a is not None else 0) + l3 * (p_tri(*c2, w) if c2 else 0)
            tot -= math.log2(p)
        return tot / len(pos)

    bigram = ngram_bits(0.05, 0.95, 0.0)
    trigram = ngram_bits(0.05, 0.25, 0.70)
    unigram = ngram_bits(1.0, 0.0, 0.0)

    # ---- general-purpose compressors, given the training text first (fair: they "know" the corpus too)
    tr_txt = tok.decode(tr).encode(); va_txt = tok.decode(vl).encode()
    comp = {}
    for name, f in [("zlib", lambda b: zlib.compress(b, 9)), ("bz2", lambda b: bz2.compress(b, 9)),
                    ("lzma", lambda b: lzma.compress(b, preset=9 | lzma.PRESET_EXTREME))]:
        comp[name] = {"alone": 8 * len(f(va_txt)) / len(va_txt),
                      "after_train": 8 * (len(f(tr_txt + va_txt)) - len(f(tr_txt))) / len(va_txt)}
    model_bytes = (paths.BASE_MODEL).stat().st_size
    return {
        "scored_tokens": n, "nats_per_token": nats, "bits_per_token": nats / LN2,
        "perplexity": math.exp(nats), "bits_per_char": bits_total / n_chars, "chars_scored": n_chars,
        "mean_entropy_bits": float(np.concatenate(ent).mean()),
        "accuracy_top1": float(correct.mean()), "mean_confidence": float(conf.mean()), "ece": float(ece),
        "uniform_bits": math.log2(V),
        "unigram_bits": unigram, "bigram_bits": bigram, "trigram_bits": trigram,
        "compressors_bits_per_char": comp,
        "model_file_bytes": model_bytes, "corpus_bytes": len(tr_txt) + len(va_txt),
        "logit_lens_bits": [float(np.concatenate(lens[d]).mean() / LN2) for d in range(3)],
        "logit_lens_agree": [float(np.concatenate(agree[d]).mean()) for d in range(2)],
        "logit_lens_echo": float(np.concatenate(echo).mean()),
    }


def m_softmax(model, val):
    """Temperature as a physicist sees it: entropy, free energy, and the Boltzmann identity H = (<E> - F)/T."""
    W = sliding_windows(val)[:20]
    Z = np.concatenate([model.forward(x[None])[0][first:] for x, _, first in W]).astype(np.float64)
    out = {}
    for T in (0.5, 1.0, 2.0):
        p = softmax(Z / T)
        out[str(T)] = {"entropy_bits": float(entropy_bits(p).mean()),
                       "effective_choices": float((2 ** entropy_bits(p)).mean()),
                       "top1_prob": float(p.max(-1).mean())}
    # thermodynamic identity, per row: S = (<E> - F) / T  with E = -z, F = -T ln Z, S in nats
    T = 0.7
    E = -Z
    logZ = np.log(np.exp(-(E - E.min(-1, keepdims=True)) / T).sum(-1)) - E.min(-1) / T
    F = -T * logZ
    p = softmax(Z / T)
    S = -(p * np.log(np.clip(p, 1e-300, 1))).sum(-1)
    U = (p * E).sum(-1)
    out["thermo_max_err"] = float(np.max(np.abs(S - (U - F) / T)))
    # the softmax bottleneck (Yang et al. 2018): logits = h W^T with h in 64 dimensions, so rank <= 64 < 768
    sv = np.linalg.svd(Z, compute_uv=False)
    out["logit_rows"], out["logit_rank"] = int(Z.shape[0]), int((sv > sv[0] * 1e-6).sum())
    return out


def m_attention(model, val):
    W = sliding_windows(val)
    blk = model.blocks
    stats = {f"b{l}h{h}": {"ent": [], "prev": [], "self": [], "first": []} for l in range(2) for h in range(4)}
    for x, _, first in W[:40]:
        model.forward(x[None], capture=True)
        for l, A in enumerate(model.captured["attention"]):
            A = A[0]                                                     # (H, T, T)
            for h in range(A.shape[0]):
                a = A[h][8:]                                             # rows with at least 8 tokens of context
                r = np.arange(8, T_CTX)
                stats[f"b{l}h{h}"]["ent"].append(entropy_bits(a).mean())
                stats[f"b{l}h{h}"]["prev"].append(a[np.arange(len(r)), r - 1].mean())
                stats[f"b{l}h{h}"]["self"].append(a[np.arange(len(r)), r].mean())
                stats[f"b{l}h{h}"]["first"].append(a[:, 0].mean())
    heads = {k: {kk: float(np.mean(vv)) for kk, vv in v.items()} for k, v in stats.items()}

    # attention IS Nadaraya-Watson kernel regression with kernel K(q, k) = exp(q.k / sqrt(d_h))
    x = W[0][0][None]
    model.forward(x, capture=True)
    at = blk[0].attn
    q, k, v = at.q[0, 0], at.k[0, 0], at.v[0, 0]                         # head 0, (T, d_h)
    i = 40
    K = np.exp((q[i] @ k[:i + 1].T) / math.sqrt(q.shape[-1]))
    nw = (K[:, None] * v[:i + 1]).sum(0) / K.sum()
    attn_out = at.weights[0, 0, i] @ v
    cfg = model.cfg
    return {
        "heads": heads,
        "kernel_regression_err": float(np.max(np.abs(nw - attn_out))),
        "uniform_entropy_bits_avg": float(np.mean([math.log2(t + 1) for t in range(8, T_CTX)])),
        "kv_bytes_per_token_fp32": 2 * cfg.n_layers * cfg.d_model * 4,
        "kv_bytes_full_context": 2 * cfg.n_layers * cfg.d_model * 4 * cfg.context_length,
        "gpt3_kv_bytes_per_token_fp16": 2 * 96 * 12288 * 2,
    }


def m_mlp_residual(tok, model, val):
    W = sliding_windows(val)[:40]
    E = model.embed.params["tok"]
    active = {0: [], 1: []}
    ratio = {"attn0": [], "mlp0": [], "attn1": [], "mlp1": []}
    norms_xhat = []
    for x, _, first in W:
        model.forward(x[None], capture=True)
        st = model.captured["stream"]
        for l, bl in enumerate(model.blocks):
            active[l].append((bl.mlp.act.x[0] > 0).mean())
            base = np.linalg.norm(st[l][0], axis=-1)
            ratio[f"attn{l}"].append((np.linalg.norm(model.captured["attn_out"][l][0], axis=-1) / base).mean())
            mid = st[l][0] + model.captured["attn_out"][l][0]
            ratio[f"mlp{l}"].append((np.linalg.norm(model.captured["mlp_out"][l][0], axis=-1)
                                     / np.linalg.norm(mid, axis=-1)).mean())
        norms_xhat.append(np.linalg.norm(model.blocks[0].ln1.xhat[0], axis=-1))
    nx = np.concatenate(norms_xhat)

    # MLP as key-value memory: what does each hidden neuron WRITE? read its output row through the unembedding
    bl = model.blocks[1]
    acts = []
    for x, _, first in W:
        model.forward(x[None]); acts.append(bl.mlp.act.forward(bl.mlp.act.x)[0])
    mean_act = np.concatenate(acts).mean(0)
    top_neurons = np.argsort(-mean_act)[:3]
    Wd = bl.mlp.down.params["W"]
    writes = {int(j): [tok.token_str(int(t)) for t in np.argsort(-(Wd[j] @ E.T))[:6]] for j in top_neurons}
    return {
        "frac_active": [float(np.mean(active[0])), float(np.mean(active[1]))],
        "update_ratio": {k: float(np.mean(v)) for k, v in ratio.items()},
        "xhat_norm_mean": float(nx.mean()), "xhat_norm_max_dev": float(np.max(np.abs(nx - 8.0))),
        "neuron_writes": writes,
    }


def m_embeddings(tok, model):
    E = model.embed.params["tok"].astype(np.float64)
    U = E / np.linalg.norm(E, axis=1, keepdims=True)
    tid = lambda w: tok.encode(w)[0]
    out = {}
    for w in [" hot", " summer", " Paris", " sunny", " Monday"]:
        i = tid(w)
        if len(tok.encode(w)) != 1:
            continue
        sims = U @ U[i]
        order = [int(j) for j in np.argsort(-sims) if j != i][:5]
        out[w.strip()] = [[tok.token_str(j), round(float(sims[j]), 3)] for j in order]
    wx = [" hot", " cold", " warm", " mild", " sunny", " rainy", " snowy", " windy", " dry", " humid"]
    cs = [tid(w) for w in wx if len(tok.encode(w)) == 1]
    S = U[cs] @ U[cs].T
    within = float(S[np.triu_indices(len(cs), 1)].mean())
    rng = np.random.default_rng(0)
    r = rng.integers(256, tok.vocab_size, size=(2000, 2))
    r = r[r[:, 0] != r[:, 1]]
    rand = float(np.mean([U[a] @ U[b] for a, b in r]))
    # analogy: hot - summer + winter -> ?
    v = E[tid(" hot")] - E[tid(" summer")] + E[tid(" winter")]
    sims = U @ (v / np.linalg.norm(v))
    excl = {tid(" hot"), tid(" summer"), tid(" winter")}
    ranked = [int(j) for j in np.argsort(-sims) if j not in excl]
    P = model.embed.params["pos"].astype(np.float64)
    Pu = P / np.linalg.norm(P, axis=1, keepdims=True)
    return {
        "neighbours": out, "weather_words_cos": within, "random_pairs_cos": rand, "weather_words_n": len(cs),
        "analogy_top5": [tok.token_str(j) for j in ranked[:5]], "analogy_rank_cold": ranked.index(tid(" cold")) + 1,
        "pos_cos_adjacent": float(np.mean([Pu[i] @ Pu[i + 1] for i in range(63)])),
        "pos_cos_far": float(np.mean([Pu[i] @ Pu[i + 32] for i in range(32)])),
    }


def batch_grad(model, data, rng, B):
    starts = rng.integers(0, len(data) - T_CTX - 1, size=B)
    x = np.stack([data[s:s + T_CTX] for s in starts]); y = np.stack([data[s + 1:s + T_CTX + 1] for s in starts])
    logits = model.forward(x)
    loss, dlogits = cross_entropy(logits, y)
    model.backward(dlogits)
    return np.concatenate([g.ravel() for g in model.gradients().values()]).astype(np.float64)


def m_gradients(model, train):
    """Robbins-Monro's view: a mini-batch gradient is the true gradient plus noise whose variance falls as 1/B."""
    rng = np.random.default_rng(0)
    big = np.mean([batch_grad(model, train, rng, 32) for _ in range(16)], axis=0)    # 512 windows ~ the true gradient
    out = {}
    for B in (1, 4, 16):
        errs = [np.sum((batch_grad(model, train, rng, B) - big) ** 2) for _ in range(12)]
        out[str(B)] = float(np.mean(errs))
    slope = float(np.polyfit(np.log([1, 4, 16]), np.log([out["1"], out["4"], out["16"]]), 1)[0])
    g1, g2 = batch_grad(model, train, rng, 16), batch_grad(model, train, rng, 16)
    cos = float(g1 @ g2 / np.linalg.norm(g1) / np.linalg.norm(g2))
    # gradient noise scale (McCandlish et al. 2018): B_noise = tr(Sigma) / |G|^2, with tr(Sigma) = E|g_1 - G|^2.
    # |big|^2 over-estimates |G|^2 by tr(Sigma)/512 (big is itself an average of 512 windows), so subtract that.
    G2 = float(big @ big) - out["1"] / 512
    return {"noise_by_batch": out, "noise_slope": slope, "cos_two_batches_16": cos,
            "true_grad_norm": float(np.linalg.norm(big)), "G2_unbiased": G2, "noise_scale_windows": out["1"] / G2}


def m_backprop(model, train):
    rng = np.random.default_rng(1)
    starts = rng.integers(0, len(train) - T_CTX - 1, size=16)
    x = np.stack([train[s:s + T_CTX] for s in starts]); y = np.stack([train[s + 1:s + T_CTX + 1] for s in starts])
    tf, tb = [], []
    for _ in range(7):
        t0 = time.perf_counter(); logits = model.forward(x); t1 = time.perf_counter()
        _, d = cross_entropy(logits, y); model.backward(d); t2 = time.perf_counter()
        tf.append(t1 - t0); tb.append(t2 - t1)
    f, bwd = float(np.median(tf)), float(np.median(tb))
    P = model.num_parameters()
    cfg = model.cfg
    # matrix-multiply FLOPs for one forward pass on this batch (2 per multiply-add)
    BT = 16 * T_CTX
    lin = cfg.n_layers * (cfg.d_model * 3 * cfg.d_model + cfg.d_model * cfg.d_model + 2 * cfg.d_model * cfg.d_ff)
    head = cfg.d_model * cfg.vocab_size
    attn = cfg.n_layers * 2 * T_CTX * cfg.d_model                     # QK^T and AV, per token
    fwd_flops = 2 * BT * (lin + head + attn)
    return {"forward_s": f, "backward_s": bwd, "ratio": bwd / f, "params": P,
            "forward_mode_passes": P, "forward_mode_est_s": P * f,
            "fwd_flops": fwd_flops, "bwd_flops": 2 * fwd_flops,
            "flops_per_token_6P": 6 * P, "flops_per_token_counted": 3 * fwd_flops / BT}


def m_sampling(tok, text, model):
    prompts = ["The climate of", "In summer", "Snow forms when"]
    sents = [s.strip() for s in text.replace("\n", " ").split(". ")]
    known = set(s.rstrip(".") for s in sents)
    out = {}
    for T in (0.0, 0.7, 1.0, 1.5):
        gens, verbatim, total = [], 0, 0
        for pi, p in enumerate(prompts):
            for seed in range(8):
                new = generate(model, tok.encode(p), max_new_tokens=30, temperature=T, top_k=None, top_p=None, seed=seed)
                s = (p + tok.decode(new)).split(".")[0].strip()
                gens.append(s)
                total += 1; verbatim += s in known
        words = " ".join(gens).split()
        bigr = list(zip(words, words[1:]))
        out[str(T)] = {"verbatim": verbatim / total, "distinct2": len(set(bigr)) / max(1, len(bigr)),
                       "example": gens[1]}
    return out


def m_scale(model, train):
    P = model.num_parameters()
    D = 1500 * 16 * T_CTX
    cfg = model.cfg
    emb = cfg.vocab_size * cfg.d_model
    attn_p, mlp_p = 4 * cfg.d_model ** 2, 2 * cfg.d_model * cfg.d_ff
    return {"embedding_share": emb / P, "mlp_share_of_block_matrices": mlp_p / (attn_p + mlp_p),
            "params": P, "tokens_seen": D, "tokens_per_param": D / P, "chinchilla_tokens_per_param": 20,
            "train_flops": 6 * P * D, "gpt3_flops": 3.14e23, "epochs": D / len(train),
            "adam_bytes_fp32": 16 * P, "gpt3_adam_bytes_16": 16 * 175e9}


def m_alignment():
    rl = json.loads((paths.ARTIFACTS / "reward_log.json").read_text())
    dpo = json.loads((paths.ARTIFACTS / "dpo_log.json").read_text())
    # Elo is Bradley-Terry in base 10: 1/(1 + 10^(-d/400)) == sigmoid(d ln10 / 400)
    d = np.linspace(-800, 800, 101)
    elo_err = float(np.max(np.abs(1 / (1 + 10 ** (-d / 400)) - 1 / (1 + np.exp(-d * math.log(10) / 400)))))
    # the KL-regularised optimum is a Bayesian posterior: prior pi_ref, likelihood exp(r / beta)
    rng = np.random.default_rng(0)
    ref = softmax(rng.standard_normal(12)); r = rng.standard_normal(12); beta = 0.5
    post = ref * np.exp(r / beta); post /= post.sum()
    obj = lambda p: float(p @ r - beta * np.sum(p * np.log(p / ref)))
    best_random = max(obj(softmax(np.log(post) + 0.3 * rng.standard_normal(12))) for _ in range(2000))
    return {"elo_err": elo_err, "posterior_obj": obj(post), "best_perturbed_obj": best_random,
            "rm_heldout": rl["acc_heldout"], "dpo_final_acc": float(np.mean(dpo["accuracy"][-10:])),
            "dpo_final_margin": float(dpo["margin"][-1])}


def measure_all():
    t0 = time.time()
    tok, text, ids, train, val, model = setup()
    M = {"tokens": m_tokens(tok, text, ids, train, val)}
    M["prediction"] = m_prediction(tok, model, train, val)
    M["softmax"] = m_softmax(model, val)
    M["attention"] = m_attention(model, val)
    M["mlp_residual"] = m_mlp_residual(tok, model, val)
    M["embeddings"] = m_embeddings(tok, model)
    M["gradients"] = m_gradients(model, train)
    M["backprop"] = m_backprop(model, train)
    M["sampling"] = m_sampling(tok, text, model)
    M["scale"] = m_scale(model, train)
    M["alignment"] = m_alignment()
    M["seconds"] = time.time() - t0
    return M


# ============================================================================ the claims on the pages
CLAIMS = []


def claim(page: str):
    def wrap(fn):
        CLAIMS.append((page, fn))
        return fn
    return wrap


def near(a, b, tol):
    return abs(float(a) - float(b)) <= tol


@claim("01")
def tokens_are_compression(M):
    t = M["tokens"]
    ok = near(t["chars_per_token"], 3.98, 0.01) and t["vocab_used"] == 400 and len(t["strawberry"]) == 7
    ok &= 0.85 <= t["zipf_tokens"] <= 1.15 and 0.95 <= t["zipf_words"] <= 1.3
    return ok, (f"{t['chars_per_token']:.2f} characters per token; {t['vocab_used']} of {t['vocab']} tokens used; "
                f"' strawberry' = {len(t['strawberry'])} pieces; Zipf slope {t['zipf_tokens']:.2f} (tokens), {t['zipf_words']:.2f} (words)")


@claim("02")
def embeddings_follow_the_company_they_keep(M):
    e = M["embeddings"]
    hot = [w for w, _ in e["neighbours"]["hot"]][:3]
    paris = [w for w, _ in e["neighbours"]["Paris"]][:5]
    ok = " cold" in hot and " London" in paris and all(w.strip()[0].isupper() for w in paris)
    ok &= e["weather_words_cos"] > e["random_pairs_cos"] and e["analogy_rank_cold"] > 1
    ok &= e["pos_cos_adjacent"] > 0.8 and e["pos_cos_far"] < 0
    return ok, (f"hot -> {hot} (antonym among the closest); Paris -> {paris[:3]}; analogy hot-summer+winter ranks ' cold' "
                f"#{e['analogy_rank_cold']}; position cos: neighbours {e['pos_cos_adjacent']:.2f}, 32 apart {e['pos_cos_far']:.2f}")


@claim("03")
def prediction_is_compression(M):
    p = M["prediction"]
    c = p["compressors_bits_per_char"]
    ladder = [p["uniform_bits"], p["unigram_bits"], p["bigram_bits"], p["trigram_bits"], p["bits_per_token"]]
    ok = all(a > b for a, b in zip(ladder, ladder[1:])) and near(p["bits_per_token"], 0.458, 0.01)
    ok &= p["bits_per_char"] < c["bz2"]["after_train"] < c["lzma"]["after_train"] < c["zlib"]["after_train"]
    ok &= p["model_file_bytes"] > 3 * p["corpus_bytes"] - 10000 and near(p["perplexity"], 1.37, 0.01)
    return ok, ("bits/token: uniform {:.2f} > unigram {:.2f} > bigram {:.2f} > trigram {:.2f} > transformer {:.3f}; "
                "bits/char: model {:.3f} < bz2 {:.3f} < lzma {:.3f} < zlib {:.3f}").format(
        *ladder, p["bits_per_char"], c["bz2"]["after_train"], c["lzma"]["after_train"], c["zlib"]["after_train"])


@claim("04")
def softmax_is_a_boltzmann_distribution(M):
    s, p = M["softmax"], M["prediction"]
    ok = s["thermo_max_err"] < 1e-10 and s["0.5"]["entropy_bits"] < s["1.0"]["entropy_bits"] < s["2.0"]["entropy_bits"]
    ok &= near(s["1.0"]["effective_choices"], 1.90, 0.05) and near(s["2.0"]["effective_choices"], 9.5, 0.3)
    ok &= p["ece"] < 0.03 and near(p["accuracy_top1"], 0.915, 0.01) and s["logit_rank"] <= 64 < s["logit_rows"]
    return ok, (f"S = (<E> - F)/T to {s['thermo_max_err']:.0e}; effective choices 2^H: T=0.5 {s['0.5']['effective_choices']:.2f}, "
                f"T=1 {s['1.0']['effective_choices']:.2f}, T=2 {s['2.0']['effective_choices']:.1f}; calibration error {p['ece']:.3f} "
                f"(confidence {p['mean_confidence']:.3f} vs accuracy {p['accuracy_top1']:.3f}); {s['logit_rows']} x 768 logits have rank {s['logit_rank']}")


@claim("05")
def attention_is_kernel_regression(M):
    a = M["attention"]
    H = a["heads"]
    ok = a["kernel_regression_err"] < 1e-5 and all(h["ent"] < a["uniform_entropy_bits_avg"] for h in H.values())
    best = max(H, key=lambda k: H[k]["prev"])
    ok &= best == "b0h1" and near(H[best]["prev"], 0.195, 0.01) and a["kv_bytes_per_token_fp32"] == 1024
    return ok, (f"attention = Nadaraya-Watson to {a['kernel_regression_err']:.0e}; head entropy "
                f"{min(h['ent'] for h in H.values()):.2f}-{max(h['ent'] for h in H.values()):.2f} bits vs uniform "
                f"{a['uniform_entropy_bits_avg']:.2f}; most previous-token-like head {best} ({H[best]['prev']:.0%}); KV cache 1 KB/token")


@claim("06")
def mlp_is_sparse_key_value_memory(M):
    m = M["mlp_residual"]
    ok = near(m["frac_active"][0], 0.29, 0.01) and near(m["frac_active"][1], 0.246, 0.01)
    w = m["neuron_writes"]
    sc = M["scale"]
    ok &= len(w) == 3 and near(sc["mlp_share_of_block_matrices"], 2 / 3, 1e-12) and near(sc["embedding_share"], 0.3205, 0.0005)
    return ok, (f"MLP = 2/3 of block weights, embeddings = {sc['embedding_share']:.1%} of all; active neurons: block 0 {m['frac_active'][0]:.0%}, block 1 {m['frac_active'][1]:.0%}; "
                + "; ".join(f"neuron {k} writes {v[:4]}" for k, v in w.items()))


@claim("07")
def residual_stream_and_logit_lens(M):
    m, p = M["mlp_residual"], M["prediction"]
    L = p["logit_lens_bits"]
    ok = m["xhat_norm_max_dev"] < 0.01 and near(m["xhat_norm_mean"], 8.0, 0.005)
    ok &= L[0] > 20 and near(L[1], 1.59, 0.02) and near(L[2], p["bits_per_token"], 1e-9)
    ok &= p["logit_lens_agree"][0] == 0.0 and near(p["logit_lens_agree"][1], 0.70, 0.02) and p["logit_lens_echo"] == 1.0
    ok &= m["update_ratio"]["mlp0"] > 1.5
    u = m["update_ratio"]
    return ok, (f"|xhat| = {m['xhat_norm_mean']:.4f} (sqrt 64 = 8); logit lens bits/token after 0, 1, 2 blocks: "
                f"{L[0]:.1f}, {L[1]:.2f}, {L[2]:.3f}; depth 0 echoes the input token {p['logit_lens_echo']:.0%}; block-1 lens agrees with final {p['logit_lens_agree'][1]:.0%}; "
                f"update size |f(x)|/|x|: attn0 {u['attn0']:.2f}, mlp0 {u['mlp0']:.2f}, attn1 {u['attn1']:.2f}, mlp1 {u['mlp1']:.2f}")


@claim("08")
def minibatch_noise_falls_as_one_over_b(M):
    g = M["gradients"]
    ok = -1.15 <= g["noise_slope"] <= -0.75 and g["cos_two_batches_16"] < 0.3 and 250 < g["noise_scale_windows"] < 600
    n = g["noise_by_batch"]
    return ok, (f"E|g_B - g|^2: B=1 {n['1']:.2f}, B=4 {n['4']:.2f}, B=16 {n['16']:.3f}; log-log slope {g['noise_slope']:.2f} "
                f"(theory -1); two batches of 16 agree with cosine {g['cos_two_batches_16']:.2f}; noise scale ~{g['noise_scale_windows']:.0f} windows vs batch 16")


@claim("09")
def reverse_mode_is_cheap(M):
    b = M["backprop"]
    ok = b["bwd_flops"] == 2 * b["fwd_flops"] and abs(b["flops_per_token_counted"] / b["flops_per_token_6P"] - 1) < 0.08
    ok &= b["forward_mode_passes"] == 153344
    return ok, (f"backward = 2 x forward matmul FLOPs; counted {b['flops_per_token_counted']:,.0f} vs 6P {b['flops_per_token_6P']:,} "
                f"FLOPs/token; forward mode would need {b['forward_mode_passes']:,} passes (~{b['forward_mode_est_s']/3600:.1f} h here) "
                f"vs one backward pass ({b['backward_s']*1000:.0f} ms)")


@claim("10")
def alignment_through_other_eyes(M):
    a = M["alignment"]
    ok = a["elo_err"] < 1e-12 and a["posterior_obj"] >= a["best_perturbed_obj"] and near(a["rm_heldout"], 0.97, 0.005)
    return ok, (f"Elo = Bradley-Terry in base 10 to {a['elo_err']:.0e}; posterior pi_ref*e^(r/beta) beats 2,000 perturbations "
                f"({a['posterior_obj']:.4f} vs {a['best_perturbed_obj']:.4f}); reward model held-out accuracy {a['rm_heldout']:.0%}")


@claim("11")
def sampling_trades_copying_for_novelty(M):
    s = M["sampling"]
    ok = s["0.0"]["distinct2"] < s["0.7"]["distinct2"] < s["1.5"]["distinct2"]
    ok &= s["1.5"]["verbatim"] < s["0.7"]["verbatim"] <= s["0.0"]["verbatim"]
    return ok, ("verbatim training sentences / distinct word pairs: " +
                ", ".join(f"T={T} {s[T]['verbatim']:.0%} / {s[T]['distinct2']:.2f}" for T in s))


@claim("12")
def this_model_on_the_scaling_map(M):
    s = M["scale"]
    ok = near(s["tokens_per_param"], 10.0, 0.05) and near(s["epochs"], 34.3, 0.1) and near(s["train_flops"], 1.413e12, 1e9)
    return ok, (f"{s['tokens_per_param']:.1f} tokens per parameter (Chinchilla ~20); {s['epochs']:.1f} passes over the data; "
                f"{s['train_flops']:.2e} FLOPs, GPT-3 used {s['gpt3_flops']/s['train_flops']:.1e} times more")


def run_all(M=None) -> int:
    M = M or measure_all()
    OUT.write_text(json.dumps(M, indent=1, default=float) + "\n")
    failed = 0
    for page, fn in CLAIMS:
        ok, msg = fn(M)
        failed += not ok
        print(f"  {'PASS' if ok else 'FAIL'}  page {page}  {fn.__name__:<40} {msg}")
    print(f"\n{len(CLAIMS) - failed} of {len(CLAIMS)} claims measured and confirmed ({M['seconds']:.0f} s)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(run_all())
