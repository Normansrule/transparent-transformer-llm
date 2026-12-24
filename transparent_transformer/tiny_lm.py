"""A tiny language model small enough to show every number: the same machine as the lesson model, shrunk.

Same design as the 153,344-weight lesson model (docs/engine.js, transformer.py): learned token and position
embeddings, pre-norm blocks of causal multi-head attention and a GELU multi-layer perceptron with residual additions,
a final layer norm, and output scores made with the token embedding again (tied weights). Shrunk to:

    width 16, 2 blocks (stacked, one feeding the next), 2 heads of 8, 64 hidden neurons, window 40

It learns eight lines of made-up weather (LINES), once for each of three ways to turn text into numbers:

    char   one id per character that occurs in the lines
    byte   one id per UTF-8 byte (256 ids); "ã" is two bytes
    bpe    the bytes, plus 40 merges learned from the lines (byte pair encoding, as the lesson model's tokenizer)

Everything is float64 NumPy, written out op by op: forward() keeps every intermediate value and backward() returns
the gradient of every one of them, so the page can show both. The browser twin is web/public/js/slm.js;
tests/test_tiny_lm.py checks it against this file and checks backward() against finite differences.

    python -m transparent_transformer.tiny_lm      # trains the three models (about a minute) and writes
                                                   # web/public/data/slm_models.js and artifacts/tiny_lm.json
"""
from __future__ import annotations

import json
import math
import os
import re

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

LINES = [
    "weather in los angeles? sunny, 75.\n",
    "weather in seattle? rain, 52.\n",
    "weather in chicago? windy, 41.\n",
    "weather in miami? humid, 88.\n",
    "weather in denver? snow, 30.\n",
    "weather in boston? cloudy, 47.\n",
    "weather in são paulo? warm, 81.\n",
    "weather in tokyo? clear, 63.\n",
]
CFG = {"d": 16, "heads": 2, "ff": 64, "layers": 2, "ctx": 40}
ENCODINGS = ["char", "byte", "bpe"]
N_MERGES = 40
STEPS, LR, SEED = 1500, 0.01, 3
WORD = re.compile(r" ?[A-Za-zÀ-ɏ]+| ?[0-9]+| ?[^\sA-Za-z0-9À-ɏ]+|\s+")


# ================================================================================================ tokenizers
def bpe_train(lines, n_merges):
    """Byte pair encoding on the lines' words: repeatedly join the most frequent neighbouring pair (ties: the pair
    with the smaller ids). Returns the merges in order; merge k makes token 256 + k."""
    words = {}
    for ln in lines:
        for w in WORD.findall(ln):
            t = tuple(w.encode("utf-8"))
            words[t] = words.get(t, 0) + 1
    merges = []
    for k in range(n_merges):
        pairs = {}
        for w, c in words.items():
            for a, b in zip(w, w[1:]):
                pairs[(a, b)] = pairs.get((a, b), 0) + c
        if not pairs:
            break
        best = min(pairs, key=lambda p: (-pairs[p], p))
        merges.append([best[0], best[1], pairs[best]])
        new = 256 + k
        nw = {}
        for w, c in words.items():
            out, i = [], 0
            while i < len(w):
                if i < len(w) - 1 and (w[i], w[i + 1]) == best:
                    out.append(new)
                    i += 2
                else:
                    out.append(w[i])
                    i += 1
            nw[tuple(out)] = nw.get(tuple(out), 0) + c
        words = nw
    return merges


class Tokenizer:
    def __init__(self, kind, lines=LINES):
        self.kind = kind
        if kind == "char":
            self.chars = sorted(set("".join(lines)))
            self.size = len(self.chars)
        elif kind == "byte":
            self.size = 256
        else:
            self.merges = bpe_train(lines, N_MERGES)
            self.rank = {(a, b): k for k, (a, b, _) in enumerate(self.merges)}
            self.size = 256 + len(self.merges)
        self.pieces = [self._piece(i) for i in range(self.size)]

    def _bytes(self, i):
        if i < 256:
            return bytes([i])
        a, b, _ = self.merges[i - 256]
        return self._bytes(a) + self._bytes(b)

    def _piece(self, i):
        if self.kind == "char":
            return self.chars[i]
        b = self._bytes(i) if self.kind == "bpe" else bytes([i])
        try:
            return b.decode("utf-8")
        except UnicodeDecodeError:          # part of a character: show the byte itself, like <C3>
            return "".join(f"<{x:02X}>" for x in b)

    def encode(self, text):
        if self.kind == "char":
            return [self.chars.index(c) for c in text]
        if self.kind == "byte":
            return list(text.encode("utf-8"))
        ids = []
        for w in WORD.findall(text):
            t = list(w.encode("utf-8"))
            while len(t) > 1:
                best, br = -1, None
                for i in range(len(t) - 1):
                    r = self.rank.get((t[i], t[i + 1]))
                    if r is not None and (br is None or r < br):
                        best, br = i, r
                if best < 0:
                    break
                a, b = t[best], t[best + 1]
                out, i = [], 0
                while i < len(t):
                    if i < len(t) - 1 and t[i] == a and t[i + 1] == b:
                        out.append(256 + br)
                        i += 2
                    else:
                        out.append(t[i])
                        i += 1
                t = out
            ids += t
        return ids

    def decode(self, ids):
        if self.kind == "char":
            return "".join(self.chars[i] for i in ids)
        return b"".join(self._bytes(i) for i in ids).decode("utf-8", errors="replace")


# ===================================================================================================== model
def gauss(rng):
    return float(rng.standard_normal())


def init(V, seed=SEED, cfg=CFG):
    """GPT-2's recipe: normal weights with standard deviation 0.02 would be lost in rounding at this width, so 0.1
    (0.1 / sqrt(2 * layers) for the two maps that write into the residual stream); biases 0, layer norm gains 1."""
    rng = np.random.default_rng(seed)
    d, ff, L = cfg["d"], cfg["ff"], cfg["layers"]
    n = lambda *s, sd=0.1: rng.normal(0, sd, s)
    P = {"embed.tok": n(V, d), "embed.pos": n(cfg["ctx"], d)}
    for l in range(L):
        p = f"block{l}."
        P.update({p + "ln1.g": np.ones(d), p + "ln1.b": np.zeros(d),
                  p + "attn.qkv.W": n(d, 3 * d), p + "attn.qkv.b": np.zeros(3 * d),
                  p + "attn.proj.W": n(d, d, sd=0.1 / math.sqrt(2 * L)), p + "attn.proj.b": np.zeros(d),
                  p + "ln2.g": np.ones(d), p + "ln2.b": np.zeros(d),
                  p + "mlp.up.W": n(d, ff), p + "mlp.up.b": np.zeros(ff),
                  p + "mlp.down.W": n(ff, d, sd=0.1 / math.sqrt(2 * L)), p + "mlp.down.b": np.zeros(d)})
    P["ln_f.g"] = np.ones(d)
    P["ln_f.b"] = np.zeros(d)
    return P


EPS = 1e-5
GA = math.sqrt(2 / math.pi)


def gelu(v):
    return 0.5 * v * (1 + np.tanh(GA * (v + 0.044715 * v ** 3)))


def gelu_slope(v):
    t = np.tanh(GA * (v + 0.044715 * v ** 3))
    return 0.5 * (1 + t) + 0.5 * v * (1 - t * t) * GA * (1 + 3 * 0.044715 * v * v)


def ln_fwd(x, g, b):
    mu = x.mean(axis=1, keepdims=True)
    var = ((x - mu) ** 2).mean(axis=1, keepdims=True)
    sd = np.sqrt(var + EPS)
    xh = (x - mu) / sd
    return xh * g + b, {"mu": mu[:, 0], "sd": sd[:, 0], "xhat": xh}


def ln_bwd(dy, c, g):
    xh, sd = c["xhat"], c["sd"][:, None]
    dxh = dy * g
    dx = (dxh - dxh.mean(axis=1, keepdims=True) - xh * (dxh * xh).mean(axis=1, keepdims=True)) / sd
    return dx, (dy * xh).sum(axis=0), dy.sum(axis=0)


def forward(P, ids, cfg=CFG):
    """Every intermediate value of one pass over the token ids. C['logp'][t] are the log-probabilities of the token
    after position t."""
    T, d, H = len(ids), cfg["d"], cfg["heads"]
    hd = d // H
    C = {"ids": list(ids), "tok": P["embed.tok"][ids], "pos": P["embed.pos"][:T]}
    x = C["tok"] + C["pos"]
    C["x0"] = x
    C["blocks"] = []
    mask = np.tril(np.ones((T, T), bool))
    for l in range(cfg["layers"]):
        p = f"block{l}."
        B = {"x_in": x}
        B["n1"], B["ln1"] = ln_fwd(x, P[p + "ln1.g"], P[p + "ln1.b"])
        B["qkv"] = B["n1"] @ P[p + "attn.qkv.W"] + P[p + "attn.qkv.b"]
        B["q"], B["k"], B["v"] = B["qkv"][:, :d], B["qkv"][:, d:2 * d], B["qkv"][:, 2 * d:]
        B["scores"], B["att"], B["mix"] = [], [], np.zeros((T, d))
        for h in range(H):
            s = slice(h * hd, (h + 1) * hd)
            S = B["q"][:, s] @ B["k"][:, s].T / math.sqrt(hd)
            S = np.where(mask, S, -np.inf)
            A = np.exp(S - S.max(axis=1, keepdims=True))
            A = A / A.sum(axis=1, keepdims=True)
            B["scores"].append(S)
            B["att"].append(A)
            B["mix"][:, s] = A @ B["v"][:, s]
        B["proj"] = B["mix"] @ P[p + "attn.proj.W"] + P[p + "attn.proj.b"]
        B["x_mid"] = x + B["proj"]
        B["n2"], B["ln2"] = ln_fwd(B["x_mid"], P[p + "ln2.g"], P[p + "ln2.b"])
        B["pre"] = B["n2"] @ P[p + "mlp.up.W"] + P[p + "mlp.up.b"]
        B["up"] = gelu(B["pre"])
        B["down"] = B["up"] @ P[p + "mlp.down.W"] + P[p + "mlp.down.b"]
        B["x_out"] = B["x_mid"] + B["down"]
        x = B["x_out"]
        C["blocks"].append(B)
    C["hf"], C["lnf"] = ln_fwd(x, P["ln_f.g"], P["ln_f.b"])
    C["logits"] = C["hf"] @ P["embed.tok"].T
    m = C["logits"].max(axis=1, keepdims=True)
    C["lse"] = (m + np.log(np.exp(C["logits"] - m).sum(axis=1, keepdims=True)))[:, 0]
    C["logp"] = C["logits"] - C["lse"][:, None]
    return C


def loss(C, targets):
    return float(-np.mean(C["logp"][np.arange(len(targets)), targets]))


def backward(P, C, targets, cfg=CFG, scale=None):
    """The gradient of the mean loss (or of sum / scale) with respect to every weight, and to every intermediate value
    (key 'd' + name), walking the forward pass backwards."""
    T, d, H = len(C["ids"]), cfg["d"], cfg["heads"]
    hd = d // H
    n = scale or len(targets)
    G = {k: np.zeros_like(v) for k, v in P.items()}
    p_ = np.exp(C["logp"])
    dlog = p_.copy()
    dlog[np.arange(T), targets] -= 1
    dlog /= n
    G["dlogits"] = dlog
    G["embed.tok"] += dlog.T @ C["hf"]
    dhf = dlog @ P["embed.tok"]
    G["dhf"] = dhf
    dx, G["ln_f.g"], G["ln_f.b"] = ln_bwd(dhf, C["lnf"], P["ln_f.g"])
    G["blocks"] = [None] * cfg["layers"]
    for l in reversed(range(cfg["layers"])):
        p, B, D = f"block{l}.", C["blocks"][l], {}
        D["x_out"] = dx
        D["down"] = dx
        G[p + "mlp.down.W"] = B["up"].T @ dx
        G[p + "mlp.down.b"] = dx.sum(axis=0)
        D["up"] = dx @ P[p + "mlp.down.W"].T
        D["pre"] = D["up"] * gelu_slope(B["pre"])
        G[p + "mlp.up.W"] = B["n2"].T @ D["pre"]
        G[p + "mlp.up.b"] = D["pre"].sum(axis=0)
        D["n2"] = D["pre"] @ P[p + "mlp.up.W"].T
        dln, G[p + "ln2.g"], G[p + "ln2.b"] = ln_bwd(D["n2"], B["ln2"], P[p + "ln2.g"])
        D["x_mid"] = dx + dln
        D["proj"] = D["x_mid"]
        G[p + "attn.proj.W"] = B["mix"].T @ D["proj"]
        G[p + "attn.proj.b"] = D["proj"].sum(axis=0)
        D["mix"] = D["proj"] @ P[p + "attn.proj.W"].T
        dq, dk, dv = np.zeros((T, d)), np.zeros((T, d)), np.zeros((T, d))
        D["att"], D["scores"] = [], []
        for h in range(H):
            s = slice(h * hd, (h + 1) * hd)
            A = B["att"][h]
            dY = D["mix"][:, s]
            dA = dY @ B["v"][:, s].T
            dv[:, s] = A.T @ dY
            dS = A * (dA - (dA * A).sum(axis=1, keepdims=True))
            dq[:, s] = dS @ B["k"][:, s] / math.sqrt(hd)
            dk[:, s] = dS.T @ B["q"][:, s] / math.sqrt(hd)
            D["att"].append(dA)
            D["scores"].append(dS)
        D["qkv"] = np.concatenate([dq, dk, dv], axis=1)
        G[p + "attn.qkv.W"] = B["n1"].T @ D["qkv"]
        G[p + "attn.qkv.b"] = D["qkv"].sum(axis=0)
        D["n1"] = D["qkv"] @ P[p + "attn.qkv.W"].T
        dln, G[p + "ln1.g"], G[p + "ln1.b"] = ln_bwd(D["n1"], B["ln1"], P[p + "ln1.g"])
        dx = D["x_mid"] + dln
        D["x_in"] = dx
        G["blocks"][l] = D
    G["dx0"] = dx
    np.add.at(G["embed.tok"], C["ids"], dx)
    G["embed.pos"][:T] += dx
    return G


PARAMS = None


def weight_names(P):
    return [k for k in P]


def batch_grad(P, seqs):
    """Mean loss over every predicted token of every line, and its gradient."""
    total = sum(len(s) - 1 for s in seqs)
    G = {k: np.zeros_like(v) for k, v in P.items()}
    L = 0.0
    for s in seqs:
        C = forward(P, s[:-1])
        tg = s[1:]
        L -= C["logp"][np.arange(len(tg)), tg].sum()
        g = backward(P, C, tg, scale=total)
        for k in P:
            G[k] += g[k]
    return L / total, G


def train(kind, steps=STEPS, lr=LR, seed=SEED):
    """Adam (Kingma and Ba, 2015) with beta1 0.9, beta2 0.999, full batch, the learning rate falling linearly to 10%."""
    tok = Tokenizer(kind)
    seqs = [tok.encode(l) for l in LINES]
    assert max(len(s) for s in seqs) <= CFG["ctx"] + 1
    P = init(tok.size, seed)
    P0 = {k: v.copy() for k, v in P.items()}
    m = {k: np.zeros_like(v) for k, v in P.items()}
    v2 = {k: np.zeros_like(v) for k, v in P.items()}
    curve = []
    for t in range(1, steps + 1):
        L, G = batch_grad(P, seqs)
        curve.append(L)
        a = lr * (1 - 0.9 * (t - 1) / steps)
        for k in P:
            m[k] = 0.9 * m[k] + 0.1 * G[k]
            v2[k] = 0.999 * v2[k] + 0.001 * G[k] ** 2
            P[k] -= a * (m[k] / (1 - 0.9 ** t)) / (np.sqrt(v2[k] / (1 - 0.999 ** t)) + 1e-8)
    return tok, P0, P, curve


def as_f32(P):
    """The shipped weights are rounded to 32-bit floats; everything checked later runs on these exact values."""
    return {k: np.asarray(v, np.float32).astype(np.float64) for k, v in P.items()}


def generate(P, tok, prompt, max_new=30):
    """Greedy decoding: append the most likely next token until a line break appears or the window is full."""
    ids = tok.encode(prompt)
    steps = []
    while len(steps) < max_new and len(ids) < CFG["ctx"]:
        C = forward(P, ids)
        nxt = int(np.argmax(C["logp"][-1]))
        steps.append({"id": nxt, "logp": float(C["logp"][-1][nxt])})
        ids.append(nxt)
        if "\n" in tok.decode(ids[len(tok.encode(prompt)):]):
            break
    return ids, steps


def questions():
    return [l.split("?")[0] + "?" for l in LINES]


# ===================================================================================================== record
def main():
    import time
    out_models, record = {}, {"cfg": CFG, "lines": LINES, "steps": STEPS, "lr": LR, "seed": SEED, "n_merges": N_MERGES, "enc": {}}
    for kind in ENCODINGS:
        t0 = time.time()
        tok, P0, P, curve = train(kind)
        P0, P = as_f32(P0), as_f32(P)
        seqs = [tok.encode(l) for l in LINES]
        answers = []
        for q, line in zip(questions(), LINES):
            ids, st = generate(P, tok, q)
            text = tok.decode(ids[len(tok.encode(q)):])
            answers.append({"q": q, "got": text, "right": text == line[len(q):]})
        ex = seqs[0]
        rec = {"vocab": tok.size, "params": int(sum(v.size for v in P.values())), "curve": [round(c, 6) for c in curve[::25]] + [round(curve[-1], 6)],
               "loss_untrained": batch_grad(P0, seqs)[0], "loss_trained": batch_grad(P, seqs)[0], "answers": answers,
               "lengths": [len(s) for s in seqs], "example_ids": ex, "seconds": round(time.time() - t0, 1)}
        for name, W in (("untrained", P0), ("trained", P)):
            C = forward(W, ex[:-1])
            G = backward(W, C, ex[1:])
            rec[name] = {"loss": loss(C, ex[1:]), "logp_last": C["logp"][-1].tolist(), "x_out0": C["blocks"][0]["x_out"][3].tolist(),
                         "g_qkv1": G["block1.attn.qkv.W"][2].tolist(), "g_tok": G["embed.tok"][ex[0]].tolist(), "g_pos0": G["embed.pos"][0].tolist(),
                         "g_lnf": G["ln_f.g"].tolist()}
        record["enc"][kind] = rec
        mdl = {"vocab": tok.size, "pieces": tok.pieces, "untrained": pack(P0), "trained": pack(P)}
        if kind == "char":
            mdl["chars"] = tok.chars
        if kind == "bpe":
            mdl["merges"] = tok.merges
        out_models[kind] = mdl
        print(f"{kind:5s} vocab {tok.size:3d}  weights {rec['params']:,}  loss {rec['loss_untrained']:.3f} -> {rec['loss_trained']:.4f}  "
              f"right {sum(a['right'] for a in answers)}/8  {rec['seconds']} s")
        for a in answers:
            if not a["right"]:
                print("   ", repr(a["q"]), "->", repr(a["got"]))
    js = "/* Generated by python -m transparent_transformer.tiny_lm. The tiny language model's weights, untrained and trained,\n   for each encoding (float32 values). Do not edit. */\nwindow.SLM_MODELS = " + json.dumps(
        {"cfg": CFG, "lines": LINES, "models": out_models}, separators=(",", ":")) + ";\n"
    os.makedirs(os.path.join(ROOT, "web/public/data"), exist_ok=True)
    open(os.path.join(ROOT, "web/public/data/slm_models.js"), "w").write(js)
    json.dump(record, open(os.path.join(ROOT, "artifacts/tiny_lm.json"), "w"), indent=0)


def pack(P):
    """Each weight as [shape, base64 of its little-endian float32 bytes]: a third of the size of JSON numbers."""
    import base64
    return {k: [list(v.shape), base64.b64encode(np.asarray(v, "<f4").tobytes()).decode()] for k, v in P.items()}


def unpack(Q):
    import base64
    return {k: np.frombuffer(base64.b64decode(b), "<f4").astype(np.float64).reshape(shape) for k, (shape, b) in Q.items()}


def load_models():
    """The shipped models, read back from web/public/data/slm_models.js."""
    src = open(os.path.join(ROOT, "web/public/data/slm_models.js")).read()
    data = json.loads(src[src.index("=") + 1:].strip().rstrip(";"))
    return data, {k: {n: unpack(m[n]) for n in ("untrained", "trained")} for k, m in data["models"].items()}


if __name__ == "__main__":
    main()
