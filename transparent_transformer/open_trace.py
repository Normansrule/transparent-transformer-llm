r"""
OPEN MODELS 3 - EVERY STEP, SIDE BY SIDE, FOR ANY MODEL
=======================================================
Builds the records behind docs/concepts/steps.html: for each step of one forward pass, the equation, the same
equation with the real numbers filled in, which tensor it fills in, and a check that the worked number equals the
model's own tensor. Two model families:

    lesson_steps(...)   the course's GPT-2-style lesson model (LayerNorm, learned positions, GELU, biases).
                        docs/concepts/steps.js builds the same records in the browser; tests/test_steps.py
                        checks that JavaScript and Python agree number by number.
    open_steps(...)     LLaMA-family models from open_model.py (RMSNorm, RoPE, grouped-query attention, SwiGLU,
                        Qwen's biases and q/k normalisation): SmolLM2, Qwen2.5, Qwen3, Llama 3.2.

export_trace(...) runs an open model on one question and writes docs/traces/<model>/trace.json + trace.bin
(float16 tensors) that every concept page can open, labelled as a recorded trace.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

# ------------------------------------------------------------------------- TeX formatting (as steps.js)


def f(v: float, d: int = 3) -> str:
    v = float(v)
    if not math.isfinite(v):
        return "\\infty" if v > 0 else "-\\infty"
    a = abs(v)
    if a != 0 and (a >= 1e4 or a < 1e-3):
        m, e = f"{v:.2e}".split("e")
        return f"{m}\\times 10^{{{int(e)}}}"
    s = f"{v:.{1 if a >= 100 else d}f}"
    return s[1:] if s.startswith("-") and float(s) == 0 else s


def p(v: float) -> str:
    return f"({f(v)})" if v < 0 else f(v)


def terms(items: list[str], n: int, extra: str = "") -> str:
    if len(items) <= 4 or n <= 4:
        return " + ".join(items) + extra
    return f"{' + '.join(items[:3])} + \\cdots + {items[-1]}{extra}"


def vec(a, n: int = 3) -> str:
    return "[" + ",\\ ".join(f(v) for v in a[:n]) + f",\\ \\ldots,\\ {f(a[-1])}]"


def tok(s: str) -> str:
    esc = "".join("\\" + c if c in "{}$&#%_^~" else c for c in str(s).replace("\\", "\\textbackslash "))
    return "\\text{“" + esc.replace(" ", "}{\\scriptstyle\\sqcup}\\text{") + "”}"   # a visible mark for spaces


def dot_terms(a, b, n: int) -> list[str]:
    return [p(a[k]) + DOT + p(b[k]) for k in range(n)]


SEP, THIN, DOT = ",\\ ", "\\,", "\\,{\\cdot}\\,"          # kept out of f-string expressions so Python 3.10 and 3.11 can read this file


def J(s: str) -> str:
    """JSON-style quoting used in the plain-language text, like JSON.stringify in steps.js."""
    return json.dumps(s, ensure_ascii=False)


# ------------------------------------------------------------------------- the lesson model, in NumPy
def lesson_forward(w: dict, ids: list[int], cfg: dict) -> dict:
    """GPT-2-style forward pass of the lesson model with every intermediate kept (float32, like engine.js)."""
    D, H, L = cfg["d_model"], cfg["n_heads"], cfg["n_layers"]
    HD, T = D // H, len(ids)
    ln = lambda x, g, b: (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + 1e-5) * g + b
    gelu = lambda u: 0.5 * u * (1 + np.tanh(np.sqrt(2 / np.pi) * (u + 0.044715 * u ** 3)))
    cap = {"tok_emb": w["embed.tok"][ids], "pos_emb": w["embed.pos"][:T]}
    x = cap["tok_emb"] + cap["pos_emb"]
    cap["x0"] = x
    for l in range(L):
        B, P = f"block{l}.", f"L{l}."
        n1 = ln(x, w[B + "ln1.g"], w[B + "ln1.b"])
        qkv = n1 @ w[B + "attn.qkv.W"] + w[B + "attn.qkv.b"]
        Q, K, V = qkv[:, :D], qkv[:, D:2 * D], qkv[:, 2 * D:]
        Z = np.zeros((T, D), dtype=np.float32)
        for h in range(H):
            s = slice(h * HD, h * HD + HD)
            S = Q[:, s] @ K[:, s].T / np.sqrt(HD)
            S = np.where(np.triu(np.ones((T, T), bool), 1), -np.inf, S)
            A = np.exp(S - S.max(-1, keepdims=True))
            A /= A.sum(-1, keepdims=True)
            cap[f"{P}A{h}"] = A
            Z[:, s] = A @ V[:, s]
        o = Z @ w[B + "attn.proj.W"] + w[B + "attn.proj.b"]
        xm = x + o
        n2 = ln(xm, w[B + "ln2.g"], w[B + "ln2.b"])
        u = n2 @ w[B + "mlp.up.W"] + w[B + "mlp.up.b"]
        g = gelu(u)
        m = g @ w[B + "mlp.down.W"] + w[B + "mlp.down.b"]
        cap.update({P + "ln1": n1, P + "Q": Q, P + "K": K, P + "V": V, P + "heads": Z, P + "attn_out": o, P + "x_mid": xm,
                    P + "ln2": n2, P + "mlp_pre": u, P + "mlp_act": g, P + "mlp_out": m, P + "x_out": xm + m})
        x = xm + m
    cap["h_final"] = ln(x[-1], w["ln_f.g"], w["ln_f.b"])
    cap["logits"] = cap["h_final"] @ w["embed.tok"].T
    return cap


def _softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()


def _sampling_steps(add, z, piece, T, temperature, draw, target, head_name="W_E"):
    """Output, sampling and learning steps: shared by both families (z = the last position's logits)."""
    zmax = float(z.max())
    ex = np.exp(z.astype(np.float64) - zmax)
    Zs = float(ex.sum())
    P = ex / Zs
    order = np.argsort(-P, kind="stable")
    v1, v2 = int(order[0]), int(order[1])
    add(dict(id="softmax", group="output", title="Softmax over the whole vocabulary", plain=f"Scores become probabilities that add up to 1 across all {len(z)} tokens.",
             eq="P(v) = \\frac{e^{z_v - z_{\\max}}}{\\sum_{u} e^{z_u - z_{\\max}}}",
             work=f"\\textstyle\\sum_{{u=1}}^{{{len(z)}}} e^{{z_u - {p(zmax)}}} = {f(Zs)} \\\\ P({tok(piece(v1))}) = \\tfrac{{e^{{{f(z[v1] - zmax)}}}}}{{{f(Zs)}}} = {f(P[v1])}, \\quad P({tok(piece(v2))}) = \\tfrac{{e^{{{f(z[v2] - zmax)}}}}}{{{f(Zs)}}} = {f(P[v2])}",
             op="probs", cells=[[0, v1], [0, v2]], value=float(P[v1]), model=None))
    zt = (z.astype(np.float64) - zmax) / temperature
    pt = np.exp(zt - zt.max())
    pt /= pt.sum()
    ord_t = sorted(range(len(pt)), key=lambda v: -pt[v])
    cum, pick, kpick = 0.0, ord_t[-1], 0
    for k, v in enumerate(ord_t):
        cum += pt[v]
        if draw <= cum:
            pick, kpick = v, k
            break
    cums, cc = [], 0.0
    for k in range(min(kpick + 1, 3) + 1):
        cc += pt[ord_t[k]]
        cums.append(cc)
    add(dict(id="sample", group="sampling", title="Pick the next token",
             plain=f"Greedy decoding takes the top token. Sampling divides the scores by a temperature τ = {temperature:g}, then draws: walk down the tokens adding up probabilities until the total passes a random number u = {draw:g}.",
             eq="P_\\tau(v) = \\frac{e^{z_v/\\tau}}{\\sum_u e^{z_u/\\tau}}, \\qquad \\text{pick the first } v \\text{ with } \\sum_{v' \\preceq v} P_\\tau(v') \\ge u",
             work=f"P_{{{temperature:g}}}: " + ",\\ ".join(f"{tok(piece(v))}\\ {f(pt[v])}" for v in ord_t[:3]) + f",\\ \\ldots \\\\ \\text{{running total }} {SEP.join(f(v) for v in cums)} \\ \\Rightarrow\\ u = {draw:g} \\text{{ picks }} {tok(piece(pick))}",
             op="probs", cells=[[0, pick]], value=pick, model=pick))
    add(dict(id="detok", group="sampling", title="Back to text", plain="The chosen id is looked up in the vocabulary, its bytes are decoded as UTF-8, and the new token is appended to the input for the next round.",
             eq="\\text{text} = \\operatorname{UTF8}^{-1}\\big(\\operatorname{bytes}(t_{T+1})\\big), \\qquad t \\leftarrow [t,\\ t_{T+1}]",
             work=f"t_{{{T}}} = {v1} \\to {tok(piece(v1))} \\quad \\text{{then run all steps again with }} T = {T + 1}",
             op="probs", cells=[[0, v1]], value=v1, model=v1))
    y = v2 if target is None else target
    add(dict(id="loss", group="learning", title="If the right answer were another token: the loss",
             plain=f"Training compares the prediction with the real next token. Suppose it should have been {J(piece(y))}. Cross-entropy is minus the log of the probability given to it: small when the model was confident and right.",
             eq="\\mathcal{L} = -\\log P(y)", work=f"\\mathcal{{L}} = -\\log {f(P[y])} = {f(-math.log(P[y]))}", op="probs", cells=[[0, y]], value=float(-math.log(P[y])), model=None))
    add(dict(id="grad", group="learning", title="Which way to nudge each score",
             plain="The gradient of softmax followed by cross-entropy is strikingly simple: predicted probability minus 1 for the right token, minus 0 for every other. Backpropagation (stage 7) carries this signal back through every step above.",
             eq="\\frac{\\partial \\mathcal{L}}{\\partial z_v} = P(v) - [v = y]",
             work=f"\\tfrac{{\\partial \\mathcal{{L}}}}{{\\partial z_{{{tok(piece(y))}}}}} = {f(P[y])} - 1 = {f(P[y] - 1)}, \\qquad \\tfrac{{\\partial \\mathcal{{L}}}}{{\\partial z_{{{tok(piece(v1))}}}}} = {f(P[v1])} - 0 = {f(P[v1])}",
             op="logits", cells=[[0, y], [0, v1]], value=float(P[y] - 1), model=None))
    return v1, v2, P


def _bpe_step(add, word, states, readable, op_cells):
    add(dict(id="bpe", group="input", title="Bytes merge into tokens",
             plain=f"Byte-pair encoding (BPE) repeatedly glues together the neighbouring pair that was most common in the training text (the lowest merge rank). Here is the word {J(word)}.",
             eq="(a, b) = \\arg\\min_{\\text{adjacent pairs}} \\operatorname{rank}(a, b), \\qquad a\\,b \\to ab",
             work=" \\;\\to\\; ".join("\\,".join(tok(readable(x)) for x in s) for s in states[:7]) + (" \\to \\cdots" if len(states) > 7 else ""),
             op="tokens", cells=op_cells, value=len(states) - 1, model=len(states) - 1))


def _ln_steps(add, op, x, g, b, out, i, grp, sym, sub, cell_row):
    """Three LayerNorm steps (as lnSteps in steps.js)."""
    x = x.astype(np.float64)
    D = len(x)
    mu = x.mean()
    va = ((x - mu) ** 2).mean()
    k = int(np.argmax(np.abs(out)))
    val = g[k] * (x[k] - mu) / math.sqrt(va + 1e-5) + b[k]
    add(dict(id=op + ".mean", group=grp, title="Final layer norm: the mean" if op == "final" else "Layer norm: the mean",
             plain=f"Layer norm rescales each row on its own. First the average of its {D} numbers.",
             eq=f"\\mu_i = \\frac{{1}}{{d}} \\sum_{{k=1}}^{{d}} {sym}_{{i,k}}", work=f"\\mu_{{{i}}} = \\tfrac{{1}}{{{D}}}\\big({terms([p(v) for v in x], D)}\\big) = {f(mu)}",
             op=op, cells=[[cell_row, 0]], value=float(mu), model=None))
    add(dict(id=op + ".var", group=grp, title="Layer norm: the spread", plain="Then the variance: the average squared distance from the mean.",
             eq=f"\\sigma_i^2 = \\frac{{1}}{{d}} \\sum_{{k=1}}^{{d}} ({sym}_{{i,k}} - \\mu_i)^2", work=f"\\sigma_{{{i}}}^2 = \\tfrac{{1}}{{{D}}}\\big({terms(['(' + f(v - mu) + ')^2' for v in x], D)}\\big) = {f(va)}",
             op=op, cells=[[cell_row, 0]], value=float(va), model=None))
    add(dict(id=op + ".norm", group=grp, title="Layer norm: one normalised number", plain=f"Subtract the mean, divide by the spread, then apply the learned scale γ and shift β. Feature {k}:",
             eq=f"\\hat{{x}}_{{i,k}} = \\gamma^{{({sub})}}_k \\, \\frac{{{sym}_{{i,k}} - \\mu_i}}{{\\sqrt{{\\sigma_i^2 + \\epsilon}}}} + \\beta^{{({sub})}}_k, \\quad \\epsilon = 10^{{-5}}",
             work=f"{p(g[k])} \\cdot \\frac{{{p(x[k])} - {p(mu)}}}{{\\sqrt{{{f(va)} + 10^{{-5}}}}}} + {p(b[k])} = {f(val)}",
             op=op, cells=[[cell_row, k]], value=float(val), model=float(out[k])))


def lesson_steps(prompt: str, pos: int | None = None, layer: int = 0, head: int = 0, temperature: float = 0.8,
                 draw: float = 0.42, target: int | None = None, model_path=None) -> list[dict]:
    """The numbers of Steps.build in steps.js (same ids, `value` and `model`), computed independently in Python
    with float64 arithmetic. tests/test_steps.py compares them with the browser's numbers."""
    from . import paths
    from .tokenizer import BPETokenizer
    z = np.load(model_path or paths.ALIGNED_MODEL, allow_pickle=False)
    cfg = json.loads(str(z["__config__"]))
    w = {k: z[k].astype(np.float32) for k in z.files if k != "__config__"}
    tk = BPETokenizer.load(paths.TOKENIZER)
    ids = tk.encode(f"<|user|>{prompt}<|assistant|>")[-cfg["context_length"]:]
    piece = lambda i: tk.decode([i]) if i < 256 + len(tk.merges) else tk.token_str(i)
    pieces = [piece(t) for t in ids]
    T, D, H = len(ids), cfg["d_model"], cfg["n_heads"]
    HD, FF = D // H, cfg["d_ff"]
    cap = lesson_forward(w, ids, cfg)
    i = T - 1 if pos is None else pos
    l, h, L, Bk = layer, head, f"L{layer}.", f"block{layer}."
    steps, add, name = [], None, pieces[i]
    add = steps.append
    by = prompt.encode("utf-8")
    add(dict(id="bytes", group="input", title="Text becomes bytes", value=len(by), model=len(by), op="bytes"))
    widx = max(range(1, T), key=lambda k: (0 if pieces[k].startswith("<|") else len(pieces[k]), -k))
    states = tk.encode_steps(pieces[widx])
    _bpe_step(add, pieces[widx], states, lambda s: s, [[0, widx]])
    add(dict(id="template", group="input", title="The chat template wraps the question", value=T, model=T, op="tokens"))
    e, pe, x0 = cap["tok_emb"][i], cap["pos_emb"][i], cap["x0"][i]
    add(dict(id="tok_emb", group="embedding", value=float(e[0]), model=float(w["embed.tok"][ids[i], 0]), op="tok_emb"))
    add(dict(id="pos_emb", group="embedding", value=float(pe[0]), model=float(w["embed.pos"][i, 0]), op="pos_emb"))
    add(dict(id="x0", group="embedding", value=float(e[0] + pe[0]), model=float(x0[0]), op="x0"))
    xin = cap["x0"][i] if l == 0 else cap[f"L{l - 1}.x_out"][i]
    grp = f"block {l} · attention"
    _ln_steps(add, L + "ln1", xin, w[Bk + "ln1.g"], w[Bk + "ln1.b"], cap[L + "ln1"][i], i, grp, "x", "1", i)
    n1, Wqkv, bq, c = cap[L + "ln1"][i].astype(np.float64), w[Bk + "attn.qkv.W"], w[Bk + "attn.qkv.b"], h * HD
    qv = float(n1 @ Wqkv[:, c] + bq[c])
    add(dict(id="q", group=grp, value=qv, model=float(cap[L + "Q"][i, c]), op=L + "Q"))
    kv = float(n1 @ Wqkv[:, D + c] + bq[D + c])
    add(dict(id="kv", group=grp, value=kv, model=float(cap[L + "K"][i, c]), op=L + "K"))
    Q, K, V = cap[L + "Q"].astype(np.float64), cap[L + "K"].astype(np.float64), cap[L + "V"].astype(np.float64)
    qh = Q[i, c:c + HD]
    scores = np.array([qh @ K[j, c:c + HD] / math.sqrt(HD) if j <= i else -np.inf for j in range(T)])
    A = cap[f"{L}A{h}"]
    js = int(np.argmax(A[i, :i + 1]))
    add(dict(id="score", group=grp, value=float(scores[js]), model=None, op=f"{L}A{h}"))
    add(dict(id="mask", group=grp, value=int(np.isfinite(scores).sum()), model=i + 1, op=f"{L}A{h}"))
    ex = np.exp(scores[:i + 1] - scores[:i + 1].max())
    add(dict(id="softmax_attn", group=grp, value=float(ex[js] / ex.sum()), model=float(A[i, js]), op=f"{L}A{h}"))
    zval = float(sum(A[i, j] * V[j, c] for j in range(i + 1)))
    add(dict(id="mix", group=grp, value=zval, model=float(cap[L + "heads"][i, c]), op=L + "heads"))
    kf = int(np.argmax(np.abs(cap[L + "attn_out"][i])))
    ov = float(cap[L + "heads"][i].astype(np.float64) @ w[Bk + "attn.proj.W"][:, kf] + w[Bk + "attn.proj.b"][kf])
    add(dict(id="proj", group=grp, value=ov, model=float(cap[L + "attn_out"][i, kf]), op=L + "attn_out"))
    add(dict(id="res1", group=grp, value=float(xin[kf] + ov), model=float(cap[L + "x_mid"][i, kf]), op=L + "x_mid"))
    grp = f"block {l} · MLP"
    _ln_steps(add, L + "ln2", cap[L + "x_mid"][i], w[Bk + "ln2.g"], w[Bk + "ln2.b"], cap[L + "ln2"][i], i, grp, "x'", "2", i)
    act = cap[L + "mlp_act"][i]
    nn = int(np.argmax(act))
    uval = float(cap[L + "ln2"][i].astype(np.float64) @ w[Bk + "mlp.up.W"][:, nn] + w[Bk + "mlp.up.b"][nn])
    add(dict(id="up", group=grp, value=uval, model=float(cap[L + "mlp_pre"][i, nn]), op=L + "mlp_pre"))
    gv = 0.5 * uval * (1 + math.tanh(math.sqrt(2 / math.pi) * (uval + 0.044715 * uval ** 3)))
    add(dict(id="gelu", group=grp, value=gv, model=float(act[nn]), op=L + "mlp_act"))
    mval = float(act.astype(np.float64) @ w[Bk + "mlp.down.W"][:, kf] + w[Bk + "mlp.down.b"][kf])
    add(dict(id="down", group=grp, value=mval, model=float(cap[L + "mlp_out"][i, kf]), op=L + "mlp_out"))
    add(dict(id="res2", group=grp, value=float(cap[L + "x_mid"][i, kf] + mval), model=float(cap[L + "x_out"][i, kf]), op=L + "x_out"))
    last = cap[f"L{cfg['n_layers'] - 1}.x_out"][T - 1]
    _ln_steps(add, "final", last, w["ln_f.g"], w["ln_f.b"], cap["h_final"], T - 1, "output", "x^{(L)}", "f", 0)
    zlog = cap["logits"].astype(np.float64)
    v1 = int(np.argmax(zlog))
    add(dict(id="logit", group="output", value=float(cap["h_final"].astype(np.float64) @ w["embed.tok"][v1]), model=float(zlog[v1]), op="logits"))
    _sampling_steps(add, zlog, piece, T, temperature, draw, target)
    return steps


# ------------------------------------------------------------------------- open models (LLaMA family)
def open_steps(model, tk, cap: dict, pieces: list[str], prompt: str, layer: int = 0, head: int = 0,
               temperature: float = 0.8, draw: float = 0.42, target: int | None = None) -> list[dict]:
    from .open_model import silu
    c = model.cfg
    ids, T, D, hd, H, Hk = cap["ids"], len(cap["ids"]), c.d, c.head_dim, c.n_heads, c.n_kv_heads
    rep = H // Hk
    i, l, h = T - 1, layer, head
    g_kv = h // rep
    Lc = cap["layers"][l]
    P, pre = f"L{l}.", f"model.layers.{l}."
    name = pieces[i]
    steps = []
    add = steps.append
    by = prompt.encode("utf-8")
    add(dict(id="bytes", group="input", title="Text becomes bytes", plain="UTF-8 turns every character into one to four whole numbers between 0 and 255. Ordinary letters take one byte each.",
             eq="b = \\operatorname{UTF8}(\\text{text}) \\in \\{0, \\dots, 255\\}^{n}",
             work=",\\ ".join(f"{tok(ch)} \\to {ch.encode('utf-8')[0]}" for ch in prompt[:4]) + f",\\ \\ldots \\quad n = {len(by)}",
             op="tokens", cells=[[0, 0]], value=len(by), model=len(by)))
    # the longest ordinary word piece of the question
    cand = [k for k in range(T) if pieces[k].strip() and not pieces[k].startswith("<|") and tok_is_word(pieces[k])]
    widx = max(cand, key=lambda k: (len(pieces[k]), -k)) if cand else 0
    word_bl = tk.id_to_token[ids[widx]]
    _bpe_step(add, pieces[widx], tk.bpe_steps(word_bl), tk.readable, [[0, widx]])
    add(dict(id="template", group="input", title="The chat template wraps the question",
             plain="Special tokens mark who is speaking (and, for many models, a default system message). The model answers after the assistant marker.",
             eq="t = \\operatorname{BPE}\\big(\\operatorname{template}(\\text{question})\\big)",
             work=f"t = [{SEP.join(str(t) for t in ids[:3])},\\ \\ldots,\\ {ids[-1]}] \\quad T = {T}",
             op="tokens", cells=[[0, 0], [0, T - 1]], value=T, model=T))
    x = cap["embed"][i]
    add(dict(id="embed", group="embedding", title="Look up the token's vector",
             plain=f"Token {J(name)} has id {ids[i]}, so its vector is row {ids[i]} of the {c.vocab_size:,} × {D} embedding table. There is no position vector: position enters later, by rotating queries and keys (RoPE).",
             eq="x^{(0)}_i = W_E[t_i] \\in \\mathbb{R}^{d}", work=f"x^{{(0)}}_{{{i}}} = W_E[{ids[i]}] = {vec(x)}",
             op="embed", cells=[[i, 0], [i, 1], [i, 2]], value=float(x[0]), model=float(model.rows("model.embed_tokens.weight", [ids[i]])[0, 0])))

    def rms_steps(opname, xv, gname, out, grp, sym, cell_row, final=False):
        xv = xv.astype(np.float64)
        ms = float((xv * xv).mean())
        gw = model.w(gname)
        k = int(np.argmax(np.abs(out)))
        val = gw[k] * xv[k] / math.sqrt(ms + c.rms_eps)
        add(dict(id=opname + ".ms", group=grp, title=("Final RMS norm" if final else "RMS norm") + ": the mean square",
                 plain=f"RMS normalisation (root mean square, the modern replacement for layer norm) only rescales: no mean is subtracted and there is no shift. First the average of the {D} squares.",
                 eq=f"\\operatorname{{ms}}_i = \\frac{{1}}{{d}} \\sum_{{k=1}}^{{d}} {sym}_{{i,k}}^2",
                 work=f"\\operatorname{{ms}}_{{{i}}} = \\tfrac{{1}}{{{D}}}\\big({terms(['(' + f(v) + ')^2' for v in xv], D)}\\big) = {f(ms)}",
                 op=opname, cells=[[cell_row, 0]], value=ms, model=None))
        add(dict(id=opname + ".norm", group=grp, title="RMS norm: one normalised number", plain=f"Divide by the root mean square and multiply by the learned gain g. Feature {k}:",
                 eq=f"\\hat{{x}}_{{i,k}} = g_k \\, \\frac{{{sym}_{{i,k}}}}{{\\sqrt{{\\operatorname{{ms}}_i + \\epsilon}}}}, \\quad \\epsilon = {f(c.rms_eps)}",
                 work=f"{p(gw[k])} \\cdot \\frac{{{p(xv[k])}}}{{\\sqrt{{{f(ms)} + {f(c.rms_eps)}}}}} = {f(val)}",
                 op=opname, cells=[[cell_row, k]], value=float(val), model=float(out[k])))

    grp = f"block {l} · attention"
    rms_steps(P + "h", Lc["x_in"][i], pre + "input_layernorm.weight", Lc["h"][i], grp, "x", i)
    hrow = Lc["h"][i].astype(np.float64)
    j = h * hd
    Wq = model.w(pre + "self_attn.q_proj.weight")
    bq = model.w(pre + "self_attn.q_proj.bias") if model.has(pre + "self_attn.q_proj.bias") else None
    qv = float(hrow @ Wq[j] + (bq[j] if bq is not None else 0))
    add(dict(id="q", group=grp, title="One query number",
             plain=f"Every query number is a weighted sum of the {D} normalised numbers. This is the first number of head {h}'s query for {J(name)}" + (" (Qwen2 adds a bias)." if bq is not None else "."),
             eq="q_{i,j} = \\sum_{k=1}^{d} \\hat{x}_{i,k}\\, (W_Q)_{k,j}" + (" + b_j" if bq is not None else ""),
             work=f"q_{{{i},{j}}} = {terms(dot_terms(hrow, Wq[j], D), D)}" + (f" + {p(bq[j])}" if bq is not None else "") + f" = {f(qv)}",
             op=P + "q", cells=[[i, j]], value=qv, model=float(Lc["q_pre"][h, i, 0])))
    qh = Lc["q_pre"][h, i].astype(np.float64)
    if c.qk_norm:
        gq = model.w(pre + "self_attn.q_norm.weight")
        msq = float((qh * qh).mean())
        qn0 = gq[0] * qh[0] / math.sqrt(msq + c.rms_eps)
        add(dict(id="qknorm", group=grp, title="Normalise the query (Qwen3)", plain="Qwen3 applies an RMS norm to each head's query and key, which keeps attention scores in a stable range.",
                 eq="\\tilde{q}_{i,c} = g^{Q}_c \\, \\frac{q_{i,c}}{\\sqrt{\\tfrac{1}{d_h}\\sum_{c'} q_{i,c'}^2 + \\epsilon}}",
                 work=f"\\tilde{{q}}_{{{i},0}} = {p(gq[0])} \\cdot \\frac{{{p(qh[0])}}}{{\\sqrt{{{f(msq)} + {f(c.rms_eps)}}}}} = {f(qn0)}",
                 op=P + "q", cells=[[i, j]], value=float(qn0), model=None))
        qh = (qh / math.sqrt(msq + c.rms_eps) * gq)
    half = hd // 2
    cc = 1 if half > 1 else 0
    ang = i * model.inv_freq[cc]
    q_rot = qh[cc] * math.cos(ang) - qh[cc + half] * math.sin(ang)
    add(dict(id="rope", group=grp, title="Rotate by position (RoPE)",
             plain=f"Rotary position embedding (RoPE) turns each pair of query numbers by an angle that grows with the position, at a different speed for each pair. After this, a query-key dot product depends on how far apart two tokens are. Pair {cc} at position {i}:",
             eq="\\begin{pmatrix} q'_{c} \\\\ q'_{c+d_h/2} \\end{pmatrix} = \\begin{pmatrix} \\cos i\\theta_c & -\\sin i\\theta_c \\\\ \\sin i\\theta_c & \\cos i\\theta_c \\end{pmatrix} \\begin{pmatrix} q_{c} \\\\ q_{c+d_h/2} \\end{pmatrix} \\qquad \\theta_c = \\text{base}^{-2c/d_h}",
             work=f"\\theta_{{{cc}}} = {f(model.inv_freq[cc], 5)}, \\ i\\theta = {f(ang)} \\\\ q'_{{{cc}}} = {p(qh[cc])}\\cos({f(ang)}) - {p(qh[cc + half])}\\sin({f(ang)}) = {f(q_rot)}",
             op=P + "q_rot", cells=[[i, j + cc]], value=float(q_rot), model=float(Lc["q"][h, i, cc])))
    add(dict(id="kv", group=grp, title="Keys and values, shared between heads" if rep > 1 else "Keys and values",
             plain=(f"Grouped-query attention (GQA): this model has {H} query heads but only {Hk} key/value heads, so every {rep} query heads share one. Head {h} reads key/value head {g_kv}. " if rep > 1 else "")
             + "Keys are rotated like queries; values are not.",
             eq="k_i = \\operatorname{RoPE}(\\hat{x}_i W_K), \\qquad v_i = \\hat{x}_i W_V" + (", \\qquad \\text{head } h \\text{ uses } \\lfloor h / r \\rfloor" if rep > 1 else ""),
             work=f"k_{{{i},0}} = {f(Lc['k'][g_kv, i, 0])}, \\quad v_{{{i},0}} = {f(Lc['v'][g_kv, i, 0])}" + (f" \\quad r = {H}/{Hk} = {rep},\\ \\lfloor {h}/{rep} \\rfloor = {g_kv}" if rep > 1 else ""),
             op=P + "k_rot", cells=[[i, g_kv * hd]], value=float(Lc["k"][g_kv, i, 0]), model=float(Lc["k"][g_kv, i, 0])))
    A = Lc["A"][h]
    js = int(np.argmax(A[i, :i + 1]))
    qr, kr = Lc["q"][h, i].astype(np.float64), Lc["k"][g_kv].astype(np.float64)
    sc = np.array([qr @ kr[t] / math.sqrt(hd) for t in range(i + 1)])
    add(dict(id="score", group=grp, title="How well one key answers the query",
             plain=f"Head {h} compares {J(name)}'s {hd}-number query with {J(pieces[js])}'s key, the one it ends up attending to most.",
             eq="s_{i,j} = \\frac{q'_i \\cdot k'_j}{\\sqrt{d_h}}",
             work=f"s_{{{i},{js}}} = \\tfrac{{1}}{{\\sqrt{{{hd}}}}}\\big({terms(dot_terms(qr, kr[js], hd), hd)}\\big) = {f(sc[js])}",
             op=f"{P}A{h}", cells=[[i, js]], value=float(sc[js]), model=float(Lc["S"][h, i, js])))
    add(dict(id="mask", group=grp, title="Mask the future", plain=f"Position {i} may only look at positions 0 to {i}.",
             eq="s_{i,j} \\leftarrow -\\infty \\quad \\text{for } j > i", work=f"s_{{{i}}} = [{SEP.join(f(v) for v in sc[:3])},\\ \\ldots,\\ {f(sc[-1])}]",
             op=f"{P}A{h}", cells=[[i, 0]], value=i + 1, model=i + 1))
    ex = np.exp(sc - sc.max())
    Zs = ex.sum()
    add(dict(id="softmax_attn", group=grp, title="Softmax: scores become weights", plain="Exponentiate, then divide by the total so the row sums to 1.",
             eq="a_{i,j} = \\frac{e^{s_{i,j} - \\max s_i}}{\\sum_{j' \\le i} e^{s_{i,j'} - \\max s_i}}",
             work=f"\\textstyle\\sum = {terms([f(v) for v in ex], len(ex))} = {f(Zs)} \\\\ a_{{{i},{js}}} = \\tfrac{{{f(ex[js])}}}{{{f(Zs)}}} = {f(ex[js] / Zs)}",
             op=f"{P}A{h}", cells=[[i, js]], value=float(ex[js] / Zs), model=float(A[i, js])))
    vv = Lc["v"][g_kv, :i + 1, 0].astype(np.float64)
    zval = float(A[i, :i + 1].astype(np.float64) @ vv)
    add(dict(id="mix", group=grp, title="Blend the values", plain="The head's output is an average of the value vectors, weighted by attention. One number of it:",
             eq="z_{i,c} = \\sum_{j \\le i} a_{i,j}\\, v_{j,c}", work=f"z_{{{i},0}} = {terms([f(A[i, t]) + DOT + p(vv[t]) for t in range(i + 1)], i + 1)} = {f(zval)}",
             op=P + "Z", cells=[[i, j]], value=zval, model=float(Lc["Z"][i, j])))
    o = Lc["o"][i]
    kf = int(np.argmax(np.abs(o)))
    Wo = model.w(pre + "self_attn.o_proj.weight")
    zrow = Lc["Z"][i].astype(np.float64)
    ov = float(zrow @ Wo[kf])
    add(dict(id="proj", group=grp, title="Join the heads and project", plain=f"The {H} heads' outputs sit side by side ({H * hd} numbers) and W_O mixes them back into the stream's {D} features. Feature {kf}:",
             eq="o_{i,k} = \\sum_{c} z_{i,c}\\, (W_O)_{c,k}", work=f"o_{{{i},{kf}}} = {terms(dot_terms(zrow, Wo[kf], H * hd), H * hd)} = {f(ov)}",
             op=P + "o", cells=[[i, kf]], value=ov, model=float(o[kf])))
    xin = Lc["x_in"][i]
    add(dict(id="res1", group=grp, title="Add to the stream (residual)", plain="Attention's result is added to what was there.",
             eq="x'_i = x_i + o_i", work=f"x'_{{{i},{kf}}} = {p(xin[kf])} + {p(ov)} = {f(xin[kf] + ov)}",
             op=P + "x_mid", cells=[[i, kf]], value=float(xin[kf] + ov), model=float(Lc["x_mid"][i, kf])))
    grp = f"block {l} · MLP"
    rms_steps(P + "h2", Lc["x_mid"][i], pre + "post_attention_layernorm.weight", Lc["h2"][i], grp, "x'", i)
    act = Lc["act"][i]
    nn = int(np.argmax(np.abs(act)))
    h2 = Lc["h2"][i].astype(np.float64)
    Wg, Wu, Wd = model.w(pre + "mlp.gate_proj.weight"), model.w(pre + "mlp.up_proj.weight"), model.w(pre + "mlp.down_proj.weight")
    gv, uv = float(h2 @ Wg[nn]), float(h2 @ Wu[nn])
    add(dict(id="gate", group=grp, title="Two widenings: gate and up", plain=f"SwiGLU widens {D} numbers to {c.d_ff} twice, through two different matrices. Neuron {nn} is the most active one here:",
             eq="g_{i,n} = \\hat{x}'_i \\cdot (W_{\\text{gate}})_{:,n}, \\qquad u_{i,n} = \\hat{x}'_i \\cdot (W_{\\text{up}})_{:,n}",
             work=f"g_{{{i},{nn}}} = {terms(dot_terms(h2, Wg[nn], D), D)} = {f(gv)} \\\\ u_{{{i},{nn}}} = {terms(dot_terms(h2, Wu[nn], D), D)} = {f(uv)}",
             op=P + "gate", cells=[[i, nn]], value=gv, model=float(Lc["gate"][i, nn])))
    sg = float(silu(np.float64(gv)))
    add(dict(id="swiglu", group=grp, title="Gate it: SwiGLU", plain="SiLU (sigmoid linear unit) bends the gate, and the result multiplies the up value: the gate decides how much of each up-number gets through.",
             eq="a_{i,n} = \\operatorname{SiLU}(g_{i,n})\\, u_{i,n}, \\qquad \\operatorname{SiLU}(g) = \\frac{g}{1 + e^{-g}}",
             work=f"a_{{{i},{nn}}} = \\frac{{{p(gv)}}}{{1 + e^{{{f(-gv)}}}}} \\cdot {p(uv)} = {f(sg)} \\cdot {p(uv)} = {f(sg * uv)}",
             op=P + "act", cells=[[i, nn]], value=sg * uv, model=float(act[nn])))
    mrow = act.astype(np.float64)
    mval = float(mrow @ Wd[kf])
    add(dict(id="down", group=grp, title="Narrow: back to the stream's width", plain=f"All {c.d_ff} gated numbers are mixed back into {D} features. Feature {kf} again:",
             eq="m_{i,k} = \\sum_{n} a_{i,n}\\, (W_{\\text{down}})_{n,k}", work=f"m_{{{i},{kf}}} = {terms(dot_terms(mrow, Wd[kf], c.d_ff), c.d_ff)} = {f(mval)}",
             op=P + "m", cells=[[i, kf]], value=mval, model=float(Lc["m"][i, kf])))
    add(dict(id="res2", group=grp, title="Add to the stream again",
             plain=f"The block's output. {'Block ' + str(l + 1) + ' starts from here and repeats every step above with its own weights; this model has ' + str(c.n_layers) + ' blocks.' if l < c.n_layers - 1 else 'This was the last block.'}",
             eq="x^{(\\ell+1)}_i = x'_i + m_i", work=f"x^{{({l + 1})}}_{{{i},{kf}}} = {p(Lc['x_mid'][i, kf])} + {p(mval)} = {f(Lc['x_mid'][i, kf] + mval)}",
             op=P + "x_out", cells=[[i, kf]], value=float(Lc["x_mid"][i, kf] + mval), model=float(Lc["x_out"][i, kf])))
    last = cap["layers"][-1]["x_out"][T - 1]
    rms_steps("final", last, "model.norm.weight", cap["final"][T - 1], "output", "x^{(L)}", 0, final=True)
    zlog = cap["logits"][T - 1].astype(np.float64)
    v1 = int(np.argmax(zlog))
    head_name = "model.embed_tokens.weight" if c.tie or not model.has("lm_head.weight") else "lm_head.weight"
    hv = cap["final"][T - 1].astype(np.float64)
    Wv = model.rows(head_name, [v1])[0].astype(np.float64)
    pc = lambda t: tk.decode([t])
    add(dict(id="logit", group="output", title="Score every token in the vocabulary",
             plain=f"Only the last position predicts. Its vector is compared with each of the {c.vocab_size:,} rows of {'the same embedding table (weight tying)' if head_name.startswith('model.embed') else 'the output matrix'}. The highest score:",
             eq="z_v = h \\cdot W[v] = \\sum_{k=1}^{d} h_k\\, W_{v,k}",
             work=f"z_{{{tok(pc(v1))}}} = {terms(dot_terms(hv, Wv, D), D)} = {f(hv @ Wv)}",
             op="logits", cells=[[0, v1]], value=float(hv @ Wv), model=float(zlog[v1])))
    _sampling_steps(add, zlog, pc, T, temperature, draw, target)
    return steps


def tok_is_word(s: str) -> bool:
    return any(ch.isalpha() for ch in s)


# ------------------------------------------------------------------------- recorded traces for the web
OPS = [  # (key in capture, label, stage, equation)
    ("h", "RMS norm 1", "block", "\\hat{x} = g \\odot x / \\sqrt{\\operatorname{ms}(x) + \\epsilon}"),
    ("q_pre", "Queries Q (before RoPE)", "attention", "Q = \\hat{X} W_Q"),
    ("q", "Queries after RoPE", "attention", "Q' = \\operatorname{RoPE}(Q)"),
    ("k", "Keys after RoPE", "attention", "K' = \\operatorname{RoPE}(\\hat{X} W_K)"),
    ("v", "Values V", "attention", "V = \\hat{X} W_V"),
    ("Z", "Heads, joined", "attention", "Z = [A^{(1)}V^{(1)} | \\cdots]"),
    ("o", "Attention output", "attention", "O = Z W_O"),
    ("x_mid", "Residual stream after attention", "block", "x' = x + O"),
    ("h2", "RMS norm 2", "mlp", "\\hat{x}' = \\operatorname{RMSNorm}(x')"),
    ("gate", "MLP gate", "mlp", "G = \\hat{X}' W_{\\text{gate}}"),
    ("up", "MLP up", "mlp", "U = \\hat{X}' W_{\\text{up}}"),
    ("act", "SwiGLU, SiLU(gate) times up", "mlp", "A = \\operatorname{SiLU}(G) \\odot U"),
    ("m", "MLP output", "mlp", "M = A W_{\\text{down}}"),
    ("x_out", "Residual stream after block", "block", "x^{(\\ell+1)} = x' + M"),
]
OP_IDS = {"q_pre": "q", "q": "q_rot", "k": "k_rot"}


def export_trace(model, tk, question: str, out: Path, max_new: int = 40, system: str | None = None,
                 layers: list[int] | None = None, temperature: float = 0.8, draw: float = 0.42) -> Path:
    """Run one question through an open model and write trace.json + trace.bin (float16) for the web pages."""
    t0 = time.time()
    c = model.cfg
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": question}]
    text = tk.chat_prompt(msgs)
    ids = tk.encode(text)
    pieces = [tk.readable(tk.id_to_token[t]) for t in ids]
    cap, cache = {}, model.new_cache()
    logits = model.forward(ids, cache, capture=cap)
    layers = sorted(set(layers if layers is not None else [0, c.n_layers - 1]))
    T, ops, chunks, offset = len(ids), [], [], 0

    def put(op_id, label, stage, data, eq, layer=None, head=None, note=""):
        nonlocal offset
        a = np.asarray(data, dtype=np.float32)
        a16 = np.clip(a, -65000, 65000).astype(np.float16)
        ops.append(dict(id=op_id, label=label, stage=stage, layer=layer, head=head, shape=list(a.shape), offset=offset, eq=eq, note=note))
        chunks.append(a16.tobytes())
        offset += a16.size

    put("tokens", "Token ids", "tokens", np.array(ids), "t = \\operatorname{BPE}(\\text{text})")
    put("embed", "Token embeddings (the stream before block 0)", "embedding", cap["embed"], "x^{(0)}_i = W_E[t_i]")
    for l in layers:
        Lc = cap["layers"][l]
        for key, label, stage, eq in OPS:
            data = Lc[key]
            if data.ndim == 3:                          # (heads, T, d_head) -> (T, heads * d_head)
                data = data.transpose(1, 0, 2).reshape(T, -1)
            put(f"L{l}.{OP_IDS.get(key, key)}", f"{label} (block {l})", stage, data, eq, layer=l)
    for l in range(c.n_layers):                         # attention maps of every block and head are small: keep them all
        for h in range(c.n_heads):
            put(f"L{l}.A{h}", f"Attention weights, head {h} (block {l})", "attention", cap["layers"][l]["A"][h],
                "A^{(h)} = \\operatorname{softmax}(Q'K'^{\\top}/\\sqrt{d_h} + M)", layer=l, head=h)
    put("final", "Final RMS norm, last position", "output", cap["final"][-1], "h = \\operatorname{RMSNorm}(x^{(L)}_T)")
    put("logits", "Scores (logits)", "output", logits[-1], "z = h W^{\\top}")
    z = logits[-1].astype(np.float64)
    pr = np.exp(z - z.max())
    pr /= pr.sum()
    put("probs", "Probabilities", "sampling", pr, "p = \\operatorname{softmax}(z)")
    norms = [[float(np.linalg.norm(cap["layers"][l]["x_out"][t])) for t in range(T)] for l in range(c.n_layers)]
    steps = {str(l): open_steps(model, tk, cap, pieces, question, layer=l, temperature=temperature, draw=draw) for l in layers}
    # the answer, greedily, with each token's top five
    answer, gen, lg = [], [], logits[-1]
    for _ in range(max_new):
        zz = lg.astype(np.float64)
        pp = np.exp(zz - zz.max())
        pp /= pp.sum()
        top = np.argsort(-pp)[:5]
        t = int(top[0])
        gen.append(t)
        answer.append({"id": t, "piece": tk.decode([t]), "p": float(pp[t]), "top": [{"piece": tk.decode([int(u)]), "p": float(pp[u])} for u in top]})
        if t in c.eos_ids:
            break
        lg = model.forward([t], cache)[-1]
    first = np.argsort(-pr)[:10]
    meta = dict(format="tt-trace/1", recorded=time.strftime("%Y-%m-%d %H:%M"), seconds=round(time.time() - t0, 1),
                model=dict(name=c.name, type=c.model_type, params=c.n_params()["total"], d=c.d, layers=c.n_layers, heads=c.n_heads,
                           kv_heads=c.n_kv_heads, head_dim=c.head_dim, d_ff=c.d_ff, vocab=c.vocab_size, rope_theta=c.rope_theta,
                           norm="rms", mlp="swiglu", position="rope", qk_norm=c.qk_norm, attn_bias=c.attn_bias, tie=c.tie),
                prompt=question, text=text, ids=ids, pieces=pieces, recorded_layers=layers, stream_norms=norms,
                top=[{"id": int(v), "piece": tk.decode([int(v)]), "p": float(pr[v])} for v in first],
                answer_text=tk.decode(gen, skip_special=True), answer=answer, ops=ops, steps=steps, bin="trace.bin")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "trace.bin").write_bytes(b"".join(chunks))
    (out / "trace.json").write_text(json.dumps(meta, ensure_ascii=False, default=float), encoding="utf-8")
    _update_index(out.parent, out.name, meta)
    print(f"wrote {out}/trace.json and trace.bin ({offset * 2 / 1e6:.1f} MB) in {time.time() - t0:.0f} s. Answer: {meta['answer_text']!r}")
    return out


def _update_index(folder: Path, name: str, meta: dict) -> None:
    """docs/traces/index.json lists the recorded traces so the pages can offer them."""
    idx_path = folder / "index.json"
    idx = json.loads(idx_path.read_text(encoding="utf-8")) if idx_path.exists() else []
    idx = [e for e in idx if e["folder"] != name] + [dict(folder=name, model=meta["model"]["name"], params=meta["model"]["params"],
                                                          prompt=meta["prompt"], answer=meta["answer_text"], recorded=meta["recorded"])]
    idx_path.write_text(json.dumps(idx, indent=1, ensure_ascii=False), encoding="utf-8")
    js = folder / "index.js"                           # the same list as a script, so pages opened from disk (file://) can read it
    js.write_text("window.TRACE_INDEX = " + json.dumps(idx, ensure_ascii=False) + ";\n", encoding="utf-8")
