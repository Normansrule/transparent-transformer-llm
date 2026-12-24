"""Track A, foundations: the numbers of the four Track A lessons, read from the lesson model itself (the aligned
GPT, 153,344 parameters) with the Python package, and written to artifacts/foundations.json. The lesson pages
recompute every one of them from docs/model.js in the browser's own code; the build stops if the two disagree.

  A1 vectors           token embeddings: lengths, dot products, cosine similarity, nearest neighbours
  A2 matrices          the first matrix multiply of block 1, (11 x 64) @ (64 x 192), and every multiply in a pass
  A3 slopes            GELU and its slope, checked by nudging; the chain rule through one MLP neuron, checked by
                       nudging a real weight of the model
  A4 softmax           the next-token scores after the lesson question, their probabilities, temperature, and the
                       cross-entropy of the token the model answers with

    python tools/make_foundations.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from transparent_transformer import GPT, paths  # noqa: E402
from transparent_transformer.tokenizer import BPETokenizer  # noqa: E402

QUESTION = "What is the weather in Los Angeles?"
WORDS = [" sunny", " cold", " Paris", " Tokyo", " weather", " Los"]
H = 1e-4                                               # the nudge for slopes checked by finite differences


def dot(u, v):
    """Multiply matching numbers and add them up."""
    total = 0.0
    for a, b in zip(u, v):
        total += a * b
    return total


def cosine(u, v):
    """The dot product of the two directions: 1 = same way, 0 = at right angles, -1 = opposite."""
    return dot(u, v) / (dot(u, u) ** 0.5 * dot(v, v) ** 0.5)


def matmul(X, W):
    """(n x k) @ (k x m): entry (i, j) is the dot product of row i of X with column j of W."""
    n, k, m = len(X), len(W), len(W[0])
    return [[dot(X[i], [W[r][j] for r in range(k)]) for j in range(m)] for i in range(n)]


def slope_by_nudging(f, x, h=1e-4):
    """Central difference: nudge x both ways and divide the change by the distance."""
    return (f(x + h) - f(x - h)) / (2 * h)


def softmax(z, temperature=1.0):
    """Scores to probabilities: subtract the largest (changes nothing, avoids overflow), exponentiate, normalise."""
    z = np.asarray(z, dtype=np.float64) / temperature
    e = np.exp(z - z.max())
    return e / e.sum()


def gelu(x):
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))


def gelu_slope(x):
    """The exact slope of the tanh GELU, as layers.GELU.backward computes it."""
    a, t = np.sqrt(2 / np.pi), np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3))
    return 0.5 * (1 + t) + 0.5 * x * (1 - t ** 2) * a * (1 + 3 * 0.044715 * x ** 2)


def layer_norm(x, g, b, eps=1e-5):
    mu = x.mean(-1, keepdims=True)
    return (x - mu) / np.sqrt(((x - mu) ** 2).mean(-1, keepdims=True) + eps) * g + b


def build() -> dict:
    tok, m = BPETokenizer.load(paths.TOKENIZER), GPT.load(paths.ALIGNED_MODEL)
    P = {k: v.astype(np.float64) for k, v in m.parameters().items()}
    E = P["embed.tok"]
    one = lambda s: (lambda r: r[0] if len(r) == 1 else None)(tok.encode(s))   # noqa: E731
    out: dict = {"question": QUESTION}

    # A1: vectors
    n = np.linalg.norm(E, axis=1)
    cos = lambda i, j: float(E[i] @ E[j] / (n[i] * n[j]))                    # noqa: E731
    ids = {w: one(w) for w in WORDS}
    nb = {}
    for w, i in ids.items():
        c = E @ E[i] / (n * n[i])
        order = [int(j) for j in np.argsort(-c) if j != i and len(tok.decode([int(j)]).strip()) >= 3][:5]   # as engine.js skips scraps
        nb[w] = [[tok.decode([j]), float(c[j])] for j in order]
    s, c2, t = ids[" sunny"], one(" cloudy"), ids[" Tokyo"]
    out["vectors"] = {"ids": ids, "first8": {w: E[i, :8].tolist() for w, i in ((" sunny", s), (" cloudy", c2), (" Tokyo", t))},
                      "norm": {w: float(n[i]) for w, i in ((" sunny", s), (" cloudy", c2), (" Tokyo", t))},
                      "dot": {"sunny.cloudy": dot(E[s], E[c2]), "sunny.Tokyo": dot(E[s], E[t])},
                      "cos": {"sunny.cloudy": cosine(E[s], E[c2]), "sunny.Tokyo": cosine(E[s], E[t])}, "neighbours": nb}

    # A2: matrices
    prompt = tok.encode(f"<|user|>{QUESTION}<|assistant|>")
    T = len(prompt)
    X = E[prompt] + P["embed.pos"][:T]
    Xh = layer_norm(X, P["block0.ln1.g"], P["block0.ln1.b"])
    W, b = P["block0.attn.qkv.W"], P["block0.attn.qkv.b"]
    Y = Xh @ W + b
    assert np.allclose(np.array(matmul(Xh.tolist(), W.tolist())) + b, Y)          # the loops agree with NumPy
    row = prompt.index(one(" weather"))
    d, ff, V, L = m.cfg.d_model, m.cfg.d_ff, m.cfg.vocab_size, m.cfg.n_layers
    per_block = [("qkv", d, 3 * d), ("attention scores", None, None), ("proj", d, d), ("mlp up", d, ff), ("mlp down", ff, d)]
    macs = L * (T * d * 3 * d + T * d * d + T * d * ff + T * ff * d + 2 * T * T * d // 2 + T * d) + T * d * V
    out["matrices"] = {"T": T, "tokens": [tok.decode([i]) for i in prompt], "row": row, "col": 0,
                       "x_row": Xh[row].tolist(), "w_col": W[:, 0].tolist(), "b": float(b[0]), "y": float(Y[row, 0]),
                       "Y_shape": list(Y.shape), "Y_first": Y[row, :6].tolist(), "macs_qkv": T * d * 3 * d,
                       "matmuls": [[k, a, c] for k, a, c in per_block if a],
                       "macs_output": T * d * V, "d": d, "ff": ff, "V": V, "L": L}

    # A3: slopes
    xs = [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0]
    out["gelu"] = [{"x": x, "g": float(gelu(x)), "slope": float(gelu_slope(x)), "nudge": float(slope_by_nudging(gelu, x, H))} for x in xs]
    # one MLP neuron of block 1 at the last position: the one that fires hardest
    m.forward(np.array([prompt]), capture=True)
    b0 = m.blocks[0]
    x_in = m.captured["stream"][0][0] + m.captured["attn_out"][0][0]                   # the stream entering the MLP
    xh2 = layer_norm(x_in.astype(np.float64), P["block0.ln2.g"], P["block0.ln2.b"])
    U = xh2 @ P["block0.mlp.up.W"] + P["block0.mlp.up.b"]
    j = int(np.argmax(U[-1])); u = float(U[-1, j]); i = int(np.argmax(np.abs(xh2[-1])))
    analytic = float(gelu_slope(u) * xh2[-1, i])
    Wup = P["block0.mlp.up.W"].copy()
    def neuron(wij):
        W2 = Wup.copy(); W2[i, j] = wij
        return float(gelu(xh2[-1] @ W2[:, j] + P["block0.mlp.up.b"][j]))
    nudged = (neuron(Wup[i, j] + H) - neuron(Wup[i, j] - H)) / (2 * H)
    out["chain"] = {"neuron": j, "input": i, "u": u, "h": float(gelu(u)), "slope_gelu": float(gelu_slope(u)), "x_i": float(xh2[-1, i]),
                    "w_ij": float(Wup[i, j]), "analytic": analytic, "nudged": nudged, "pos": T - 1}

    # A4: softmax
    logits = m.forward(np.array([prompt]))[0, -1].astype(np.float64)
    order = np.argsort(-logits)
    soft = softmax
    p = soft(logits)
    ans = tok.encode(" I")[0]
    out["softmax"] = {"top": [[tok.decode([int(k)]), float(logits[k]), float(p[k])] for k in order[:6]],
                      "max": float(logits.max()), "sum_exp": float(np.exp(logits - logits.max()).sum()),
                      "temps": {str(tt): [[tok.decode([int(k)]), float(soft(logits, tt)[k])] for k in order[:3]] for tt in (0.5, 1.0, 2.0)},
                      "answer": " I", "p_answer": float(p[ans]), "ce": float(-np.log(p[ans])), "uniform_ce": float(np.log(V)), "V": V,
                      "entropy": float(-(p * np.log(p + 1e-300)).sum())}
    return out


def main() -> None:
    data = build()
    path = ROOT / "artifacts" / "foundations.json"
    path.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    v, mt, ch, s = data["vectors"], data["matrices"], data["chain"], data["softmax"]
    print("A1", v["cos"], v["dot"], {k: [x[0] for x in n] for k, n in v["neighbours"].items()})
    print("A2", mt["Y_shape"], "y =", mt["y"], "row", mt["tokens"][mt["row"]], "macs_qkv", mt["macs_qkv"])
    print("A3", data["gelu"][4], ch)
    print("A4", s["top"][:3], "p(I)", s["p_answer"], "ce", s["ce"], "uniform", s["uniform_ce"], "entropy", s["entropy"])
    print("wrote", path.relative_to(ROOT))


if __name__ == "__main__":
    main()
