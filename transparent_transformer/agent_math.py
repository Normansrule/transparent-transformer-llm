"""The whole agent, every equation: part 1, the network that learns XOR, and the activation comparison.

The network reads two numbers and gives the chance that the answer is 1:

    x (2) -> hidden 1 (4) -> hidden 2 (4) -> hidden 3 (4) -> output (1) -> sigmoid

Row vectors, as everywhere in the course: Z = A W + b, A = f(Z). The whole batch of points goes through at once, so
every step is one matrix product (4 x 2 times 2 x 4 for XOR). Each hidden layer has its own activation, chosen from
seven: linear (none), sigmoid, tanh, ReLU, leaky ReLU, GELU (the tanh form used by GPT-2 and by this course's language
models) and SiLU (the Swish used inside LLaMA's SwiGLU). The output is a sigmoid and the loss the binary
cross-entropy, so the output delta is simply p - y.

Training is plain full-batch gradient descent with the same learning rate for every activation, so the comparison is
fair: what changes is only the function in each layer. Matrix products and sums are written as plain loops in a fixed
order (no BLAS), the same order as the browser twin web/public/js/agentmath.js (window.AGENTMATH), so the two agree
to the last few bits; tests/test_agent_math.py checks them, and the backward pass against finite differences.

    python -m transparent_transformer.agent_math      writes artifacts/agent_math.json (about 2 minutes)
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIZES = [2, 4, 4, 4, 1]
ACTS = ["linear", "sigmoid", "tanh", "relu", "leaky", "gelu", "silu"]
LEAK = 0.01
GA = math.sqrt(2 / math.pi)
LR, EPOCHS, SEEDS, EVERY = 0.5, 2000, 8, 20
WALK = ["tanh", "leaky", "gelu"]          # the walk's activations, one per hidden layer
WALK_SEED = 1
SOLVED = 0.05                            # "solved": every point right and the loss below this


def mulberry32(seed: int):
    """The same generator as docs/engine.js, grad.js and net_steps.py."""
    a = seed & 0xFFFFFFFF

    def imul(x, y):
        return ((x & 0xFFFFFFFF) * (y & 0xFFFFFFFF)) & 0xFFFFFFFF

    def rand():
        nonlocal a
        a = (a + 0x6D2B79F5) & 0xFFFFFFFF
        t = imul(a ^ (a >> 15), 1 | a)
        t = ((t + imul(t ^ (t >> 7), 61 | t)) & 0xFFFFFFFF) ^ t
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296
    return rand


# ------------------------------------------------------------------------------------------------- the tasks
def tasks():
    """Five functions of two inputs. Gates use the four corners; the shapes a 6 x 6 grid on the unit square."""
    corners = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
    g = [i / 5 for i in range(6)]
    grid = [[a, b] for b in g for a in g]
    ring = [1.0 if (a - 0.5) ** 2 + (b - 0.5) ** 2 < 0.3 ** 2 else 0.0 for a, b in grid]
    checker = [1.0 if (a > 0.5) != (b > 0.5) else 0.0 for a, b in grid]
    wave = [1.0 if b > 0.5 + 0.3 * math.sin(2 * math.pi * a) else 0.0 for a, b in grid]
    return {
        "xor": {"name": "XOR", "x": corners, "y": [0.0, 1.0, 1.0, 0.0], "about": "1 when exactly one input is 1"},
        "and": {"name": "AND", "x": corners, "y": [0.0, 0.0, 0.0, 1.0], "about": "1 when both inputs are 1"},
        "ring": {"name": "Ring", "x": grid, "y": ring, "about": "1 inside a circle of radius 0.3 around the centre"},
        "checker": {"name": "Checker", "x": grid, "y": checker, "about": "XOR on the whole square: 1 in two opposite quarters"},
        "wave": {"name": "Wave", "x": grid, "y": wave, "about": "1 above the curve 0.5 + 0.3 sin(2 pi x)"},
    }


# ------------------------------------------------------------------------------------------- the parameters
def init(seed: int, sizes=SIZES):
    """Glorot (Xavier) uniform weights, +-sqrt(6 / (fan_in + fan_out)); biases uniform in +-0.1. Drawn layer by layer,
    W row by row and then b, so the browser draws exactly the same numbers."""
    r = mulberry32(seed)
    P = []
    for l in range(len(sizes) - 1):
        lim = math.sqrt(6 / (sizes[l] + sizes[l + 1]))
        W = np.array([[(2 * r() - 1) * lim for _ in range(sizes[l + 1])] for _ in range(sizes[l])])
        b = np.array([(2 * r() - 1) * 0.1 for _ in range(sizes[l + 1])])
        P.append({"W": W, "b": b})
    return P


# ------------------------------------------------------------------- exp and tanh, written out (bit for bit in both)
LN2_HI, LN2_LO, INV_LN2 = 6.93147180369123816490e-01, 1.90821492927058770002e-10, 1.44269504088896338700e+00
INV_FACT = [1 / math.factorial(k) for k in range(14)]


def xexp(x):
    """e^x as 2^k e^r: k = floor(x / ln 2 + 1/2), r = x - k ln 2 (ln 2 split in two parts so r is exact), then e^r
    from its Taylor series to r^13 by Horner's rule (error below 1e-17 for |r| <= 0.35). Only + - * / and a power of
    two, so Python and the browser get the very same bits; library exp functions can differ in the last bit, and
    2,000 steps of training can blow that up into a different answer."""
    x = np.clip(np.asarray(x, float), -700.0, 700.0)
    k = np.floor(x * INV_LN2 + 0.5)
    r = (x - k * LN2_HI) - k * LN2_LO
    s = np.full_like(r, INV_FACT[13])
    for c in INV_FACT[12::-1]:
        s = s * r + c
    return np.ldexp(s, k.astype(int))


def xtanh(z):
    """tanh z = sign(z) (1 - e^{-2|z|}) / (1 + e^{-2|z|}), with xexp."""
    z = np.asarray(z, float)
    t = xexp(-2 * np.abs(z))
    v = (1 - t) / (1 + t)
    return np.where(z < 0, -v, v)


# -------------------------------------------------------------------------------------------- the activations
def act(name, z):
    if name == "linear":
        return z.copy()
    if name == "sigmoid":
        return 1 / (1 + xexp(-z))
    if name == "tanh":
        return xtanh(z)
    if name == "relu":
        return np.maximum(z, 0.0)
    if name == "leaky":
        return np.where(z > 0, z, LEAK * z)
    if name == "gelu":
        return 0.5 * z * (1 + xtanh(GA * (z + 0.044715 * z * z * z)))
    if name == "silu":
        return z / (1 + xexp(-z))
    raise ValueError(name)


def slope(name, z, a):
    """f'(z). Sigmoid and tanh use the output a; ReLU's slope at exactly 0 is taken as 0."""
    if name == "linear":
        return np.ones_like(z)
    if name == "sigmoid":
        return a * (1 - a)
    if name == "tanh":
        return 1 - a * a
    if name == "relu":
        return np.where(z > 0, 1.0, 0.0)
    if name == "leaky":
        return np.where(z > 0, 1.0, LEAK)
    if name == "gelu":
        t = xtanh(GA * (z + 0.044715 * z * z * z))
        return 0.5 * (1 + t) + 0.5 * z * (1 - t * t) * GA * (1 + 3 * 0.044715 * z * z)
    if name == "silu":
        s = 1 / (1 + xexp(-z))
        return s * (1 + z * (1 - s))
    raise ValueError(name)


def softplus(x):
    """log(1 + e^x), written so it never overflows: max(x, 0) + log(1 + e^-|x|)."""
    return np.maximum(x, 0.0) + np.log1p(xexp(-np.abs(x)))


# ----------------------------------------------------- plain loops in a fixed order (the browser adds the same way)
def mm(A, B):
    """A @ B summed over k from 0 upwards. Works on stacks too: A (..., n, k), B (..., k, m)."""
    out = A[..., :, 0:1] * B[..., 0:1, :]
    for k in range(1, A.shape[-1]):
        out = out + A[..., :, k:k + 1] * B[..., k:k + 1, :]
    return out


def mmT(A, B):
    """A^T @ B: the slope of a weight matrix, summed over the rows (the points) in order."""
    out = A[..., 0, :, None] * B[..., 0, None, :]
    for i in range(1, A.shape[-2]):
        out = out + A[..., i, :, None] * B[..., i, None, :]
    return out


def rowsum(D):
    out = D[..., 0, :]
    for i in range(1, D.shape[-2]):
        out = out + D[..., i, :]
    return out


def mean(v):
    s = v[..., 0]
    for i in range(1, v.shape[-1]):
        s = s + v[..., i]
    return s / v.shape[-1]


# ---------------------------------------------------------------------------------------- forward and backward
def forward(P, X, acts):
    """Every value of the pass. X (n, 2), or a stack (S, n, 2) with a stack of parameters."""
    F = {"A": [X], "Z": []}
    for l, p in enumerate(P):
        Z = mm(F["A"][-1], p["W"]) + p["b"][..., None, :]
        F["Z"].append(Z)
        F["A"].append(act(acts[l], Z) if l < len(P) - 1 else 1 / (1 + xexp(-Z)))
    F["p"] = F["A"][-1][..., 0]
    return F


def loss(F, Y):
    """Binary cross-entropy, -[y log p + (1 - y) log(1 - p)], averaged over the points. With z the output's sum,
    log p = -softplus(-z) and log(1 - p) = -softplus(z), so no logarithm of 0 can happen."""
    z = F["Z"][-1][..., 0]
    return mean(Y * softplus(-z) + (1 - Y) * softplus(z))


def backward(P, F, Y, acts):
    """The gradient of the mean loss, layer by layer from the output back.

    D4 = (p - y) / n                        the output delta: sigmoid and cross-entropy together
    dW = A^T D, db = the column sums of D   for every layer
    E  = D W^T                              the error carried back through the weights
    D  = E * f'(Z)                          times the slope of the layer it reaches
    """
    n = Y.shape[-1]
    D = (F["p"] - Y)[..., None] / n
    g = [None] * len(P)
    E = [None] * len(P)
    Ds = [None] * len(P)
    for l in range(len(P) - 1, -1, -1):
        Ds[l] = D
        g[l] = {"W": mmT(F["A"][l], D), "b": rowsum(D)}
        if l > 0:
            E[l - 1] = mm(D, np.swapaxes(P[l]["W"], -1, -2))
            D = E[l - 1] * slope(acts[l - 1], F["Z"][l - 1], F["A"][l])
    return g, Ds, E


def step(P, g, lr):
    return [{"W": p["W"] - lr * q["W"], "b": p["b"] - lr * q["b"]} for p, q in zip(P, g)]


def right(F, Y):
    """How many points are on the right side of 0.5."""
    return ((F["p"] > 0.5) == (Y > 0.5)).sum(axis=-1)


def train(task, acts, seeds, lr=LR, epochs=EPOCHS, every=EVERY):
    """Full-batch gradient descent from each seed's starting weights, all seeds side by side as one stack.
    Returns the loss every `every` epochs, the final loss, the final count of right points and the first epoch at
    which the run counts as solved (every point right and loss < SOLVED), or -1."""
    X, Y = np.array(task["x"]), np.array(task["y"])
    S = len(seeds)
    inits = [init(s) for s in seeds]
    P = [{"W": np.stack([q[l]["W"] for q in inits]), "b": np.stack([q[l]["b"] for q in inits])} for l in range(len(SIZES) - 1)]
    Xs, Ys = np.broadcast_to(X, (S,) + X.shape), np.broadcast_to(Y, (S,) + Y.shape)
    curve, first = [], np.full(S, -1)
    with np.errstate(all="ignore"):
        for e in range(epochs + 1):
            F = forward(P, Xs, acts)
            L = loss(F, Ys)
            ok = (right(F, Ys) == len(Y)) & (L < SOLVED)
            first = np.where((first < 0) & ok, e, first)
            if e % every == 0:
                curve.append(L.copy())
            if e == epochs:
                break
            P = step(P, backward(P, F, Ys, acts)[0], lr)
    return {"curve": np.array(curve).T, "loss": L, "right": right(F, Ys), "first": first, "P": P}


def finite_diff(P, X, Y, acts, eps=1e-6):
    """The largest gap between the backward pass and (L(w + eps) - L(w - eps)) / 2 eps, over every weight and bias."""
    g = backward(P, forward(P, X, acts), Y, acts)[0]
    worst = 0.0
    for l in range(len(P)):
        for key in ("W", "b"):
            for idx in np.ndindex(P[l][key].shape):
                Q = [{k: v.copy() for k, v in p.items()} for p in P]
                Q[l][key][idx] += eps
                a = loss(forward(Q, X, acts), Y)
                Q[l][key][idx] -= 2 * eps
                b = loss(forward(Q, X, acts), Y)
                worst = max(worst, abs((a - b) / (2 * eps) - g[l][key][idx]))
    return float(worst)


# ------------------------------------------------------------------------------------------------------ record
def tolist(P):
    return [{"W": p["W"].tolist(), "b": p["b"].tolist()} for p in P]


def walk():
    """The page's worked example: XOR with WALK's activations from WALK_SEED, before and after training."""
    T = tasks()["xor"]
    X, Y = np.array(T["x"]), np.array(T["y"])
    P0 = init(WALK_SEED)
    F = forward(P0, X, WALK)
    g, Ds, E = backward(P0, F, Y, WALK)
    P1 = step(P0, g, LR)
    run = train(T, WALK, [WALK_SEED])
    Pn = [{"W": p["W"][0], "b": p["b"][0]} for p in run["P"]]
    Fn = forward(Pn, X, WALK)
    return {"acts": WALK, "seed": WALK_SEED, "init": tolist(P0),
            "Z": [z.tolist() for z in F["Z"]], "A": [a.tolist() for a in F["A"]], "p": F["p"].tolist(), "loss": float(loss(F, Y)),
            "D": [d.tolist() for d in Ds], "E": [e.tolist() for e in E[:-1]], "g": tolist(g),
            "after_step": float(loss(forward(P1, X, WALK), Y)), "fd": finite_diff(P0, X, Y, WALK),
            "trained": tolist(Pn), "p_trained": Fn["p"].tolist(), "loss_trained": float(loss(Fn, Y)),
            "curve": run["curve"][0].tolist(), "first": int(run["first"][0])}


def compare():
    """Every task with the same activation in all three hidden layers, 8 seeds each."""
    out = {}
    seeds = list(range(1, SEEDS + 1))
    for key, T in tasks().items():
        out[key] = {}
        for a in ACTS:
            r = train(T, [a] * 3, seeds)
            out[key][a] = {"loss": r["loss"].tolist(), "right": r["right"].tolist(), "first": r["first"].tolist(),
                           "curve": np.median(r["curve"], axis=0).tolist()}
    return out


def mix(a1):
    """XOR with every activation in layers 2 and 3 for a fixed first layer: solved count and median final loss."""
    T, seeds = tasks()["xor"], list(range(1, SEEDS + 1))
    res = {}
    for a2 in ACTS:
        for a3 in ACTS:
            r = train(T, [a1, a2, a3], seeds)
            solved = int(((r["right"] == len(T["y"])) & (r["loss"] < SOLVED)).sum())
            res[f"{a1}-{a2}-{a3}"] = {"solved": solved, "loss": r["loss"].tolist()}
    return res


def record(workers: int = 4):
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(workers) as ex:
        parts = list(ex.map(mix, ACTS))
        cmp = compare()
    grid = {}
    for p in parts:
        grid.update(p)
    return {"sizes": SIZES, "acts": ACTS, "lr": LR, "epochs": EPOCHS, "seeds": SEEDS, "every": EVERY, "solved_below": SOLVED,
            "leak": LEAK, "tasks": tasks(), "walk": walk(), "compare": cmp, "mix": grid}


if __name__ == "__main__":
    out = record()
    json.dump(out, open(os.path.join(ROOT, "artifacts", "agent_math.json"), "w"), separators=(",", ":"))
    w = out["walk"]
    print(f"walk {w['acts']}: loss {w['loss']:.4f} -> one step {w['after_step']:.4f} -> trained {w['loss_trained']:.6f} (solved at epoch {w['first']}); finite differences {w['fd']:.1e}")
    for key, row in out["compare"].items():
        print(f"{key:8s}" + " ".join(f"{a[:5]:>6s} {sum(1 for l, r in zip(v['loss'], v['right']) if r == len(out['tasks'][key]['y']) and l < SOLVED)}/8" for a, v in row.items()))
    best = sorted(out["mix"].items(), key=lambda kv: (-kv[1]["solved"], float(np.median(kv[1]["loss"]))))
    print("xor mixes, best:", [(k, v["solved"]) for k, v in best[:6]], "worst:", [(k, v["solved"]) for k, v in best[-4:]])
    sys.exit(0)
