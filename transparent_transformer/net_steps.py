"""Every step of a small multi-layer network, written out so a beginner can follow each number.

The network reads the four measurements of an iris flower (data/iris.csv) and says which of the three species it is:

    inputs (4) -> hidden layer 1 (4 neurons) -> hidden layer 2 (3 neurons) -> output (3 scores) -> softmax

Each hidden layer has its own activation function, chosen from sigmoid, tanh, ReLU and leaky ReLU. The loss is the
cross-entropy of the softmax. Everything is plain NumPy in float64, row vectors as in the rest of the course:

    z = a W + b,   a = f(z)

The browser twin is web/public/js/netmath.js (window.NETMATH); tests/test_net_steps.py checks the two agree on every
activation pair, the forward pass, the backward pass, one gradient descent step and a stochastic gradient descent run,
and checks the backward pass against finite differences.
"""
from __future__ import annotations

import csv
import json
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIZES = [4, 4, 3, 3]                     # inputs, hidden 1, hidden 2, outputs
ACTS = ["sigmoid", "tanh", "relu", "leaky"]
LEAK = 0.01                              # leaky ReLU slope below zero
SEED = 7
FEATURES = ["sepal length", "sepal width", "petal length", "petal width"]
SPECIES = ["setosa", "versicolor", "virginica"]


def mulberry32(seed: int):
    """The same generator as docs/engine.js and grad.js, so Python and the browser draw the same numbers."""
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


# ----------------------------------------------------------------------------------------------------- the data
def load_iris():
    """Training and test rows from data/iris.csv, standardised with the training mean and standard deviation."""
    rows = list(csv.DictReader(open(os.path.join(ROOT, "data", "iris.csv"))))
    keys = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
    raw = {s: [[float(r[k]) for k in keys] for r in rows if r["split"] == s] for s in ("train", "test")}
    lab = {s: [int(r["species"]) for r in rows if r["split"] == s] for s in ("train", "test")}
    tr = np.array(raw["train"])
    mean = tr.mean(axis=0)
    sd = tr.std(axis=0)                  # population standard deviation (divide by n)
    out = {"mean": mean.tolist(), "sd": sd.tolist()}
    for s in ("train", "test"):
        out[s] = {"raw": raw[s], "x": ((np.array(raw[s]) - mean) / sd).tolist(), "y": lab[s]}
    return out


# ----------------------------------------------------------------------------------------------- the parameters
def init(seed: int = SEED):
    """Glorot (Xavier) uniform weights, W[i][j] in +-sqrt(6 / (fan_in + fan_out)); biases uniform in +-0.1.
    Drawn in a fixed order (W1 row by row, b1, W2, b2, W3, b3) so the browser draws exactly the same numbers."""
    r = mulberry32(seed)
    P = {}
    for l in range(3):
        n_in, n_out = SIZES[l], SIZES[l + 1]
        lim = math.sqrt(6 / (n_in + n_out))
        P[f"W{l + 1}"] = np.array([[(2 * r() - 1) * lim for _ in range(n_out)] for _ in range(n_in)])
        P[f"b{l + 1}"] = np.array([(2 * r() - 1) * 0.1 for _ in range(n_out)])
    return P


def copy(P):
    return {k: v.copy() for k, v in P.items()}


# ---------------------------------------------------------------------------------------------- the activations
def act(name, z):
    if name == "sigmoid":
        return 1 / (1 + np.exp(-z))
    if name == "tanh":
        return np.tanh(z)
    if name == "relu":
        return np.maximum(z, 0.0)
    if name == "leaky":
        return np.where(z > 0, z, LEAK * z)
    raise ValueError(name)


def slope(name, z, a):
    """f'(z), written with the output a where that is simpler (sigmoid and tanh). ReLU's slope at exactly 0 is taken as 0."""
    if name == "sigmoid":
        return a * (1 - a)
    if name == "tanh":
        return 1 - a * a
    if name == "relu":
        return (z > 0).astype(float)
    if name == "leaky":
        return np.where(z > 0, 1.0, LEAK)
    raise ValueError(name)


def softmax(z):
    m = z.max(axis=-1, keepdims=True)
    e = np.exp(z - m)
    return e / e.sum(axis=-1, keepdims=True)


# --------------------------------------------------------------------------------------- forward and backward
def forward(P, X, acts):
    """X: (n, 4). Returns every intermediate value. acts = [f1, f2], the two hidden activations."""
    X = np.atleast_2d(np.asarray(X, float))
    z1 = X @ P["W1"] + P["b1"]
    a1 = act(acts[0], z1)
    z2 = a1 @ P["W2"] + P["b2"]
    a2 = act(acts[1], z2)
    z3 = a2 @ P["W3"] + P["b3"]
    p = softmax(z3)
    return {"x": X, "z1": z1, "a1": a1, "z2": z2, "a2": a2, "z3": z3, "p": p}


def loss(F, Y):
    """Mean cross-entropy, -log p[correct species], over the rows."""
    Y = np.atleast_1d(Y)
    return float(-np.mean(np.log(F["p"][np.arange(len(Y)), Y])))


def backward(P, F, Y, acts):
    """The gradient of the mean loss, layer by layer, from the output back to the first layer.

    d3 = (p - onehot(y)) / n               the output delta (softmax and cross-entropy together)
    dW3 = a2^T d3, db3 = sum of d3 rows
    d2 = (d3 W3^T) * f2'(z2)               carried back through W3, times the slope of layer 2
    dW2 = a1^T d2, ...
    """
    Y = np.atleast_1d(Y)
    n = len(Y)
    onehot = np.zeros_like(F["p"])
    onehot[np.arange(n), Y] = 1
    d3 = (F["p"] - onehot) / n
    g = {"d3": d3, "W3": F["a2"].T @ d3, "b3": d3.sum(axis=0)}
    e2 = d3 @ P["W3"].T
    d2 = e2 * slope(acts[1], F["z2"], F["a2"])
    g.update({"e2": e2, "d2": d2, "W2": F["a1"].T @ d2, "b2": d2.sum(axis=0)})
    e1 = d2 @ P["W2"].T
    d1 = e1 * slope(acts[0], F["z1"], F["a1"])
    g.update({"e1": e1, "d1": d1, "W1": F["x"].T @ d1, "b1": d1.sum(axis=0)})
    return g


def step(P, g, lr):
    """One gradient descent update: every weight and bias moves against its slope, w <- w - lr * dL/dw."""
    return {k: P[k] - lr * g[k] for k in P}


def accuracy(P, X, Y, acts):
    return float(np.mean(forward(P, X, acts)["p"].argmax(axis=1) == np.asarray(Y)))


def gd(P, X, Y, acts, lr, epochs):
    """Full-batch gradient descent: one update per epoch, using the average gradient of every training row."""
    P = copy(P)
    curve = [loss(forward(P, X, acts), Y)]
    for _ in range(epochs):
        P = step(P, backward(P, forward(P, X, acts), Y, acts), lr)
        curve.append(loss(forward(P, X, acts), Y))
    return P, curve


def sgd(P, X, Y, acts, lr, epochs, batch, seed=1):
    """Stochastic gradient descent: shuffle the rows each epoch (Fisher-Yates with mulberry32), then one update per
    minibatch of `batch` rows. Records the full training loss after every epoch and the minibatch loss of every update."""
    X = np.asarray(X, float)
    Y = np.asarray(Y)
    P = copy(P)
    r = mulberry32(seed)
    n = len(Y)
    curve = [loss(forward(P, X, acts), Y)]
    mb = []
    for _ in range(epochs):
        order = list(range(n))
        for i in range(n - 1, 0, -1):
            j = int(r() * (i + 1))
            order[i], order[j] = order[j], order[i]
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            F = forward(P, X[idx], acts)
            mb.append(loss(F, Y[idx]))
            P = step(P, backward(P, F, Y[idx], acts), lr)
        curve.append(loss(forward(P, X, acts), Y))
    return P, curve, mb


# ----------------------------------------------------------------------------------------------------- record
LR_GD, LR_SGD, BATCH, EPOCHS, EXAMPLE = 0.5, 0.1, 8, 40, 60


def record():
    """artifacts/net_steps.json: the numbers the browser twin must reproduce, for every pair of activations."""
    D = load_iris()
    X, Y = np.array(D["train"]["x"]), np.array(D["train"]["y"])
    Xt, Yt = np.array(D["test"]["x"]), np.array(D["test"]["y"])
    P0 = init()
    out = {"sizes": SIZES, "seed": SEED, "lr_gd": LR_GD, "lr_sgd": LR_SGD, "batch": BATCH, "epochs": EPOCHS, "example": EXAMPLE,
           "init": {k: v.tolist() for k, v in P0.items()}, "mean": D["mean"], "sd": D["sd"], "runs": {}}
    for f1 in ACTS:
        for f2 in ACTS:
            acts = [f1, f2]
            F = forward(P0, X[EXAMPLE], acts)
            g = backward(P0, F, Y[EXAMPLE:EXAMPLE + 1], acts)
            P1 = step(P0, g, LR_GD)
            Pg, cg = gd(P0, X, Y, acts, LR_GD, EPOCHS)
            Ps, cs, mb = sgd(P0, X, Y, acts, LR_SGD, EPOCHS, BATCH)
            out["runs"][f"{f1}-{f2}"] = {
                "p": F["p"][0].tolist(), "loss": loss(F, Y[EXAMPLE]), "gW1": g["W1"].tolist(), "gb3": g["b3"].tolist(),
                "loss_after": loss(forward(P1, X[EXAMPLE], acts), Y[EXAMPLE]),
                "gd": cg, "sgd": cs, "mb_first": mb[:15], "mb_count": len(mb),
                "acc_gd": accuracy(Pg, Xt, Yt, acts), "acc_sgd": accuracy(Ps, Xt, Yt, acts)}
    return out


if __name__ == "__main__":
    out = record()
    path = os.path.join(ROOT, "artifacts", "net_steps.json")
    json.dump(out, open(path, "w"), indent=0)
    for k, v in out["runs"].items():
        print(f"{k:16s} loss {v['loss']:.4f} -> {v['loss_after']:.4f}   GD {v['gd'][-1]:.4f} ({v['acc_gd']:.0%})   SGD {v['sgd'][-1]:.4f} ({v['acc_sgd']:.0%})")
    sys.exit(0)
