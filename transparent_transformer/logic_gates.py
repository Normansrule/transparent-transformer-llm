"""
Logic gates learned by neurons: the first lesson of the course shell (docs/learn/gates/).

One neuron (a perceptron with a sigmoid, i.e. logistic regression) can learn AND, OR, NAND and NOR, because a single
straight line separates their 1s from their 0s. It cannot learn XOR (Minsky and Papert 1969): no line separates
(0,1) and (1,0) from (0,0) and (1,1). Add one hidden layer and it can (Rumelhart, Hinton and Williams 1986). Stack
more and the same recipe builds circuits: a half adder, a full adder, a 2-bit adder with two hidden layers.

Every network here is trained the same way, so the only thing that changes is the shape:
    forward     h^(l) = sigma(h^(l-1) W^(l) + b^(l)),  h^(0) = x,  y_hat = h^(L)      (rows are examples: x W, not W x)
    loss        binary cross-entropy, averaged over the n rows and m outputs of the truth table
                loss = -(1 / (n m)) sum [ y log y_hat + (1 - y) log(1 - y_hat) ]
    backward    delta^(L) = (y_hat - y) / (n m)                (the sigmoid's derivative cancels against the loss's)
                dW^(l) = h^(l-1)^T delta^(l),  db^(l) = sum_rows delta^(l)
                delta^(l-1) = (delta^(l) W^(l)^T) * h^(l-1) (1 - h^(l-1))
    update      plain gradient descent, theta <- theta - eta * grad, on the whole truth table every step
    init        Glorot uniform, W ~ U(-a, a), a = sqrt(6 / (fan_in + fan_out)) (Glorot and Bengio 2010); biases 0

docs/learn/js/gates.js does exactly the same arithmetic in JavaScript, so the browser can retrain any network from the
same starting weights and land on the same numbers (tests/test_logic_gates.py checks both).

Run:  python -m transparent_transformer.logic_gates            (prints the results, writes web/public/data/gates.js)
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "web" / "public" / "data" / "gates.js"


# ------------------------------------------------------------------------------------------- truth tables
def table(n_in: int, fn) -> tuple[np.ndarray, np.ndarray]:
    """Every combination of n_in bits (in counting order), and fn's output bits for each."""
    X = np.array(list(itertools.product([0, 1], repeat=n_in)), dtype=np.float64)
    Y = np.array([fn(*map(int, row)) for row in X], dtype=np.float64)
    return X, Y.reshape(len(X), -1)


def add2(a1, a0, b1, b0):
    """2-bit adder: (a1 a0) + (b1 b0) = (s2 s1 s0), e.g. 3 + 2 = 5 -> 1 0 1."""
    s = (2 * a1 + a0) + (2 * b1 + b0)
    return [(s >> 2) & 1, (s >> 1) & 1, s & 1]


# key, name, input names, output names, hidden widths, truth function, steps, learning rate, seed
NETWORKS = [
    ("and", "AND", ["a", "b"], ["a AND b"], [], lambda a, b: [a & b], 3000, 2.0, 0),
    ("or", "OR", ["a", "b"], ["a OR b"], [], lambda a, b: [a | b], 3000, 2.0, 0),
    ("nand", "NAND", ["a", "b"], ["a NAND b"], [], lambda a, b: [1 - (a & b)], 3000, 2.0, 0),
    ("nor", "NOR", ["a", "b"], ["a NOR b"], [], lambda a, b: [1 - (a | b)], 3000, 2.0, 0),
    ("xor1", "XOR with one neuron", ["a", "b"], ["a XOR b"], [], lambda a, b: [a ^ b], 3000, 2.0, 0),
    ("xor", "XOR", ["a", "b"], ["a XOR b"], [2], lambda a, b: [a ^ b], 5000, 2.0, 0),
    ("xnor", "XNOR", ["a", "b"], ["a XNOR b"], [2], lambda a, b: [1 - (a ^ b)], 5000, 2.0, 0),
    ("half", "Half adder", ["a", "b"], ["carry", "sum"], [3], lambda a, b: [a & b, a ^ b], 5000, 2.0, 0),
    ("full", "Full adder", ["a", "b", "carry in"], ["carry out", "sum"], [6], lambda a, b, c: [(a & b) | (c & (a ^ b)), a ^ b ^ c], 6000, 2.0, 0),
    ("add2", "2-bit adder", ["a1", "a0", "b1", "b0"], ["s2", "s1", "s0"], [8, 8], add2, 8000, 2.0, 0),
]


# ------------------------------------------------------------------------------------------- the network
def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def init(sizes: list[int], seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Glorot-uniform weights and zero biases for layer sizes [n_in, ..., n_out]."""
    rng = np.random.default_rng(seed)
    params = []
    for fan_in, fan_out in zip(sizes[:-1], sizes[1:]):
        a = np.sqrt(6.0 / (fan_in + fan_out))
        params.append((rng.uniform(-a, a, size=(fan_in, fan_out)), np.zeros(fan_out)))
    return params


def forward(params, X) -> list[np.ndarray]:
    """Activations of every layer, from the inputs h^(0) = X to the outputs y_hat = h^(L)."""
    hs = [X]
    for W, b in params:
        hs.append(sigmoid(hs[-1] @ W + b))
    return hs


def loss_of(y_hat, Y) -> float:
    eps = 1e-12                                            # keeps log finite if an output saturates to exactly 0 or 1
    return float(-np.mean(Y * np.log(y_hat + eps) + (1 - Y) * np.log(1 - y_hat + eps)))


def grads(params, X, Y):
    """Loss and its gradient with respect to every W and b, by the backward pass written out above."""
    hs = forward(params, X)
    n, m = Y.shape
    delta = (hs[-1] - Y) / (n * m)
    out = [None] * len(params)
    for l in range(len(params) - 1, -1, -1):
        W, _ = params[l]
        out[l] = (hs[l].T @ delta, delta.sum(axis=0))
        if l:
            delta = (delta @ W.T) * hs[l] * (1 - hs[l])
    return loss_of(hs[-1], Y), out


def train(params, X, Y, steps: int, lr: float, every: int = 10, snaps: int = 40):
    """Plain full-batch gradient descent. Returns the trained parameters, the loss every `every` steps (and at the
    last step), and `snaps` snapshots of all parameters at roughly log-spaced steps, for the training scrubber."""
    params = [(W.copy(), b.copy()) for W, b in params]
    marks = sorted(set(np.unique(np.round(np.geomspace(1, steps, snaps - 1)).astype(int)).tolist()) | {0})
    losses, snapshots = [], []
    for step in range(steps + 1):
        if step in marks:
            snapshots.append({"step": step, "params": [[W.tolist(), b.tolist()] for W, b in params]})
        loss, g = grads(params, X, Y)
        if step % every == 0 or step == steps:
            losses.append([step, loss])
        if step == steps:
            break
        params = [(W - lr * gW, b - lr * gb) for (W, b), (gW, gb) in zip(params, g)]
    return params, losses, snapshots


def seed_sweep(n_in, hidden, n_out, fn, steps, lr, seeds=range(100)) -> int:
    """How many of these starting seeds reach 100% on the truth table: small networks can get stuck."""
    X, Y = table(n_in, fn)
    ok = 0
    for s in seeds:
        p, _, _ = train(init([n_in, *hidden, n_out], s), X, Y, steps, lr, every=steps, snaps=2)
        ok += int(np.all((forward(p, X)[-1] > 0.5) == (Y > 0.5)))
    return ok


# the 16 functions of two bits, by their outputs on the rows (a, b) = 00, 01, 10, 11
TWO_BIT = {"0000": "always 0", "0001": "a AND b", "0010": "a AND NOT b", "0011": "a", "0100": "b AND NOT a", "0101": "b",
           "0110": "a XOR b", "0111": "a OR b", "1000": "a NOR b", "1001": "a XNOR b", "1010": "NOT b", "1011": "a OR NOT b",
           "1100": "NOT a", "1101": "b OR NOT a", "1110": "a NAND b", "1111": "always 1"}


def unit_gates(net_acts: list[np.ndarray], margin: float = 0.2) -> list[list[str | None]]:
    """Which two-bit function each unit of a 2-input network computes on its own, read off its real activations on
    the four rows. None where a unit is not decisive (some activation between margin and 1 - margin)."""
    out = []
    for h in net_acts[1:]:
        names = []
        for j in range(h.shape[1]):
            col = h[:, j]
            ok = np.all((col < margin) | (col > 1 - margin))
            names.append(TWO_BIT["".join("1" if v > 0.5 else "0" for v in col)] if ok else None)
        out.append(names)
    return out


def gradient_check(params, X, Y, h: float = 1e-6) -> float:
    """Largest relative difference between the backward pass and central finite differences, over every parameter."""
    _, g = grads(params, X, Y)
    worst = 0.0
    for l, (W, b) in enumerate(params):
        for arr, garr in ((W, g[l][0]), (b, g[l][1])):
            for idx in np.ndindex(arr.shape):
                old = arr[idx]
                arr[idx] = old + h; up, _ = grads(params, X, Y)
                arr[idx] = old - h; down, _ = grads(params, X, Y)
                arr[idx] = old
                fd = (up - down) / (2 * h)
                worst = max(worst, abs(fd - garr[idx]) / max(1e-8, abs(fd) + abs(garr[idx])))
    return worst


def boundary(params, res: int = 33) -> list[list[float]]:
    """The network's output over the square [0, 1] x [0, 1] (2-input networks only): the decision map."""
    g = np.linspace(0, 1, res)
    a, b = np.meshgrid(g, g)                                # row r: b = g[r]; column c: a = g[c]
    out = forward(params, np.c_[a.ravel(), b.ravel()])[-1][:, 0]
    return out.reshape(res, res).tolist()


# ------------------------------------------------------------------------------------------- build
def build() -> dict:
    nets = []
    for key, name, ins, outs, hidden, fn, steps, lr, seed in NETWORKS:
        X, Y = table(len(ins), fn)
        sizes = [len(ins), *hidden, len(outs)]
        p0 = init(sizes, seed)
        p, losses, snaps = train(p0, X, Y, steps, lr)
        hs = forward(p, X)
        correct = int(np.all((hs[-1] > 0.5) == (Y > 0.5), axis=1).sum())
        net = {"key": key, "name": name, "inputs": ins, "outputs": outs, "sizes": sizes, "steps": steps, "lr": lr,
               "seed": seed, "X": X.tolist(), "Y": Y.tolist(),
               "init": [[W.tolist(), b.tolist()] for W, b in p0],
               "params": [[W.tolist(), b.tolist()] for W, b in p],
               "activations": [h.tolist() for h in hs],
               "loss": losses, "snapshots": snaps,
               "final_loss": losses[-1][1], "correct": correct, "rows": len(X),
               "n_params": int(sum(W.size + b.size for W, b in p))}
        if len(ins) == 2:
            net["boundary"] = boundary(p)
            net["unit_gates"] = unit_gates(hs)
        # the backward pass against finite differences, at the starting weights (where gradients are largest)
        net["gradient_check"] = gradient_check([(W.copy(), b.copy()) for W, b in p0], X, Y)
        nets.append(net)
    sweep = {"xor_2_2_1": seed_sweep(2, [2], 1, lambda a, b: [a ^ b], 5000, 2.0),
             "xor_2_4_1": seed_sweep(2, [4], 1, lambda a, b: [a ^ b], 5000, 2.0),
             "seeds": 100, "steps": 5000, "lr": 2.0}
    return {"about": "Generated by python -m transparent_transformer.logic_gates. Real training runs in float64; "
                     "every number is a real weight, activation or loss.", "networks": nets, "sweep": sweep}


def render(data: dict) -> str:
    return "// generated by python -m transparent_transformer.logic_gates; do not edit\nwindow.GATES = " + json.dumps(data, separators=(",", ":")) + ";\n"


def main() -> None:
    data = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(render(data))
    for n in data["networks"]:
        arch = " -> ".join(map(str, n["sizes"]))
        print(f"{n['name']:22s} {arch:14s} {n['n_params']:4d} params  loss {n['final_loss']:.5f}  {n['correct']}/{n['rows']} rows right")
    s = data["sweep"]
    print(f"backward pass against finite differences: worst relative difference {max(n['gradient_check'] for n in data['networks']):.1e}")
    print(f"XOR from {s['seeds']} random starts ({s['steps']} steps): 2-2-1 solves {s['xor_2_2_1']}, 2-4-1 solves {s['xor_2_4_1']}")
    print(f"wrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
