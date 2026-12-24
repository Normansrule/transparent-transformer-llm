"""Track C, stage 5: three optimizers on the same small networks.

Plain gradient descent, momentum and Adam train the XOR network (2-2-1) and the 2-bit adder (4-8-8-3) from
transparent_transformer/logic_gates.py: the same Glorot starting weights, the same full-batch gradients from
logic_gates.grads, only the update rule differs. For each optimizer and each learning rate in a small grid, 20
starting seeds train for up to STEPS steps; we record how many reach 100% on the truth table and how many steps the
median one needed. The seed-0 loss curves at each optimizer's best rate and all 20 starting weights go into the json
so the lesson page can re-run every run in the browser (tests/js/check_c5.js checks it gets the same numbers).

    python tools/make_optimizers.py        # writes artifacts/optimizers.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from transparent_transformer import logic_gates as lg  # noqa: E402

SEEDS = 20
STEPS = 4000
BETA, B1, B2, EPS = 0.9, 0.9, 0.999, 1e-8
TASKS = [("xor", [2, 2, 1], lambda a, b: [a ^ b], 2), ("add2", [4, 8, 8, 3], lg.add2, 4)]
RATES = {"gd": [0.5, 1, 2, 4, 8], "momentum": [0.05, 0.1, 0.2, 0.5, 1], "adam": [0.003, 0.01, 0.03, 0.1, 0.3]}
NAMES = {"gd": "Plain gradient descent", "momentum": "Momentum (β = 0.9)", "adam": "Adam (β₁ = 0.9, β₂ = 0.999)"}


def run(opt: str, params, X, Y, lr: float, steps: int = STEPS, every: int = 0):
    """Train with one optimizer. Returns the first step at which every truth-table row is right (or None), the final
    loss, and (if every > 0) the loss every `every` steps."""
    p = [[W.copy(), b.copy()] for W, b in params]
    m = [[np.zeros_like(W), np.zeros_like(b)] for W, b in params]
    v = [[np.zeros_like(W), np.zeros_like(b)] for W, b in params]
    solved, curve = None, []
    for t in range(steps + 1):
        loss, g = lg.grads(p, X, Y)
        if solved is None and np.all((lg.forward(p, X)[-1] > 0.5) == (Y > 0.5)):
            solved = t
        if every and (t % every == 0 or t == steps):
            curve.append(round(loss, 6))
        if t == steps:
            break
        for l, (gW, gb) in enumerate(g):
            for k, gr in ((0, gW), (1, gb)):
                if opt == "gd":
                    p[l][k] = p[l][k] - lr * gr
                elif opt == "momentum":                     # heavy ball: v ← βv + g, θ ← θ − η v
                    m[l][k] = BETA * m[l][k] + gr
                    p[l][k] = p[l][k] - lr * m[l][k]
                else:                                       # Adam with bias correction
                    m[l][k] = B1 * m[l][k] + (1 - B1) * gr
                    v[l][k] = B2 * v[l][k] + (1 - B2) * gr * gr
                    mh, vh = m[l][k] / (1 - B1 ** (t + 1)), v[l][k] / (1 - B2 ** (t + 1))
                    p[l][k] = p[l][k] - lr * mh / (np.sqrt(vh) + EPS)
    return solved, loss, curve


def build() -> dict:
    out = {"steps": STEPS, "seeds": SEEDS, "beta": BETA, "b1": B1, "b2": B2, "eps": EPS, "names": NAMES, "tasks": {}}
    for key, sizes, fn, n_in in TASKS:
        X, Y = lg.table(n_in, fn)
        inits = [lg.init(sizes, s) for s in range(SEEDS)]
        task = {"sizes": sizes, "X": X.tolist(), "Y": Y.tolist(),
                "inits": [[[W.tolist(), b.tolist()] for W, b in p] for p in inits], "grid": {}, "best": {}, "curves": {}}
        for opt, rates in RATES.items():
            rows = []
            for lr in rates:
                res = [run(opt, p, X, Y, lr) for p in inits]
                steps = sorted(r[0] for r in res if r[0] is not None)
                rows.append({"lr": lr, "solved": len(steps), "median": float(np.median(steps)) if steps else None,
                             "per_seed": [r[0] for r in res], "final_loss": [round(r[1], 6) for r in res]})
                print(f"{key:5s} {opt:9s} lr={lr:<6} solved {len(steps):2d}/{SEEDS}  median {rows[-1]['median']}")
            task["grid"][opt] = rows
            # best rate: most seeds solved, then fewest median steps
            best = max(rows, key=lambda r: (r["solved"], -(r["median"] or 1e9)))
            task["best"][opt] = best["lr"]
            _, _, curve = run(opt, inits[0], X, Y, best["lr"], every=10)
            task["curves"][opt] = curve
        out["tasks"][key] = task
    return out


def main() -> None:
    data = build()
    path = ROOT / "artifacts" / "optimizers.json"
    path.write_text(json.dumps(data, separators=(",", ":")) + "\n", encoding="utf-8")
    print("wrote", path.relative_to(ROOT), f"{path.stat().st_size / 1024:.0f} KiB")


if __name__ == "__main__":
    main()
