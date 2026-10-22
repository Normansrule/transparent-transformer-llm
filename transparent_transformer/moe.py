"""
ADVANCED 6 - MIXTURE OF EXPERTS: MORE PARAMETERS, SAME WORK PER TOKEN
=====================================================================
Run:  python -m transparent_transformer.moe          (6 training runs on eight novels, about an hour; python data/get_books.py first)

The layer itself is MoE in modern.py, with its backward pass written by hand (tests/test_modern.py checks it).
This file measures it against two dense models on the same text, two runs each:

    dense, same work per token     the LLaMA-style lesson model                      153 thousand parameters
    experts, top-1                 4 expert MLPs per block, each token uses 1        391 thousand, ~154 thousand used per token
                                   (twice: with Switch-style weights, and with the weight renormalised over the one
                                   chosen expert, which is always 1 and so gives the router no signal: a trap we hit)
    experts, top-2                 4 expert MLPs per block, each token uses 2        391 thousand, ~233 thousand used per token
    dense, same total size         one MLP 4 times as wide                           ~391 thousand, all used for every token

Then it asks the trained router which tokens each expert gets, to see whether experts specialise.
"""
from __future__ import annotations

import json
from collections import Counter

import numpy as np

from . import paths
from .modern import BASE, ModernConfig, ModernGPT
from .scaling import load_prose_data, train_lm

LLAMA = dict(norm="rms", pos="rope", bias=False, n_kv_heads=2)
RUNS = [
    ("dense, same work per token", dict(LLAMA, mlp="swiglu", d_ff=206)),
    ("4 experts, top-1, renormalised weights", dict(LLAMA, mlp="moe", d_ff=206, n_experts=4, top_k=1, moe_gate="renorm")),
    ("4 experts, top-1", dict(LLAMA, mlp="moe", d_ff=206, n_experts=4, top_k=1)),
    ("4 experts, top-2", dict(LLAMA, mlp="moe", d_ff=206, n_experts=4, top_k=2)),
    ("dense, same total size", dict(LLAMA, mlp="swiglu", d_ff=824)),
]
OUT = paths.ARTIFACTS / "moe.json"


def active_parameters(model: ModernGPT) -> int:
    """Parameters actually used for one token: everything except the experts a token skips."""
    cfg = model.cfg
    if cfg.mlp != "moe":
        return model.num_parameters()
    per_expert = 3 * cfg.d_model * cfg.d_ff
    return model.num_parameters() - cfg.n_layers * (cfg.n_experts - cfg.top_k) * per_expert


def specialisation(model: ModernGPT, tok, ids: np.ndarray, layer: int = -1, top: int = 8) -> list[dict]:
    """For each expert of one block: its share of tokens, and the tokens it gets far more often than average."""
    T, counts, totals = model.cfg.context_length, [Counter() for _ in range(model.cfg.n_experts)], Counter()
    for s in range(0, len(ids) - T, T):
        model.forward(ids[None, s:s + T])
        first = model.blocks[layer].mlp.top[:, 0]
        for t, e in zip(ids[s:s + T], first):
            counts[e][int(t)] += 1; totals[int(t)] += 1
    n = sum(totals.values())
    out = []
    for e, c in enumerate(counts):
        lift = {t: (c[t] / totals[t]) for t in c if totals[t] >= 8}            # how often token t goes to expert e
        best = sorted(lift, key=lambda t: (-lift[t], -totals[t]))[:top]
        out.append({"share": sum(c.values()) / n, "tokens": [tok.decode([t]) for t in best],
                    "how_often": [round(lift[t], 2) for t in best]})
    return out


def main() -> None:
    tok, train, val = load_prose_data("books")
    res = json.loads(OUT.read_text()) if OUT.exists() else {"runs": []}
    for f in sorted(paths.ARTIFACTS.glob("modern_ladder_books*.json")):         # the dense baseline is the last rung of
        for r in json.loads(f.read_text())["rungs"]:                          # advanced 2's ladder: same settings, same seeds
            if r["name"].startswith("+ GQA") and not any(x["name"] == RUNS[0][0] and x["seed"] == r["seed"] for x in res["runs"]):
                res["runs"].append({"name": RUNS[0][0], "seed": r["seed"], "params": r["params"], "active": r["params"],
                                    "best_val": r["best_val"], "best_step": r["best_step"], "seconds": r["seconds"], "from": f.name})
    done = {(r["name"], r["seed"]) for r in res["runs"]}
    for seed in (0, 1):
        for name, flags in RUNS:
            if (name, seed) in done:
                continue
            model = ModernGPT(ModernConfig(**BASE, **flags, seed=1337 + seed))
            print(f"\n{name} (seed {seed}): {model.num_parameters():,} parameters, {active_parameters(model):,} used per token")
            log = train_lm(model, train, val, lr=3e-3, seed=seed, label=name[:8])
            row = {"name": name, "seed": seed, "params": model.num_parameters(), "active": active_parameters(model),
                   "best_val": log["best_val"], "best_step": log["best_step"], "seconds": log["seconds"]}
            if flags["mlp"] == "moe":
                row["experts"] = specialisation(model, tok, val)
            res["runs"].append(row)
            OUT.write_text(json.dumps(res, indent=1))
    print(f"\n{'model':<30}{'parameters':>12}{'used per token':>16}{'held-out loss (2 runs)':>26}")
    for name, _ in RUNS:
        rs = [r for r in res["runs"] if r["name"] == name]
        print(f"{name:<30}{rs[0]['params']:>12,}{rs[0]['active']:>16,}{'  '.join(f'{r['best_val']:.3f}' for r in rs):>26}")


if __name__ == "__main__":
    main()
