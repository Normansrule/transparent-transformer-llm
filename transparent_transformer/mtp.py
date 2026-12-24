"""Multi-token prediction, at the course's scale: one extra head learns to guess the token after next.

DeepSeek-V3 (2024) trains with a multi-token prediction (MTP) objective: besides the next token, a small extra module
predicts the token after it, with its loss weighted by lambda = 0.3 early in training. Gloeckle et al. (2024, "Better &
Faster Large Language Models via Multi-token Prediction") put several heads on one shared trunk. Both note a second use:
at answer time the extra head is a free draft for speculative decoding, so one pass can write two tokens.

Here the task is reasoning.py's lamp with working. Two models of the lamp lesson's size train on it the same way:
    next   the ordinary model: one head, next token only.
    mtp    the same trunk plus a second head on top (layer norm, then an MLP added back, then the shared token table)
           that predicts the token two places ahead; loss = next-token loss + 0.3 x two-ahead loss.
Both are scored on held-out lists of 2 to 12 presses during training. The mtp model then writes with self-speculative
decoding: each pass checks the last draft and makes a new one, and the text is exactly what greedy writing gives.

    python -m transparent_transformer.mtp one KIND SEED   # about 10 minutes each on one core (run the four side by side)
    python -m transparent_transformer.mtp collect         # artifacts/mtp.json
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np

from . import paths
from . import reasoning as R
from .config import Config
from .layers import MLP, LayerNorm
from .loss import cross_entropy
from .optimizer import AdamW, clip_gradients, cosine_schedule
from .transformer import GPT

LAMBDA, STEPS, EVAL_EVERY, EVAL_PER_K = 0.3, 3000, 100, 20
KINDS, SEEDS = ("next", "mtp"), (0, 1)
DIR = paths.ARTIFACTS / "mtp"
OUT = paths.ARTIFACTS / "mtp.json"


class MTPGPT(GPT):
    """A GPT with a second output head that predicts the token two places ahead from the same final hidden state."""

    def __init__(self, cfg: Config):
        super().__init__(cfg)
        rng = np.random.default_rng(cfg.seed + 1)
        self.mtp_ln = LayerNorm(cfg.d_model)
        self.mtp_mlp = MLP(cfg.d_model, cfg.d_ff, rng, 0.02 / np.sqrt(2 * cfg.n_layers))

    def forward2(self, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Both heads: next-token logits and two-ahead logits, each (B, T, vocab)."""
        logits = self.forward(ids)
        self.z = self.h + self.mtp_mlp.forward(self.mtp_ln.forward(self.h))
        return logits, self.z @ self.embed.params["tok"].T

    def backward2(self, dlogits: np.ndarray, dlogits2: np.ndarray) -> None:
        W = self.embed.params["tok"]
        V, D = W.shape
        dz = dlogits2 @ W
        dh = dlogits @ W + dz + self.mtp_ln.backward(self.mtp_mlp.backward(dz))
        dx = self.ln_f.backward(dh)
        for block in reversed(self.blocks):
            dx = block.backward(dx)
        self.embed.backward(dx)
        self.embed.grads["tok"] += dlogits.reshape(-1, V).T @ self.h.reshape(-1, D) + dlogits2.reshape(-1, V).T @ self.z.reshape(-1, D)

    def _named_layers(self):
        yield from super()._named_layers()
        yield "mtp.ln", self.mtp_ln
        yield "mtp.mlp.up", self.mtp_mlp.up
        yield "mtp.mlp.down", self.mtp_mlp.down


def batch(rng: np.random.Generator, B: int, T: int):
    """reasoning.py's working batch, plus targets two places ahead (y2) with their own mask."""
    x, y, m = R.batch(rng, "working", B, T)
    y2, m2 = np.full_like(y, R.END), np.zeros_like(m)
    y2[:, :-1], m2[:, :-1] = y[:, 1:], m[:, 1:]
    return x, y, m, y2, m2


def greedy_many(model: GPT, lists: list[list[int]], max_new: int = 30) -> list[str]:
    """Greedy working for many lists of the same length at once (the same text as reasoning.greedy, one by one)."""
    seqs = [R.encode(R.prompt(p, "working")) for p in lists]
    start, done = len(seqs[0]), [False] * len(seqs)
    for _ in range(max_new):
        if all(done) or len(seqs[0]) >= model.cfg.context_length:
            break
        nxt = model.forward(np.array(seqs))[:, -1].argmax(-1)
        for i, s in enumerate(seqs):
            s.append(R.END if done[i] else int(nxt[i]))
            done[i] = done[i] or s[-1] == R.END
    texts = [R.decode(s[start:]) for s in seqs]
    return [t[:t.index(".") + 1] if "." in t else t for t in texts]


def accuracy(model: GPT, tests: dict) -> dict:
    return {str(k): float(np.mean([R.answer_of(R.prompt(p, "working") + w) == str(R.solve(p)[1])
                                   for p, w in zip(lists, greedy_many(model, lists))])) for k, lists in tests.items()}


def speculate(model: MTPGPT, presses: list[int], max_new: int = 30) -> tuple[str, int]:
    """Self-speculative greedy writing. Each pass runs the text so far plus the last draft; the main head checks the
    draft and gives the next token, the second head gives a new draft. Returns the text, exactly reasoning.greedy's,
    and the number of passes it took."""
    ids = R.encode(R.prompt(presses, "working"))
    l1, l2 = model.forward2(np.array([ids]))
    a, b, out, passes = int(l1[0, -1].argmax()), int(l2[0, -1].argmax()), [], 1
    while True:
        out.append(a)
        if a == R.END or len(out) >= max_new or len(ids) + len(out) >= model.cfg.context_length:
            break
        seq = ids + out + [b]
        l1, l2 = model.forward2(np.array([seq]))
        passes += 1
        check = int(l1[0, -2].argmax())                         # the main head's token after a
        if check == b:                                          # the draft holds: keep it, and the next token is free
            out.append(b)
            if b == R.END or len(out) >= max_new or len(seq) >= model.cfg.context_length:
                break
            a, b = int(l1[0, -1].argmax()), int(l2[0, -1].argmax())
        else:                                                   # wrong draft: take the main head's token instead
            a, b = check, int(l2[0, -2].argmax())
    return R.decode(out), passes


def train(kind: str, seed: int, steps: int = STEPS) -> tuple[GPT, list, list]:
    model = (MTPGPT if kind == "mtp" else GPT)(Config(**R.CFG, seed=1337 + seed))
    opt, rng, log, curve, t0 = AdamW(model.parameters(), lr=R.LR), np.random.default_rng(seed), [], [], time.time()
    tests = R.test_set(per_k=EVAL_PER_K, seed=77)
    for step in range(steps):
        x, y, m, y2, m2 = batch(rng, R.BATCH, R.CFG["context_length"])
        if kind == "mtp":
            l1, l2 = model.forward2(x)
            loss, d1 = cross_entropy(l1, y, m)
            loss2, d2 = cross_entropy(l2, y2, m2)
            model.backward2(d1, LAMBDA * d2)
        else:
            loss, d1 = cross_entropy(model.forward(x), y, m)
            loss2 = None
            model.backward(d1)
        grads = model.gradients()
        clip_gradients(grads, 1.0)
        opt.step(grads, lr=cosine_schedule(step, steps, R.LR))
        if step % EVAL_EVERY == 0 or step == steps - 1:
            acc = accuracy(model, tests)
            log.append({"step": step, "loss": round(float(loss), 4), **({"loss2": round(float(loss2), 4)} if loss2 is not None else {})})
            curve.append({"step": step, "acc": acc})
            inside = np.mean([acc[str(k)] for k in range(R.TRAIN_K[0], R.TRAIN_K[1] + 1)])
            print(f"  {kind} seed {seed} step {step:>5}  loss {loss:.4f}{'' if loss2 is None else f'  two-ahead {loss2:.4f}'}  right (2-10) {inside:.0%}  {time.time() - t0:.0f}s", flush=True)
    return model, log, curve


def one(kind: str, seed: int) -> None:
    DIR.mkdir(parents=True, exist_ok=True)
    model, log, curve = train(kind, seed)
    model.save(DIR / f"{kind}_{seed}.npz")
    (DIR / f"{kind}_{seed}.json").write_text(json.dumps({"kind": kind, "seed": seed, "params": model.num_parameters(), "log": log, "curve": curve}))


def collect() -> None:
    tests = R.test_set()
    runs = []
    for kind in KINDS:
        for seed in SEEDS:
            run = json.loads((DIR / f"{kind}_{seed}.json").read_text())
            model = (MTPGPT if kind == "mtp" else GPT).load(DIR / f"{kind}_{seed}.npz")
            res = {}
            for k, lists in tests.items():
                wrote = [R.greedy(model, R.prompt(p, "working")) for p in lists]
                r = {"accuracy": float(np.mean([R.answer_of(R.prompt(p, "working") + w) == str(R.solve(p)[1]) for p, w in zip(lists, wrote)]))}
                if kind == "mtp":
                    sp = [speculate(model, p) for p in lists]
                    assert all(s == w for (s, _), w in zip(sp, wrote)), "speculative writing must equal greedy writing"
                    r["tokens"], r["passes"] = sum(len(w) for w in wrote), sum(n for _, n in sp)
                if seed == 0:
                    r["wrote"] = wrote
                res[str(k)] = r
            run["results"] = res
            runs.append(run)
            print(f"{kind} seed {seed}: " + "  ".join(f"{k}:{r['accuracy']:.0%}" for k, r in res.items())
                  + ("" if kind != "mtp" else f"   tokens per pass {sum(r['tokens'] for r in res.values()) / sum(r['passes'] for r in res.values()):.2f}"), flush=True)
    OUT.write_text(json.dumps({"config": R.CFG, "lambda": LAMBDA, "steps": STEPS, "batch": R.BATCH, "lr": R.LR, "train_k": R.TRAIN_K, "test_k": R.TEST_K,
                               "eval_per_k": EVAL_PER_K, "tests": {k: ["".join(map(str, p)) for p in v] for k, v in tests.items()}, "runs": runs}, separators=(",", ":")))
    print(f"wrote {OUT.relative_to(paths.ROOT)}")


if __name__ == "__main__":
    if sys.argv[1] == "one":
        one(sys.argv[2], int(sys.argv[3]))
    else:
        collect()
