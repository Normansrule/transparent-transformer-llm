"""Reasoning models, at the course's scale: does writing the working before the answer help?

The task is a lamp. It starts off, and each 1 in a list of switch presses flips it ("0" means no press). Is it on at
the end? Two copies of the same small GPT (transformer.py, the model trainer.js runs in the browser) learn it:

    answer at once:      1011=1.            the model must write the answer straight away
    write the working:   1011:1,1,0,1=1.    the model writes the lamp after each press, then the answer

Same model, same steps, same lists; only the text it learns to write differs. Both are scored on held-out lists of 2
to 12 presses by the exact answer after "=". Lists of 11 and 12 are longer than any in training (2 to 10).

Every forward pass has the same fixed depth (n_layers blocks), so a model that answers at once must count all the
presses inside one pass and know whether the count is odd. A model that writes its working gets one more pass for
every token it writes, and each pass only has to combine one press with the lamp it just wrote. This is the idea
behind chain of thought (Wei et al. 2022) and behind reasoning models trained to think before they answer. The lamp
is parity, a classic task that one pass of a transformer finds hard to learn (Hahn 2020).

    python -m transparent_transformer.reasoning            # trains 4 models (about an hour on 4 cores)
    python -m transparent_transformer.reasoning one working 0     # one model, written to artifacts/reasoning/
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np

from . import paths
from .config import Config
from .loss import cross_entropy
from .optimizer import AdamW, clip_gradients, cosine_schedule
from .transformer import GPT

VOCAB = list("01:,=.")                      # 6 tokens; "." ends an answer and pads the rest of the row
ID = {c: i for i, c in enumerate(VOCAB)}
END = ID["."]
TRAIN_K, TEST_K = (2, 10), (2, 12)          # how many presses in a list: trained on 2..10, tested on 2..12
CFG = dict(vocab_size=len(VOCAB), context_length=40, d_model=64, n_heads=4, n_layers=2, d_ff=256)
STEPS, BATCH, LR, PER_K = 3000, 64, 3e-3, 100
STYLES, SEEDS = ("direct", "working"), (0, 1)
DIR = paths.ARTIFACTS / "reasoning"
OUT = paths.ARTIFACTS / "reasoning.json"


def encode(s: str) -> list[int]:
    return [ID[c] for c in s]


def decode(ids) -> str:
    return "".join(VOCAB[int(i)] for i in ids)


def prompt(presses: list[int], style: str) -> str:
    """The question as the model sees it. The working model's prompt ends in ":", the direct model's in "="."""
    return "".join(map(str, presses)) + (":" if style == "working" else "=")


def solve(presses: list[int]) -> tuple[list[int], int]:
    """The lamp after each press (1 = on), and the answer: the lamp at the end."""
    run = [int(v) for v in np.cumsum(presses) % 2]
    return run, run[-1]


def target(presses: list[int], style: str) -> str:
    """What the model must write after its prompt."""
    run, ans = solve(presses)
    return f"{ans}." if style == "direct" else ",".join(map(str, run)) + f"={ans}."


def answer_of(text: str) -> str | None:
    """The answer in a whole text: what follows the last "=" up to ".", or None if the model never finished."""
    if "=" not in text or "." not in text.split("=")[-1]:
        return None
    return text.split("=")[-1].split(".")[0]


def batch(rng: np.random.Generator, style: str, B: int, T: int):
    x = np.full((B, T), END, dtype=np.int64)
    y = np.full((B, T), END, dtype=np.int64)
    mask = np.zeros((B, T), dtype=np.float32)
    for b in range(B):
        presses = [int(v) for v in rng.integers(0, 2, size=int(rng.integers(TRAIN_K[0], TRAIN_K[1] + 1)))]
        p, t = encode(prompt(presses, style)), encode(target(presses, style))
        seq = p + t
        x[b, :len(seq) - 1] = seq[:-1]
        y[b, :len(seq) - 1] = seq[1:]
        mask[b, len(p) - 1:len(seq) - 1] = 1.0           # learn only what comes after the prompt
    return x, y, mask


def train(style: str, seed: int, steps: int = STEPS, log_every: int = 100) -> tuple[GPT, list]:
    model = GPT(Config(**CFG, seed=1337 + seed))
    opt, rng, log, t0 = AdamW(model.parameters(), lr=LR), np.random.default_rng(seed), [], time.time()
    for step in range(steps):
        x, y, mask = batch(rng, style, BATCH, CFG["context_length"])
        loss, dlogits = cross_entropy(model.forward(x), y, mask)
        model.backward(dlogits)
        grads = model.gradients()
        clip_gradients(grads, 1.0)
        opt.step(grads, lr=cosine_schedule(step, steps, LR))
        if step % log_every == 0 or step == steps - 1:
            log.append({"step": step, "loss": round(loss, 4)})
            print(f"  {style:<8} seed {seed} step {step:>5}  loss {loss:.4f}  {time.time() - t0:.0f}s", flush=True)
    return model, log


def greedy(model: GPT, text: str, max_new: int = 30) -> str:
    """Write greedily until "." (or the context is full). One forward pass per token written."""
    ids, out = encode(text), []
    for _ in range(max_new):
        if len(ids) >= model.cfg.context_length:
            break
        nxt = int(np.argmax(model.forward(np.array([ids]))[0, -1]))
        ids.append(nxt); out.append(nxt)
        if nxt == END:
            break
    return decode(out)


def test_set(per_k: int = PER_K, seed: int = 2024) -> dict[int, list[list[int]]]:
    rng = np.random.default_rng(seed)
    return {k: [[int(v) for v in rng.integers(0, 2, size=k)] for _ in range(per_k)] for k in range(TEST_K[0], TEST_K[1] + 1)}


def score(model: GPT, style: str, tests: dict) -> dict:
    res = {}
    for k, lists in tests.items():
        wrote = [greedy(model, prompt(p, style)) for p in lists]
        right = [answer_of(prompt(p, style) + w) == str(solve(p)[1]) for p, w in zip(lists, wrote)]
        res[str(k)] = {"accuracy": sum(right) / len(right), "tokens": sum(len(w) for w in wrote) / len(wrote), "wrote": wrote}
    return res


def one(style: str, seed: int) -> dict:
    DIR.mkdir(parents=True, exist_ok=True)
    model, log = train(style, seed)
    res = score(model, style, test_set())
    print(f"{style} seed {seed}: " + "  ".join(f"{k}:{r['accuracy']:.0%}" for k, r in res.items()), flush=True)
    model.save(DIR / f"{style}_{seed}.npz")
    run = {"style": style, "seed": seed, "params": model.num_parameters(), "log": log, "results": res}
    (DIR / f"{style}_{seed}.json").write_text(json.dumps(run))
    return run


def collect() -> dict:
    out = {"vocab": "".join(VOCAB), "config": CFG, "steps": STEPS, "batch": BATCH, "lr": LR, "train_k": TRAIN_K, "test_k": TEST_K,
           "tests": {str(k): ["".join(map(str, p)) for p in v] for k, v in test_set().items()},
           "runs": [json.loads((DIR / f"{s}_{seed}.json").read_text()) for seed in SEEDS for s in STYLES]}
    OUT.write_text(json.dumps(out, indent=1))
    return out


def main() -> None:
    if sys.argv[1:2] == ["one"]:
        one(sys.argv[2], int(sys.argv[3]))
        return
    if sys.argv[1:2] != ["collect"]:
        for seed in SEEDS:
            for style in STYLES:
                one(style, seed)
    collect()


if __name__ == "__main__":
    main()
