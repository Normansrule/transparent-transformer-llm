"""Distilling a reasoning model, at the course's scale: a smaller student learns from the thinking model's own answers.

DeepSeek-R1 was also distilled. Its answers, working and all, became training text for much smaller open models, and
those students reasoned far better than the same small models trained by reinforcement learning on their own
(DeepSeek-R1, 2025). Knowledge distillation itself is older: a small student learns to copy a big teacher (Hinton et
al. 2015).

The same experiment on the lamp. The teacher is grpo.py's model after reward training (seed 0): it writes its working
every time and is right on lists of 2 to 10 presses. It answers random lists at temperature 1; only right answers are
kept, as R1's training text was filtered (rejection sampling). Two students, a quarter of the teacher's size, learn by
ordinary next-token training on that text:

    copies the answers:  "1011=1."            only the teacher's final answers
    copies the working:  "1011:1,1,0,1=1."    the teacher's whole answer, working included

    python -m transparent_transformer.distill data           # teacher writes the training text (about 2 minutes)
    python -m transparent_transformer.distill one working 0  # one student (about 23 minutes on one core)
    python -m transparent_transformer.distill collect        # artifacts/distill.json
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np

from . import grpo, paths
from . import reasoning as R
from .config import Config
from .loss import cross_entropy
from .optimizer import AdamW, clip_gradients, cosine_schedule
from .transformer import GPT

STUDENT = dict(vocab_size=len(R.VOCAB), context_length=40, d_model=32, n_heads=2, n_layers=2, d_ff=128)
PER_K, DATA_SEED, TEMP = 2000, 7, 1.0      # the teacher answers 2,000 random lists of each length from 2 to 10
STEPS, BATCH, LR = 10000, 64, 3e-3
KINDS, SEEDS = ("answers", "working"), (0, 1)
DIR = paths.ARTIFACTS / "distill"
DATA = DIR / "teacher_text.json"
OUT = paths.ARTIFACTS / "distill.json"


def teacher() -> GPT:
    return GPT.load(grpo.DIR / "after_0.npz")


def write_text(model: GPT, presses: list[list[int]], rng: np.random.Generator, temp: float = TEMP, max_new: int = 26) -> list[str]:
    """The teacher answers many lists of the same length at once, sampled at temperature `temp`. Each answer is cut after "."."""
    seqs = [R.encode(R.prompt(p, "working")) for p in presses]
    start, done = len(seqs[0]), [False] * len(seqs)
    for _ in range(max_new):
        if all(done) or len(seqs[0]) >= model.cfg.context_length:
            break
        probs = grpo.softmax(model.forward(np.array(seqs))[:, -1].astype(np.float64) / temp)
        for i, s in enumerate(seqs):
            nxt = R.END if done[i] else int(rng.choice(len(probs[i]), p=probs[i]))
            s.append(nxt)
            done[i] = done[i] or nxt == R.END
    out = [R.decode(s[start:]) for s in seqs]
    return [w[:w.index(".") + 1] if "." in w else w for w in out]


def make_data() -> dict:
    """Every answer the teacher wrote, and which were right. Only right ones become training text."""
    model, rng, rows, t0 = teacher(), np.random.default_rng(DATA_SEED), [], time.time()
    for k in range(R.TRAIN_K[0], R.TRAIN_K[1] + 1):
        presses = [[int(v) for v in rng.integers(0, 2, size=k)] for _ in range(PER_K)]
        for i in range(0, PER_K, 250):
            chunk = presses[i:i + 250]
            for p, w in zip(chunk, write_text(model, chunk, rng)):
                rows.append(["".join(map(str, p)), w, R.answer_of(R.prompt(p, "working") + w) == str(R.solve(p)[1])])
        print(f"  teacher wrote {PER_K} answers to lists of {k}  {time.time() - t0:.0f}s", flush=True)
    DIR.mkdir(parents=True, exist_ok=True)
    data = {"teacher": "grpo/after_0.npz", "per_k": PER_K, "seed": DATA_SEED, "temperature": TEMP, "rows": rows}
    DATA.write_text(json.dumps(data, separators=(",", ":")))
    print(f"kept {sum(r[2] for r in rows)} of {len(rows)} answers (right ones only)")
    return data


def text_for(kind: str, presses: str, written: str) -> tuple[str, str]:
    """The prompt and the target a student learns from one kept teacher answer."""
    if kind == "answers":
        return presses + "=", written.split("=")[-1]
    return presses + ":", written


def batch(rows: list, kind: str, rng: np.random.Generator, B: int, T: int):
    x = np.full((B, T), R.END, dtype=np.int64)
    y = np.full((B, T), R.END, dtype=np.int64)
    mask = np.zeros((B, T), dtype=np.float32)
    for b, i in enumerate(rng.integers(0, len(rows), size=B)):
        prompt, target = text_for(kind, rows[i][0], rows[i][1])
        p, t = R.encode(prompt), R.encode(target)
        seq = p + t
        x[b, :len(seq) - 1], y[b, :len(seq) - 1] = seq[:-1], seq[1:]
        mask[b, len(p) - 1:len(seq) - 1] = 1.0
    return x, y, mask


def train(kind: str, seed: int, steps: int = STEPS, log_every: int = 250) -> tuple[GPT, list]:
    rows = [r for r in json.loads(DATA.read_text())["rows"] if r[2]]
    model = GPT(Config(**STUDENT, seed=4242 + seed))
    opt, rng, log, t0 = AdamW(model.parameters(), lr=LR), np.random.default_rng(seed), [], time.time()
    for step in range(steps):
        x, y, mask = batch(rows, kind, rng, BATCH, STUDENT["context_length"])
        loss, dlogits = cross_entropy(model.forward(x), y, mask)
        model.backward(dlogits)
        grads = model.gradients()
        clip_gradients(grads, 1.0)
        opt.step(grads, lr=cosine_schedule(step, steps, LR))
        if step % log_every == 0 or step == steps - 1:
            log.append({"step": step, "loss": round(loss, 4)})
            print(f"  {kind:<8} seed {seed} step {step:>5}  loss {loss:.4f}  {time.time() - t0:.0f}s", flush=True)
    return model, log


def one(kind: str, seed: int) -> dict:
    model, log = train(kind, seed)
    style = "working" if kind == "working" else "direct"
    res = R.score(model, style, R.test_set())
    print(f"{kind} seed {seed}: " + "  ".join(f"{k}:{r['accuracy']:.0%}" for k, r in res.items()), flush=True)
    model.save(DIR / f"{kind}_{seed}.npz")
    run = {"kind": kind, "seed": seed, "params": model.num_parameters(), "log": log, "results": res}
    (DIR / f"{kind}_{seed}.json").write_text(json.dumps(run))
    return run


def collect() -> dict:
    data = json.loads(DATA.read_text())
    t = teacher()
    out = {"student": STUDENT, "teacher_params": t.num_parameters(), "steps": STEPS, "batch": BATCH, "lr": LR, "per_k": PER_K, "temperature": TEMP,
           "kept": sum(r[2] for r in data["rows"]), "written": len(data["rows"]), "train_k": R.TRAIN_K, "test_k": R.TEST_K,
           "examples": [r for r in data["rows"] if r[2]][:: PER_K // 4][:36],
           "tests": {str(k): ["".join(map(str, p)) for p in v] for k, v in R.test_set().items()},
           "teacher": R.score(t, "working", R.test_set()),
           "runs": [json.loads((DIR / f"{kind}_{seed}.json").read_text()) for seed in SEEDS for kind in KINDS]}
    OUT.write_text(json.dumps(out, indent=1))
    return out


def main() -> None:
    cmd = sys.argv[1:2]
    if cmd == ["data"]:
        make_data()
    elif cmd == ["one"]:
        one(sys.argv[2], int(sys.argv[3]))
    elif cmd == ["collect"]:
        collect()
    else:
        make_data()
        for seed in SEEDS:
            for kind in KINDS:
                one(kind, seed)
        collect()


if __name__ == "__main__":
    main()
