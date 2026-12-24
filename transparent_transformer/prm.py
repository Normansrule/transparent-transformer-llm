"""A process reward model, at the course's scale: a small model learns to score every step of the working.

v60's checker was written by hand. Frontier labs train one instead. An outcome reward model scores only the final
answer; a process reward model (PRM) scores each step, so it can catch a right answer reached by wrong working, and
point at the first wrong step (Lightman et al. 2023, "Let's Verify Step by Step"; Uesato et al. 2022).

The writer here is grpo.py's model after reward training (seed 0), sampled hot (temperature 2.5) so that its working
has real mistakes. The PRM is a GPT the size of distill.py's students. It reads a list and a written answer; after
each lamp state it says 1 if that step follows from the one before, 0 if not; after the answer, 1 if it follows too.
It never sees the rule, only labelled examples.

Then the PRM picks among N tries: the one whose weakest step it trusts most. That is compared with one try, the vote,
and test_time.py's hand-written checker.

Two PRMs are trained, the same size, for the same number of steps:
    own      only the writer's own answers. Its mistakes are rare and look alike, so this PRM learns to trust any
             ordinary-looking step, and picking among more tries finds more of the ones that fool it.
    planted  the same answers plus one planted mistake per list: a correct working with one state flipped, one state
             dropped or repeated, or the answer flipped (automatic labels, in the spirit of Math-Shepherd).

    python -m transparent_transformer.prm own        # about 40 minutes each (run the two side by side); artifacts/prm/{kind}_0.npz
    python -m transparent_transformer.prm planted
    python -m transparent_transformer.prm collect    # artifacts/prm.json
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np

from . import distill as DS, grpo, paths
from . import reasoning as R
from . import test_time as TT
from .config import Config
from .loss import cross_entropy
from .optimizer import AdamW, clip_gradients, cosine_schedule
from .transformer import GPT

TEMP, PER_K, DATA_SEED = 2.5, 1500, 21          # the writer answers 1,500 random lists per length (2 to 10) for training
STEPS, BATCH, LR = 20000, 64, 3e-3
TRIES, LISTS, NS, EVAL_SEED = 16, 50, (1, 2, 4, 8, 16), 31
DIR = paths.ARTIFACTS / "prm"
OUT = paths.ARTIFACTS / "prm.json"
GOOD, BAD = R.ID["1"], R.ID["0"]


def labels(presses: list[int], written: str) -> list[tuple[int, int]]:
    """(position in the written text, 1 or 0) for every lamp state and for the answer. Each step is judged on its own,
    as a person marking working would: a state is good if it follows from the state written before it (the lamp starts
    off) and its press; the answer is good if there is one state per press and it repeats the last one."""
    if "=" not in written:
        return []
    eq = written.index("=")
    out, prev, j = [], 0, 0
    for i, ch in enumerate(written[:eq]):
        if ch in "01":
            out.append((i, int(j < len(presses) and int(ch) == (prev + presses[j]) % 2)))
            prev, j = int(ch), j + 1
    if eq + 1 < len(written) and written[eq + 1] in "01":
        out.append((eq + 1, int(j == len(presses) and int(written[eq + 1]) == prev)))
    return out


def rows_for(presses: list[int], written: str):
    """The PRM's input ids, targets and mask for one written answer: it predicts a label at each labelled character."""
    p = R.encode(R.prompt(presses, "working"))
    ids = p + R.encode(written)
    tgt, mask = [R.END] * len(ids), [0.0] * len(ids)
    for i, good in labels(presses, written):
        tgt[len(p) + i], mask[len(p) + i] = (GOOD if good else BAD), 1.0
    return ids, tgt, mask


def make_data() -> list:
    writer, rng, rows, t0 = GPT.load(grpo.DIR / "after_0.npz"), np.random.default_rng(DATA_SEED), [], time.time()
    for k in range(R.TRAIN_K[0], R.TRAIN_K[1] + 1):
        presses = [[int(v) for v in rng.integers(0, 2, size=k)] for _ in range(PER_K)]
        for i in range(0, PER_K, 250):
            chunk = presses[i:i + 250]
            rows += [["".join(map(str, p)), w] for p, w in zip(chunk, DS.write_text(writer, chunk, rng, temp=TEMP))]
        print(f"  writer answered {PER_K} lists of {k}  {time.time() - t0:.0f}s", flush=True)
    return rows


def plant(presses: list[int], rng: np.random.Generator) -> str:
    """A correct working with one mistake planted: a state flipped, dropped or repeated, or the answer flipped."""
    run, ans = R.solve(presses)
    states, how = [str(v) for v in run], int(rng.integers(0, 4))
    j = int(rng.integers(0, len(states)))
    if how == 0:
        states[j] = "1" if states[j] == "0" else "0"
    elif how == 1 and len(states) > 1:
        del states[j]
    elif how == 2:
        states.insert(j, states[j])
    else:
        ans = 1 - ans
    return ",".join(states) + f"={ans}."


def planted(rows: list) -> list:
    """The writer's rows plus one planted mistake for each list."""
    rng = np.random.default_rng(DATA_SEED + 1)
    return rows + [[p, plant([int(c) for c in p], rng)] for p, _ in rows]


def train(rows: list, seed: int = 0, steps: int = STEPS) -> tuple[GPT, list]:
    T = DS.STUDENT["context_length"]
    data = [rows_for([int(c) for c in p], w) for p, w in rows]
    data = [d for d in data if sum(d[2]) and len(d[0]) <= T]
    model = GPT(Config(**DS.STUDENT, seed=777 + seed))
    opt, rng, log, t0 = AdamW(model.parameters(), lr=LR), np.random.default_rng(seed), [], time.time()
    for step in range(steps):
        x = np.full((BATCH, T), R.END, dtype=np.int64); y = x.copy(); m = np.zeros((BATCH, T), dtype=np.float32)
        for b, i in enumerate(rng.integers(0, len(data), size=BATCH)):
            ids, tgt, mask = data[i]
            x[b, :len(ids)], y[b, :len(ids)], m[b, :len(ids)] = ids, tgt, mask
        loss, dlogits = cross_entropy(model.forward(x), y, m)
        model.backward(dlogits)
        grads = model.gradients()
        clip_gradients(grads, 1.0)
        opt.step(grads, lr=cosine_schedule(step, steps, LR))
        if step % 250 == 0 or step == steps - 1:
            log.append({"step": step, "loss": round(loss, 4)})
            print(f"  PRM step {step:>5}  loss {loss:.4f}  {time.time() - t0:.0f}s", flush=True)
    return model, log


def step_scores(model: GPT, presses: list[int], written: str) -> list[tuple[int, float]]:
    """The PRM's chance that each labelled step is good: softmax over the two label tokens."""
    ids, _, mask = rows_for(presses, written)
    if not sum(mask):
        return []
    lg = model.forward(np.array([ids]))[0].astype(np.float64)
    p = R.encode(R.prompt(presses, "working"))
    out = []
    for pos, _ in labels(presses, written):
        g, b = lg[len(p) + pos, GOOD], lg[len(p) + pos, BAD]
        out.append((pos, float(1 / (1 + np.exp(b - g)))))
    return out


def score(model: GPT, presses: list[int], written: str) -> float:
    """A whole answer's score: its weakest step. An answer with nothing to score gets 0."""
    s = step_scores(model, presses, written)
    return min(v for _, v in s) if s else 0.0


def prm_pick(model: GPT, presses: list[int], tries: list[str]) -> str | None:
    """The answer of the try the PRM trusts most (the first, if two tie)."""
    sc = [score(model, presses, w) for w in tries]
    return TT.answer(presses, tries[int(np.argmax(sc))])


KINDS = ("own", "planted")


def one(kind: str) -> None:
    """Train one PRM and save it with its training log."""
    DIR.mkdir(parents=True, exist_ok=True)
    rows = make_data()
    if kind == "planted":
        rows = planted(rows)
    model, log = train(rows)
    model.save(DIR / f"{kind}_0.npz")
    (DIR / f"{kind}_log.json").write_text(json.dumps({"rows": len(rows), "log": log}))


def collect() -> None:
    """The writer's 16 tries at every held-out list, and how one try, the vote, the checker and each PRM pick."""
    writer, rng = GPT.load(grpo.DIR / "after_0.npz"), np.random.default_rng(EVAL_SEED)
    prms = {k: GPT.load(DIR / f"{k}_0.npz") for k in KINDS}
    tests = R.test_set(per_k=LISTS)
    record, stats = {}, {}
    for k, lists in tests.items():
        tries = [DS.write_text(writer, [p] * TRIES, rng, temp=TEMP) for p in lists]
        record[str(k)] = tries
        truth = [str(R.solve(p)[1]) for p in lists]
        st = {"one": float(np.mean([[TT.answer(p, w) == t for w in ws] for p, ws, t in zip(lists, tries, truth)])),
              "checked": float(np.mean([[TT.checks(p, w) for w in ws] for p, ws in zip(lists, tries)]))}
        for how, f in (("vote", TT.vote), ("checker", TT.best_of)):
            st[how] = {str(n): float(np.mean([f(p, ws[:n]) == t for p, ws, t in zip(lists, tries, truth)])) for n in NS}
        for kind, m in prms.items():
            sc = [[score(m, p, w) for w in ws] for p, ws in zip(lists, tries)]
            pick = lambda i, n: TT.answer(lists[i], tries[i][int(np.argmax(sc[i][:n]))])
            st[kind] = {str(n): float(np.mean([pick(i, n) == truth[i] for i in range(len(lists))])) for n in NS}
            # how often the PRM's verdict on a whole try (weakest step over one half) agrees with the hand-written checker
            st[kind + "_agree"] = float(np.mean([[(v > 0.5) == TT.checks(p, w) for v, w in zip(s, ws)] for p, ws, s in zip(lists, tries, sc)]))
        stats[str(k)] = st
        print(f"{k:>3}: one {st['one']:.0%}  checks {st['checked']:.0%}  vote16 {st['vote']['16']:.0%}  checker16 {st['checker']['16']:.0%}  "
              + "  ".join(f"{kind}16 {st[kind]['16']:.0%} (agree {st[kind + '_agree']:.0%})" for kind in KINDS), flush=True)
    logs = {k: json.loads((DIR / f"{k}_log.json").read_text()) for k in KINDS}
    OUT.write_text(json.dumps({"writer": "grpo/after_0.npz", "temperature": TEMP, "per_k": PER_K, "student": DS.STUDENT,
                               "params": prms["own"].num_parameters(), "steps": STEPS, "kinds": list(KINDS), "logs": logs,
                               "tries": TRIES, "lists": LISTS, "ns": NS, "train_k": R.TRAIN_K, "test_k": R.TEST_K,
                               "tests": {k: ["".join(map(str, p)) for p in v] for k, v in tests.items()},
                               "record": record, "stats": stats}, separators=(",", ":")))
    print(f"wrote {OUT.relative_to(paths.ROOT)} ({OUT.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "collect"
    one(cmd) if cmd in KINDS else collect()
