"""Test-time compute, at the course's scale: spend more passes at answer time, get better answers.

Frontier reasoning models do not only think longer; they can also try a question several times. Two ways to use the
tries (both recorded here on the lamp from reasoning.py):

    majority vote     sample N answers and keep the most common one (self-consistency: Wang et al. 2022)
    best of N         sample N answers and keep the first that a checker accepts (verifiers: Cobbe et al. 2021;
                      checking each step: Lightman et al. 2023). If none passes, fall back to the vote.

The checker here reads the working and checks every step: each written lamp state must be the one before it, flipped
if that press is a 1, and the answer must be the last state. Checking one step is easy even when writing the whole
answer is not.

The model is grpo.py's model before reward training (seed 0): it writes its working about half the time and answers
at once otherwise, so one sample is right about three times in four. Every answer is sampled at temperature 1 and
recorded, so the curves can be recomputed from the record (the lesson page does, in the browser).

    python -m transparent_transformer.test_time      # about 5 minutes; writes artifacts/test_time.json
"""
from __future__ import annotations

import json
from collections import Counter

import numpy as np

from . import grpo, paths
from . import reasoning as R
from .transformer import GPT

TRIES, LISTS, SEED = 31, 50, 11                # 31 sampled answers to each of 50 held-out lists per length
NS = (1, 3, 5, 7, 11, 15, 21, 31)              # how many tries the curves use (odd, so a two-way vote cannot tie)
OUT = paths.ARTIFACTS / "test_time.json"


def answer(presses: list[int], written: str) -> str | None:
    return R.answer_of(R.prompt(presses, "working") + written)


def checks(presses: list[int], written: str) -> bool:
    """Does every step of the working hold? One lamp state per press, each the last one flipped on a 1, then the answer."""
    if "=" not in written or not written.endswith("."):
        return False
    work, ans = written[:-1].split("=", 1)
    states, lamp = work.split(",") if work else [], 0
    if len(states) != len(presses):
        return False
    for b, s in zip(presses, states):
        if s != str((lamp + b) % 2):
            return False
        lamp = int(s)
    return ans == str(lamp)


def vote(presses: list[int], tries: list[str]) -> str | None:
    """The most common answer; a tie goes to the answer that appeared first. Unreadable answers do not vote."""
    answers = [a for a in (answer(presses, w) for w in tries) if a is not None]
    if not answers:
        return None
    count = Counter(answers)
    return max(answers, key=lambda a: (count[a], -answers.index(a)))


def best_of(presses: list[int], tries: list[str]) -> str | None:
    """The answer of the first try whose working checks; if none does, the vote."""
    for w in tries:
        if checks(presses, w):
            return answer(presses, w)
    return vote(presses, tries)


def scores(tests: dict, record: dict) -> dict:
    """Share right per length for one try (averaged over all tries), the vote and best of N, for each N in NS."""
    out = {}
    for k, lists in tests.items():
        rec, truth = record[str(k)], [str(R.solve(p)[1]) for p in lists]
        one = float(np.mean([[answer(p, w) == t for w in ws] for p, ws, t in zip(lists, rec, truth)]))
        out[str(k)] = {"one": one,
                       "vote": {str(n): float(np.mean([vote(p, ws[:n]) == t for p, ws, t in zip(lists, rec, truth)])) for n in NS},
                       "best": {str(n): float(np.mean([best_of(p, ws[:n]) == t for p, ws, t in zip(lists, rec, truth)])) for n in NS},
                       "checked": float(np.mean([[checks(p, w) for w in ws] for p, ws in zip(lists, rec)])),
                       "tokens": float(np.mean([[len(w) for w in ws] for ws in rec]))}
    return out


def main() -> None:
    model, rng = GPT.load(grpo.DIR / "before_0.npz"), np.random.default_rng(SEED)
    tests = R.test_set(per_k=LISTS)
    record = {}
    for k, lists in tests.items():
        record[str(k)] = [[R.decode(w) for w in grpo.sample_group(model, p, TRIES, rng)] for p in lists]
        print(f"  {k} presses: {LISTS} lists x {TRIES} tries", flush=True)
    s = scores(tests, record)
    for k, v in s.items():
        print(f"{k:>3}: one {v['one']:.0%}  vote of 7 {v['vote']['7']:.0%}  vote of 31 {v['vote']['31']:.0%}  best of 7 {v['best']['7']:.0%}  best of 31 {v['best']['31']:.0%}")
    OUT.write_text(json.dumps({"model": "grpo/before_0.npz", "tries": TRIES, "lists": LISTS, "seed": SEED, "ns": NS, "temperature": grpo.TEMP,
                               "train_k": R.TRAIN_K, "test_k": R.TEST_K, "tests": {k: ["".join(map(str, p)) for p in v] for k, v in tests.items()},
                               "record": record, "scores": s}, separators=(",", ":")))
    print(f"wrote {OUT.relative_to(paths.ROOT)} ({OUT.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
