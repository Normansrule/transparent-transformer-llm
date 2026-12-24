"""Learning to think from a reward alone, at the course's scale: Group Relative Policy Optimization (GRPO).

DeepSeek-R1 learned to write long chains of thought by reinforcement learning. The model writes several answers to each
question, a program checks only whether each final answer is right, and the model is nudged towards the answers that
scored better than their group's average (GRPO: DeepSeekMath, Shao et al. 2024; DeepSeek-R1, 2025). Nobody tells it
to think; during training its answers grew longer because longer, worked answers were more often right.

The same experiment on reasoning.py's lamp. It starts from reasoning.py's model that writes its working (trained on
worked examples, right on every list of 2 to 10 presses). Stage 1 is a short course of ordinary next-token training on
a mixture: after the same prompt ("1011:"), half the examples write the working ("1,1,0,1=1.") and half answer at
once ("=1."). The model keeps both habits and picks one at random, about half the time each. Stage 2 is GRPO with
nothing but a reward: 1 if the answer after "=" is right, 0 if not. Whether to think is never mentioned.

    python -m transparent_transformer.grpo           # about 5 minutes per seed (or run "one 0" and "one 1" side by side with OMP_NUM_THREADS=1); artifacts/grpo.json and artifacts/grpo/
    python -m transparent_transformer.grpo one 0     # one seed
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np

from . import paths
from . import reasoning as R
from .loss import cross_entropy
from .optimizer import AdamW, clip_gradients, cosine_schedule
from .transformer import GPT

THINK_SHARE, STAGE1_STEPS, STAGE1_LR = 0.5, 300, 1e-3   # stage 1: half the examples think, half answer at once
RL_K, RL_STEPS = (2, 10), 50                # stage 2: reward only, lists of 2 to 10 presses
QUESTIONS, GROUP, TEMP, RL_LR = 32, 8, 1.0, 2e-4
EVAL_LISTS, EVAL_SAMPLES = 25, 8            # sampled scoring: 25 lists per length, 8 answers each
SEEDS = (0, 1)
DIR = paths.ARTIFACTS / "grpo"
OUT = paths.ARTIFACTS / "grpo.json"


def thinks(written: str) -> bool:
    """Did the answer write any working before "="?"""
    return not written.startswith("=")


def stage1_batch(rng: np.random.Generator, B: int, T: int):
    x = np.full((B, T), R.END, dtype=np.int64)
    y = np.full((B, T), R.END, dtype=np.int64)
    mask = np.zeros((B, T), dtype=np.float32)
    for b in range(B):
        presses = [int(v) for v in rng.integers(0, 2, size=int(rng.integers(R.TRAIN_K[0], R.TRAIN_K[1] + 1)))]
        run, ans = R.solve(presses)
        tail = ",".join(map(str, run)) + f"={ans}." if rng.random() < THINK_SHARE else f"={ans}."
        p, t = R.encode(R.prompt(presses, "working")), R.encode(tail)
        seq = p + t
        x[b, :len(seq) - 1], y[b, :len(seq) - 1] = seq[:-1], seq[1:]
        mask[b, len(p) - 1:len(seq) - 1] = 1.0
    return x, y, mask


def stage1(seed: int, steps: int = STAGE1_STEPS, log_every: int = 20) -> tuple[GPT, list]:
    """From reasoning.py's working model, ordinary next-token training on the mixture: worked and instant answers, half and half."""
    model = GPT.load(R.DIR / f"working_{seed}.npz")
    opt, rng, log, t0 = AdamW(model.parameters(), lr=STAGE1_LR), np.random.default_rng(seed), [], time.time()
    for step in range(steps):
        x, y, mask = stage1_batch(rng, R.BATCH, R.CFG["context_length"])
        loss, dlogits = cross_entropy(model.forward(x), y, mask)
        model.backward(dlogits)
        grads = model.gradients()
        clip_gradients(grads, 1.0)
        opt.step(grads, lr=cosine_schedule(step, steps, STAGE1_LR, warmup=20))
        if step % log_every == 0 or step == steps - 1:
            log.append({"step": step, "loss": round(loss, 4)})
            print(f"  stage 1 seed {seed} step {step:>5}  loss {loss:.4f}  {time.time() - t0:.0f}s", flush=True)
    return model, log


def softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def sample_group(model: GPT, presses: list[int], G: int, rng: np.random.Generator, temp: float = TEMP, max_new: int = 26) -> list[list[int]]:
    """G answers to one question, sampled at temperature `temp`, written side by side. Each is cut after its "."."""
    p = R.encode(R.prompt(presses, "working"))
    seqs, done = [list(p) for _ in range(G)], [False] * G
    for _ in range(max_new):
        if all(done) or len(seqs[0]) >= model.cfg.context_length:
            break
        probs = softmax(model.forward(np.array(seqs))[:, -1].astype(np.float64) / temp)
        for g in range(G):
            nxt = R.END if done[g] else int(rng.choice(len(probs[g]), p=probs[g]))
            seqs[g].append(nxt)
            done[g] = done[g] or nxt == R.END
    out = [s[len(p):] for s in seqs]
    return [w[:w.index(R.END) + 1] if R.END in w else w for w in out]


def reward(presses: list[int], written: list[int]) -> float:
    """1 if the answer after "=" is the lamp at the end, else 0. Nothing else is checked."""
    return 1.0 if R.answer_of(R.prompt(presses, "working") + R.decode(written)) == str(R.solve(presses)[1]) else 0.0


def grpo_step(model: GPT, opt: AdamW, rng: np.random.Generator, lr: float) -> dict:
    rows, rewards, think, length = [], [], [], []
    for _ in range(QUESTIONS):
        presses = [int(v) for v in rng.integers(0, 2, size=int(rng.integers(RL_K[0], RL_K[1] + 1)))]
        group = sample_group(model, presses, GROUP, rng)
        r = np.array([reward(presses, w) for w in group])
        adv = (r - r.mean()) / (r.std() + 1e-6) if r.std() > 0 else np.zeros_like(r)   # better or worse than its group
        rewards.extend(r); think.extend(thinks(R.decode(w)) for w in group); length.extend(len(w) for w in group)
        p = R.encode(R.prompt(presses, "working"))
        rows += [(p, w, a) for w, a in zip(group, adv) if a != 0]
    stats = {"reward": float(np.mean(rewards)), "think": float(np.mean(think)), "length": float(np.mean(length)), "used": len(rows)}
    if not rows:
        return stats
    T = max(len(p) + len(w) for p, w, _ in rows) - 1
    x = np.full((len(rows), T), R.END, dtype=np.int64)
    y = np.full((len(rows), T), R.END, dtype=np.int64)
    weight = np.zeros((len(rows), T), dtype=np.float64)
    for i, (p, w, a) in enumerate(rows):
        seq = p + w
        x[i, :len(seq) - 1], y[i, :len(seq) - 1] = seq[:-1], seq[1:]
        weight[i, len(p) - 1:len(seq) - 1] = a / (len(w) * QUESTIONS * GROUP)   # GRPO: mean over each answer, then the batch
    probs = softmax(model.forward(x).astype(np.float64))
    onehot = np.zeros_like(probs)
    np.put_along_axis(onehot, y[..., None], 1.0, axis=-1)
    # loss = -sum(weight * log p(written token)); its gradient with respect to the scores is weight * (p - onehot)
    model.backward(((probs - onehot) * weight[..., None]).astype(np.float32))
    grads = model.gradients()
    clip_gradients(grads, 1.0)
    opt.step(grads, lr=lr)
    return stats


def sampled(model: GPT, seed: int = 9) -> dict:
    """Score by sampling, as the model is used in GRPO: EVAL_SAMPLES answers to each of EVAL_LISTS lists per length."""
    rng, tests, out = np.random.default_rng(seed), R.test_set(per_k=EVAL_LISTS), {}
    for k, lists in tests.items():
        right = think = right_t = right_d = n_t = 0
        for p in lists:
            for w in sample_group(model, p, EVAL_SAMPLES, rng):
                ok, t = reward(p, w), thinks(R.decode(w))
                right += ok; think += t; n_t += t; right_t += ok * t; right_d += ok * (not t)
        n = len(lists) * EVAL_SAMPLES
        out[str(k)] = {"right": right / n, "think": think / n, "right_if_think": right_t / max(1, n_t), "right_if_not": right_d / max(1, n - n_t)}
    return out


def rl(model: GPT, seed: int, steps: int = RL_STEPS, log_every: int = 1) -> list:
    opt, rng, log, t0 = AdamW(model.parameters(), lr=RL_LR, weight_decay=0.0), np.random.default_rng(100 + seed), [], time.time()
    for step in range(steps):
        s = grpo_step(model, opt, rng, RL_LR)
        if step % log_every == 0 or step == steps - 1:
            log.append({"step": step, **{k: round(v, 4) for k, v in s.items()}})
            print(f"  GRPO seed {seed} step {step:>4}  reward {s['reward']:.2f}  thinks {s['think']:.0%}  length {s['length']:.1f}  used {s['used']}  {time.time() - t0:.0f}s", flush=True)
    return log


def one(seed: int) -> dict:
    DIR.mkdir(parents=True, exist_ok=True)
    model, log1 = stage1(seed)
    model.save(DIR / f"before_{seed}.npz")
    before = sampled(model)
    print(f"seed {seed} before: " + "  ".join(f"{k}: {v['right']:.0%} right, {v['think']:.0%} think" for k, v in before.items()), flush=True)
    log2 = rl(model, seed)
    model.save(DIR / f"after_{seed}.npz")
    after = sampled(model)
    print(f"seed {seed} after:  " + "  ".join(f"{k}: {v['right']:.0%} right, {v['think']:.0%} think" for k, v in after.items()), flush=True)
    run = {"seed": seed, "params": model.num_parameters(), "stage1_log": log1, "rl_log": log2, "before": before, "after": after}
    (DIR / f"run_{seed}.json").write_text(json.dumps(run))
    return run


def collect() -> dict:
    out = {"think_share": THINK_SHARE, "stage1_steps": STAGE1_STEPS, "stage1_lr": STAGE1_LR, "train_k": R.TRAIN_K, "rl_k": RL_K, "rl_steps": RL_STEPS,
           "questions": QUESTIONS, "group": GROUP, "temperature": TEMP, "rl_lr": RL_LR, "eval_lists": EVAL_LISTS, "eval_samples": EVAL_SAMPLES,
           "config": R.CFG, "test_k": R.TEST_K, "runs": [json.loads((DIR / f"run_{s}.json").read_text()) for s in SEEDS]}
    OUT.write_text(json.dumps(out, indent=1))
    return out


def main() -> None:
    if sys.argv[1:2] == ["one"]:
        one(int(sys.argv[2]))
        return
    if sys.argv[1:2] != ["collect"]:
        for seed in SEEDS:
            one(seed)
    collect()


if __name__ == "__main__":
    main()
