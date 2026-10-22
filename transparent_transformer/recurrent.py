"""
ADVANCED 8 - OTHER MODEL FAMILIES: WHAT CAME BEFORE AND BESIDE THE TRANSFORMER
===============================================================================
Run:  python -m transparent_transformer.recurrent       (6 training runs on the novels, about an hour)

Three language models that read text one token at a time and carry a memory forward, instead of looking back at
every earlier token like attention does. All three have about 150 thousand parameters, like the lesson transformer,
and are trained on the same novels with the same loop, so the losses compare directly.

    RNN   (Elman, 1990)            h = tanh(x Wx + h_prev Wh + b)                 one memory vector, rewritten every step
    LSTM  (Hochreiter and          gates decide what to forget, what to write     a protected memory cell: long-range
           Schmidhuber, 1997)      and what to show                               memory without vanishing gradients
    gated linear recurrence        h = a * h_prev + (1 - a) * v, with the gate a   the core idea of modern "state space"
    (the idea behind Mamba)        computed from the current token                 models such as Mamba: no tanh inside the
                                                                                    loop, so it can be computed in parallel

As everywhere in this repository, every backward pass is written out by hand (backpropagation through time) and
checked against numerical gradients in tests/test_recurrent.py.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from types import SimpleNamespace

import numpy as np

from . import paths
from .layers import Layer
from .modern import Dense, RMSNorm, SwiGLU


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


@dataclass
class RecConfig:
    kind: str = "lstm"            # "rnn" | "lstm" | "ssm" (gated linear recurrence)
    vocab_size: int = 768
    context_length: int = 64      # only the training window: these models can read any length
    d_model: int = 96
    n_layers: int = 1
    d_ff: int = 185               # ssm blocks only: the SwiGLU MLP's width
    seed: int = 1337

    def to_dict(self):
        return asdict(self)


# ---------------------------------------------------------------------------------------------- layers
class RNNLayer(Layer):
    """Elman RNN: the memory h is squashed through tanh and rewritten at every step."""

    def __init__(self, d, rng):
        super().__init__()
        self.params["Wx"] = (rng.standard_normal((d, d)) / np.sqrt(d)).astype(np.float32)
        self.params["Wh"] = (rng.standard_normal((d, d)) * 0.5 / np.sqrt(d)).astype(np.float32)
        self.params["b"] = np.zeros(d, dtype=np.float32)

    def forward(self, x):
        B, T, d = x.shape
        self.x, pre = x, x @ self.params["Wx"] + self.params["b"]
        hs = np.zeros((B, T + 1, d), dtype=pre.dtype)                      # hs[:, 0] is the starting memory: zeros
        for t in range(T):
            hs[:, t + 1] = np.tanh(pre[:, t] + hs[:, t] @ self.params["Wh"])
        self.hs = hs
        return hs[:, 1:]

    def backward(self, dout):
        B, T, d = dout.shape
        Wh, hs = self.params["Wh"], self.hs
        dpre, dWh, carry = np.zeros_like(dout), np.zeros_like(Wh), np.zeros((B, d), dtype=dout.dtype)
        for t in reversed(range(T)):                                       # backpropagation through time
            dh = dout[:, t] + carry
            dp = dh * (1 - hs[:, t + 1] ** 2)                              # through tanh
            dWh += hs[:, t].T @ dp
            carry = dp @ Wh.T                                              # blame flows to the previous memory
            dpre[:, t] = dp
        self.grads["Wh"] = dWh
        self.grads["Wx"] = self.x.reshape(-1, d).T @ dpre.reshape(-1, d)
        self.grads["b"] = dpre.reshape(-1, d).sum(axis=0)
        return dpre @ self.params["Wx"].T


class LSTMLayer(Layer):
    """Long short-term memory: a cell c that is only changed through gates. i = how much to write, f = how much to
    keep, g = what to write, o = how much of the cell to show as the output h."""

    def __init__(self, d, rng):
        super().__init__()
        self.params["Wx"] = (rng.standard_normal((d, 4 * d)) / np.sqrt(d)).astype(np.float32)
        self.params["Wh"] = (rng.standard_normal((d, 4 * d)) / np.sqrt(d)).astype(np.float32)
        b = np.zeros(4 * d, dtype=np.float32)
        b[d:2 * d] = 1.0                                                   # start by remembering (forget gate open)
        self.params["b"] = b

    def forward(self, x):
        B, T, d = x.shape
        self.x, pre = x, x @ self.params["Wx"] + self.params["b"]
        hs, cs = np.zeros((B, T + 1, d), dtype=pre.dtype), np.zeros((B, T + 1, d), dtype=pre.dtype)
        self.gates = np.zeros((B, T, 4 * d), dtype=pre.dtype)
        for t in range(T):
            z = pre[:, t] + hs[:, t] @ self.params["Wh"]
            i, f, o = sigmoid(z[:, :d]), sigmoid(z[:, d:2 * d]), sigmoid(z[:, 3 * d:])
            g = np.tanh(z[:, 2 * d:3 * d])
            cs[:, t + 1] = f * cs[:, t] + i * g
            hs[:, t + 1] = o * np.tanh(cs[:, t + 1])
            self.gates[:, t] = np.concatenate([i, f, g, o], axis=-1)
        self.hs, self.cs = hs, cs
        return hs[:, 1:]

    def backward(self, dout):
        B, T, d = dout.shape
        Wh, hs, cs = self.params["Wh"], self.hs, self.cs
        dz_all, dWh = np.zeros((B, T, 4 * d), dtype=dout.dtype), np.zeros_like(Wh)
        dh_next, dc_next = np.zeros((B, d), dtype=dout.dtype), np.zeros((B, d), dtype=dout.dtype)
        for t in reversed(range(T)):
            i, f, g, o = (self.gates[:, t, k * d:(k + 1) * d] for k in range(4))
            tc = np.tanh(cs[:, t + 1])
            dh = dout[:, t] + dh_next
            dc = dc_next + dh * o * (1 - tc ** 2)                          # the cell's gradient: the "highway"
            dz = np.concatenate([dc * g * i * (1 - i),                      # input gate
                                 dc * cs[:, t] * f * (1 - f),               # forget gate
                                 dc * i * (1 - g ** 2),                     # candidate
                                 dh * tc * o * (1 - o)], axis=-1)           # output gate
            dWh += hs[:, t].T @ dz
            dh_next, dc_next = dz @ Wh.T, dc * f                           # through the forget gate, not a squash
            dz_all[:, t] = dz
        self.grads["Wh"] = dWh
        self.grads["Wx"] = self.x.reshape(-1, d).T @ dz_all.reshape(-1, 4 * d)
        self.grads["b"] = dz_all.reshape(-1, 4 * d).sum(axis=0)
        return dz_all @ self.params["Wx"].T


def linear_scan(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """h_t = a_t * h_(t-1) + b_t along axis 1, starting from h = 0, WITHOUT a loop over t ("parallel scan").
    Two steps in a row are again one step of the same shape: (a2, b2) after (a1, b1) = (a2 a1, a2 b1 + b2).
    So join each position with the one k places back, for k = 1, 2, 4, ...: after log2(T) rounds every position
    has absorbed all earlier ones. This is how Mamba and its relatives compute the recurrence on a graphics card."""
    A, H = a.copy(), b.copy()
    k, T = 1, a.shape[1]
    while k < T:
        H[:, k:] = A[:, k:] * H[:, :-k] + H[:, k:]                        # right side is computed before any of it is stored
        A[:, k:] = A[:, k:] * A[:, :-k]
        k *= 2
    return H


def blelloch_scan(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The same result as linear_scan, with about 4 times the loop's arithmetic instead of 1.5 x log2(T) times
    (Blelloch, 1990). Think of a tree over the positions. Up the tree: each node joins its two halves (n - 1 joins in
    all). Down the tree: each node hands its left half "everything before me", and its right half "everything before
    me, then my left half" (n - 1 joins again). 2 log2(T) rounds instead of log2(T), but no wasted work."""
    B, T, d = b.shape
    n = 1 << max(0, (T - 1).bit_length())                                 # pad to a power of two with "do nothing" steps
    A, H = np.ones((B, n, d), a.dtype), np.zeros((B, n, d), b.dtype)
    A[:, :T], H[:, :T] = a, b
    a0, b0 = A.copy(), H.copy()                                           # each step on its own, for the last join
    s = 1
    while s < n:                                                          # up the tree
        k = np.arange(2 * s - 1, n, 2 * s)
        H[:, k] = A[:, k] * H[:, k - s] + H[:, k]
        A[:, k] = A[:, k] * A[:, k - s]
        s *= 2
    A[:, n - 1], H[:, n - 1] = 1, 0                                       # the root's "everything before" is nothing
    s = n // 2
    while s >= 1:                                                         # down the tree
        k = np.arange(2 * s - 1, n, 2 * s)
        la, lb = A[:, k - s].copy(), H[:, k - s].copy()                   # the left half's own join
        A[:, k - s], H[:, k - s] = A[:, k], H[:, k]                       # left half: everything before this node
        H[:, k] = la * H[:, k] + lb                                       # right half: before this node, then the left half
        A[:, k] = la * A[:, k]
        s //= 2
    return (a0 * H + b0)[:, :T]                                           # everything before t, then step t itself


class GatedRecurrence(Layer):
    """h_t = a_t * h_{t-1} + (1 - a_t) * v_t, then y = (h * SiLU(gate)) Wo. The keep-gate a_t depends on the current
    token, so the model chooses what to remember ("selective", as in Mamba). There is no tanh inside the loop: the
    recurrence is linear in h, which is what lets real implementations compute it in parallel (a scan)."""
    parallel = False                   # "doubling" (or True) or "blelloch": a parallel scan. Same numbers, but on one CPU core it is SLOWER (more total
                                       # work); it wins only on hardware that runs thousands of steps at once (advanced 8)

    def __init__(self, d, rng, out_std):
        super().__init__()
        self.wv, self.wa, self.wg = Dense(d, d, rng, bias=False), Dense(d, d, rng, bias=True), Dense(d, d, rng, bias=False)
        self.wa.params["b"][:] = 2.0                                       # start by keeping about 88% each step
        self.wo = Dense(d, d, rng, std=out_std, bias=False)

    def forward(self, z):
        B, T, d = z.shape
        v, a = self.wv.forward(z), sigmoid(self.wa.forward(z))
        gp = self.wg.forward(z); gs = sigmoid(gp); g = gp * gs
        hs = np.zeros((B, T + 1, d), dtype=v.dtype)
        if self.parallel:
            hs[:, 1:] = (blelloch_scan if self.parallel == "blelloch" else linear_scan)(a, (1 - a) * v)
        else:
            for t in range(T):
                hs[:, t + 1] = a[:, t] * hs[:, t] + (1 - a[:, t]) * v[:, t]
        self.v, self.a, self.gp, self.gs, self.g, self.hs = v, a, gp, gs, g, hs
        return self.wo.forward(hs[:, 1:] * g)

    def backward(self, dy):
        B, T, d = dy.shape
        dhg = self.wo.backward(dy)
        h = self.hs[:, 1:]
        dh_out, dg = dhg * self.g, dhg * h
        dgp = dg * self.gs * (1 + self.gp * (1 - self.gs))                 # through SiLU
        if self.parallel:              # the gradient obeys the same kind of recurrence, run backwards in time:
            a_next = np.concatenate([self.a[:, 1:], np.zeros_like(self.a[:, :1])], axis=1)   # dh_t = out_t + a_(t+1) dh_(t+1)
            dh = (blelloch_scan if self.parallel == "blelloch" else linear_scan)(a_next[:, ::-1], dh_out[:, ::-1])[:, ::-1]
            dv, da = dh * (1 - self.a), dh * (self.hs[:, :-1] - self.v)
        else:
            dv, da, carry = np.zeros_like(dy), np.zeros_like(dy), np.zeros((B, d), dtype=dy.dtype)
            for t in reversed(range(T)):                                   # the same scan, backwards
                dh = dh_out[:, t] + carry
                dv[:, t] = dh * (1 - self.a[:, t])
                da[:, t] = dh * (self.hs[:, t] - self.v[:, t])
                carry = dh * self.a[:, t]
        dap = da * self.a * (1 - self.a)
        return self.wv.backward(dv) + self.wa.backward(dap) + self.wg.backward(dgp)


class SSMBlock(Layer):
    """A transformer block with attention swapped for the gated recurrence: x + mix(norm(x)), then x + MLP(norm(x))."""

    def __init__(self, cfg, rng):
        super().__init__()
        out_std = 0.02 / np.sqrt(2 * cfg.n_layers)
        self.n1, self.n2 = RMSNorm(cfg.d_model), RMSNorm(cfg.d_model)
        self.mix = GatedRecurrence(cfg.d_model, rng, out_std)
        self.mlp = SwiGLU(SimpleNamespace(d_model=cfg.d_model, d_ff=cfg.d_ff, bias=False), rng, out_std)

    def forward(self, x):
        x = x + self.mix.forward(self.n1.forward(x))
        return x + self.mlp.forward(self.n2.forward(x))

    def backward(self, d):
        d = d + self.n2.backward(self.mlp.backward(d))
        return d + self.n1.backward(self.mix.backward(d))


# ---------------------------------------------------------------------------------------------- the model
class RecurrentLM:
    """Same interface as transformer.GPT: forward(ids) -> logits, backward(dlogits), parameters(), save(), load()."""

    def __init__(self, cfg: RecConfig):
        self.cfg = cfg
        rng = np.random.default_rng(cfg.seed)
        self.emb = Layer()
        self.emb.params["tok"] = (rng.standard_normal((cfg.vocab_size, cfg.d_model)) * 0.02).astype(np.float32)
        Lay = {"rnn": lambda: RNNLayer(cfg.d_model, rng), "lstm": lambda: LSTMLayer(cfg.d_model, rng),
               "ssm": lambda: SSMBlock(cfg, rng)}[cfg.kind]
        self.layers = [Lay() for _ in range(cfg.n_layers)]
        self.norm_f = RMSNorm(cfg.d_model)

    def forward(self, ids, capture: bool = False):
        self.ids = ids
        x = self.emb.params["tok"][ids]
        for layer in self.layers:
            x = layer.forward(x)
        self.h = self.norm_f.forward(x)
        return self.h @ self.emb.params["tok"].T                             # tied output layer, as in our GPT

    def backward(self, dlogits):
        W = self.emb.params["tok"]
        dW = dlogits.reshape(-1, W.shape[0]).T @ self.h.reshape(-1, W.shape[1])
        d = self.norm_f.backward(dlogits @ W)
        for layer in reversed(self.layers):
            d = layer.backward(d)
        dtok = np.zeros_like(W)
        np.add.at(dtok, self.ids.reshape(-1), d.reshape(-1, d.shape[-1]))
        self.emb.grads["tok"] = dtok + dW

    def _named_layers(self):
        yield "emb", self.emb
        for i, l in enumerate(self.layers):
            if isinstance(l, SSMBlock):
                yield f"layer{i}.n1", l.n1
                for n in ("wv", "wa", "wg", "wo"):
                    yield f"layer{i}.mix.{n}", getattr(l.mix, n)
                yield f"layer{i}.n2", l.n2
                for n in ("gate", "up", "down"):
                    yield f"layer{i}.mlp.{n}", getattr(l.mlp, n)
            else:
                yield f"layer{i}", l
        yield "norm_f", self.norm_f

    def parameters(self):
        return {f"{n}.{k}": v for n, l in self._named_layers() for k, v in l.params.items()}

    def gradients(self):
        return {f"{n}.{k}": v for n, l in self._named_layers() for k, v in l.grads.items()}

    def set_parameters(self, new):
        for n, l in self._named_layers():
            for k in l.params:
                l.params[k] = new[f"{n}.{k}"]

    def num_parameters(self) -> int:
        return sum(p.size for p in self.parameters().values())

    def state_bytes(self) -> int:
        """Memory carried from one token to the next while generating, at 16 bits per number: fixed, however long the text."""
        per = {"rnn": 1, "lstm": 2, "ssm": 1}[self.cfg.kind]                 # an LSTM keeps h and the cell c
        return per * self.cfg.n_layers * self.cfg.d_model * 2

    def save(self, path):
        np.savez_compressed(path, __config__=json.dumps(self.cfg.to_dict()), **self.parameters())

    @classmethod
    def load(cls, path):
        data = np.load(path, allow_pickle=False)
        m = cls(RecConfig(**json.loads(str(data["__config__"]))))
        m.set_parameters({k: data[k] for k in data.files if k != "__config__"})
        return m


# ------------------------------------------------------------------------------------------- the comparison
FAMILIES = [  # each about 150 thousand parameters, like the lesson transformer
    ("RNN (2 layers, width 120)", dict(kind="rnn", d_model=120, n_layers=2)),
    ("LSTM (1 layer, width 96)", dict(kind="lstm", d_model=96, n_layers=1)),
    ("gated linear recurrence (2 blocks, width 64)", dict(kind="ssm", d_model=64, n_layers=2, d_ff=185)),
]
OUT = paths.ARTIFACTS / "families.json"


def token_losses(model, ids: np.ndarray, length: int) -> tuple[np.ndarray, np.ndarray]:
    """Loss of every token in `length`-token windows, and whether that token could be COPIED: the pair
    (previous token, this token) already appeared earlier in the same window."""
    from .loss import log_softmax
    losses, copyable = [], []
    for s in range(0, len(ids) - length - 1, length):
        x, y = ids[s:s + length], ids[s + 1:s + length + 1]
        lp = log_softmax(model.forward(x[None]))[0]
        losses.append(-lp[np.arange(length), y])
        seen, c = set(), np.zeros(length, dtype=bool)
        for t in range(length):
            pair = (int(x[t]), int(y[t]))
            c[t] = pair in seen
            seen.add(pair)
        copyable.append(c)
    return np.array(losses), np.array(copyable)


def comparison_models(train, val):
    """Every family at about 150 thousand parameters, plus the two transformers of advanced 2 (trained here if missing)."""
    from .modern import BASE, GPT2_FLAGS, ModernConfig, ModernGPT
    from .scaling import train_lm
    models = {}
    for name, flags in FAMILIES:
        f = paths.ARTIFACTS / "scaling" / f"family_{flags['kind']}.npz"
        if f.exists():
            models[name] = RecurrentLM.load(f)
    for name, file, flags in [("transformer, GPT-2 style", "gpt2_books.npz", dict(GPT2_FLAGS, d_ff=256)),
                              ("transformer, LLaMA style", "llama_books.npz",
                               dict(norm="rms", pos="rope", mlp="swiglu", bias=False, n_kv_heads=2, d_ff=206))]:
        f = paths.ARTIFACTS / "scaling" / file
        if not f.exists():
            m = ModernGPT(ModernConfig(**BASE, **flags, seed=1337))
            train_lm(m, train, val, lr=3e-3, seed=0, label=name[:8])
            m.save(f)
        models[name] = ModernGPT.load(f)
    return models


def profile(train, val, length: int = 256) -> dict:
    """Two questions for every model, on held-out text. (1) Copying: how well does it predict a token that already
    appeared, after the same previous token, earlier in the window? (2) Reading 256 tokens after training on 64."""
    from .long_context import with_length
    from .modern import ModernGPT
    res = {"copy": {}, "long": {}, "length": length}
    for name, m in comparison_models(train, val).items():
        loss, cp = token_losses(m, val, 64)
        res["copy"][name] = {"copyable": float(loss[cp].mean()), "other": float(loss[~cp].mean()), "share": float(cp.mean())}
        if isinstance(m, ModernGPT):
            if m.cfg.pos != "rope":
                continue                                                   # a learned position table stops at 64
            m = with_length(m, length, 1.0)
        c = token_losses(m, val, length)[0].mean(axis=0)
        res["long"][name] = [float(c[:64].mean()), float(c[64:128].mean()), float(c[128:].mean())]
    (paths.ARTIFACTS / "families_profile.json").write_text(json.dumps(res, indent=1))
    for n, r in res["copy"].items():
        lb = res["long"].get(n)
        print(f"{n:<48} copyable {r['copyable']:.3f}  other {r['other']:.3f}" +
              (f"   | 256 tokens: {lb[0]:.3f} {lb[1]:.3f} {lb[2]:.3f}" if lb else "   | cannot read past 64"))
    return res


def copy_task(lengths=(8, 32), steps: int = 1500, symbols: int = 32, seed: int = 0) -> dict:
    """Show a model n random tokens, then the same n again. To predict the repeat it must recall exactly what it saw.
    A transformer can look back at any earlier token; a recurrent model must have squeezed all n into its fixed state.
    Every family is trained from scratch on this task, at the same sizes as on the novels. Reports the share of the
    repeated tokens each model predicts correctly (chance: 1 in `symbols`)."""
    from .loss import cross_entropy
    from .modern import BASE, GPT2_FLAGS, ModernConfig, ModernGPT
    from .optimizer import AdamW, clip_gradients, cosine_schedule
    makers = [(n, lambda f=f: RecurrentLM(RecConfig(**f, seed=1337))) for n, f in FAMILIES] + [
        ("transformer, GPT-2 style", lambda: ModernGPT(ModernConfig(**BASE, **dict(GPT2_FLAGS, d_ff=256), seed=1337))),
        ("transformer, LLaMA style", lambda: ModernGPT(ModernConfig(**BASE, norm="rms", pos="rope", mlp="swiglu", bias=False,
                                                                      n_kv_heads=2, d_ff=206, seed=1337)))]
    out = paths.ARTIFACTS / "families_copy.json"
    res = json.loads(out.read_text()) if out.exists() else {"symbols": symbols, "steps": steps, "runs": {}}
    for n in lengths:
        rng = np.random.default_rng(seed)
        test = rng.integers(3, 3 + symbols, size=(256, n))
        for name, make in makers:
            key = f"{name} | {n}"
            if key in res["runs"]:
                continue
            m, t0 = make(), time.time()
            opt, mask = AdamW(m.parameters(), lr=3e-3), np.zeros((1, 2 * n - 1))
            mask[:, n - 1:] = 1                                              # only the repeat is scored
            for step in range(steps):
                s = rng.integers(3, 3 + symbols, size=(16, n))
                full = np.concatenate([s, s], 1)
                _, dl = cross_entropy(m.forward(full[:, :-1]), full[:, 1:], np.repeat(mask, 16, 0))
                m.backward(dl)
                g = m.gradients()
                clip_gradients(g, 1.0)
                opt.step(g, lr=cosine_schedule(step, steps, 3e-3))
            full = np.concatenate([test, test], 1)
            pred = m.forward(full[:, :-1]).argmax(-1)[:, n - 1:]
            acc = float((pred == full[:, n:]).mean())
            res["runs"][key] = {"name": name, "length": n, "accuracy": acc, "seconds": round(time.time() - t0, 1)}
            print(f"  copy {n:>2} tokens | {name:<46} {100 * acc:5.1f}% right  ({time.time() - t0:.0f}s)")
            out.write_text(json.dumps(res, indent=1))
    return res


def longer(steps: int = 15_000) -> dict:
    """Five times the training budget for the best transformer and the best recurrence: does the order hold?"""
    from .modern import BASE, ModernConfig, ModernGPT
    from .scaling import load_prose_data, train_lm
    _, train, val = load_prose_data("books")
    out = paths.ARTIFACTS / "families_longer.json"
    res = json.loads(out.read_text()) if out.exists() else {}
    for name, make in [("gated linear recurrence", lambda: RecurrentLM(RecConfig(**FAMILIES[2][1], seed=1337))),
                       ("transformer, LLaMA style", lambda: ModernGPT(ModernConfig(**BASE, norm="rms", pos="rope", mlp="swiglu",
                                                                                     bias=False, n_kv_heads=2, d_ff=206, seed=1337)))]:
        if name in res:
            continue
        log = train_lm(make(), train, val, steps=steps, lr=3e-3, eval_every=250, patience=99, seed=0, label=name[:8])
        res[name] = {"best_val": log["best_val"], "best_step": log["best_step"], "val_steps": log["val_steps"],
                     "val_loss": log["val_loss"], "seconds": log["seconds"]}
        out.write_text(json.dumps(res, indent=1))
    return res


def main() -> None:
    from .scaling import load_prose_data, train_lm
    from .sampling import generate
    ap = argparse.ArgumentParser(description="Advanced 8: RNN, LSTM and a gated linear recurrence on the novels.")
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1])
    ap.add_argument("--longer", action="store_true", help="train the best two families 5 times longer (about 45 minutes)")
    ap.add_argument("--copy", action="store_true", help="the copy task: recall n random tokens exactly (about 15 minutes)")
    a = ap.parse_args()
    if a.copy:
        copy_task()
        return
    if a.longer:
        for n, r in longer().items():
            print(f"{n:<30} best held-out loss {r['best_val']:.3f} at step {r['best_step']:,}")
        return
    tok, train, val = load_prose_data("books")
    out = OUT.with_name(f"families_seeds{'-'.join(map(str, a.seeds))}.json")
    res = json.loads(out.read_text()) if out.exists() else {"runs": []}
    done = {(r["name"], r["seed"]) for r in res["runs"]}
    for seed in a.seeds:
        for name, flags in FAMILIES:
            if (name, seed) in done:
                continue
            model = RecurrentLM(RecConfig(**flags, seed=1337 + seed))
            print(f"\n{name} (seed {seed}): {model.num_parameters():,} parameters")
            log = train_lm(model, train, val, lr=3e-3, seed=seed, label=name[:8])
            res["runs"].append({"name": name, "seed": seed, "params": model.num_parameters(), "flags": flags,
                                "best_val": log["best_val"], "best_step": log["best_step"], "seconds": log["seconds"],
                                "state_bytes": model.state_bytes(),
                                "sample": tok.decode(generate(model, tok.encode("It was a"), max_new_tokens=40, temperature=0))})
            out.write_text(json.dumps(res, indent=1))
            if seed == 0:                                                  # kept for the long-text comparison below
                model.save(paths.ARTIFACTS / "scaling" / f"family_{flags['kind']}.npz")
    if 0 in a.seeds:
        profile(train, val)
    for name, _ in FAMILIES:
        rs = [r for r in res["runs"] if r["name"] == name]
        print(f"{name:<48}{rs[0]['params']:>10,}  " + "  ".join(f"{r['best_val']:.3f}" for r in rs))


if __name__ == "__main__":
    main()
