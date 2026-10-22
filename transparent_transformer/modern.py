r"""
ADVANCED 2 - THE MODERN BLOCK: WHAT CHANGED BETWEEN GPT-2 AND TODAY'S CHAT MODELS
=================================================================================
Run:  python -m transparent_transformer.modern                  (the GPT-2 -> LLaMA ladder on the weather text)
      python -m transparent_transformer.modern --corpus books   (the same on eight novels: much more to learn)

GPT-2 (2019) and the open chat models of 2023-2025 (LLaMA 2 and 3, Mistral, Qwen and many others) share the
same skeleton: embed, then blocks of  x = x + attention(norm(x));  x = x + mlp(norm(x)),  then predict.
Four parts were swapped. Each is a flag on ModernConfig, so they can be switched on one at a time and measured:

    part            GPT-2 (stages 1-10)                       modern                          flag
    normalisation   LayerNorm: subtract mean, divide by std   RMSNorm: divide by RMS only      norm="rms"
    position        a learned vector added per position       RoPE: rotate q and k by angle    pos="rope"
    MLP             up -> GELU -> down                        SwiGLU: gate * up -> down        mlp="swiglu"
    attention       every head has its own K and V            GQA: heads share K and V         n_kv_heads=2
    biases          on every linear layer                     none                            bias=False

Like everything in this repository the backward pass of every new piece is written by hand, and
tests/test_modern.py checks it against numerical gradients. With the GPT-2 flags this class computes exactly
what transformer.GPT computes (also tested), so the comparison changes one thing at a time.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import paths
from .attention import softmax
from .config import Config
from .layers import GELU, Layer, LayerNorm


@dataclass
class ModernConfig(Config):
    norm: str = "rms"              # "layer" (GPT-2) | "rms"
    pos: str = "rope"              # "learned" (GPT-2) | "rope"
    mlp: str = "swiglu"            # "gelu" (GPT-2) | "swiglu"
    n_kv_heads: int = 0            # 0 = one K and V per head (GPT-2); fewer = grouped-query attention
    bias: bool = False             # GPT-2 has biases; LLaMA has none
    rope_base: float = 10000.0
    rope_scale: float = 1.0        # < 1 squeezes positions (position interpolation, advanced 7)
    n_experts: int = 4             # mlp="moe" only: how many expert MLPs per block (advanced 6)
    top_k: int = 1                 # mlp="moe" only: experts used per token
    aux_coef: float = 0.01         # mlp="moe" only: weight of the load-balancing loss
    moe_gate: str = "auto"         # mlp="moe" only: "auto" = Switch-style for top-1, renormalised for top-k > 1; "renorm" always

    @property
    def kv_heads(self) -> int:
        return self.n_kv_heads or self.n_heads


GPT2_FLAGS = dict(norm="layer", pos="learned", mlp="gelu", n_kv_heads=0, bias=True)


# ---------------------------------------------------------------------------------------------- pieces
class Dense(Layer):
    """y = x W (+ b). The same as layers.Linear, with the bias optional."""

    def __init__(self, d_in, d_out, rng, std=0.02, bias=True):
        super().__init__()
        self.params["W"] = (rng.standard_normal((d_in, d_out)) * std).astype(np.float32)
        if bias:
            self.params["b"] = np.zeros(d_out, dtype=np.float32)

    def forward(self, x):
        self.x = x
        y = x @ self.params["W"]
        return y + self.params["b"] if "b" in self.params else y

    def backward(self, dout):
        x2, d2 = self.x.reshape(-1, self.x.shape[-1]), dout.reshape(-1, dout.shape[-1])
        self.grads["W"] = x2.T @ d2
        if "b" in self.params:
            self.grads["b"] = d2.sum(axis=0)
        return dout @ self.params["W"].T


class RMSNorm(Layer):
    """x / RMS(x) * g. LayerNorm without the mean subtraction and without the bias: cheaper, and it works as well."""

    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.params["g"] = np.ones(d, dtype=np.float32)
        self.eps = eps

    def forward(self, x):
        self.rms = np.sqrt((x * x).mean(axis=-1, keepdims=True) + self.eps)
        self.xhat = x / self.rms
        return self.xhat * self.params["g"]

    def backward(self, dout):
        n = dout.shape[-1]
        self.grads["g"] = (dout * self.xhat).reshape(-1, n).sum(axis=0)
        dxhat = dout * self.params["g"]
        return (dxhat - self.xhat * (dxhat * self.xhat).mean(axis=-1, keepdims=True)) / self.rms


def rope_tables(T: int, hd: int, base: float, start: int = 0, scale: float = 1.0):
    """cos and sin of angle = position x frequency, one frequency per pair of numbers. Shape (T, hd/2).
    scale < 1 is position interpolation: positions are squeezed so a longer text maps onto the trained angles."""
    freqs = base ** (-np.arange(0, hd, 2) / hd)
    ang = (np.arange(start, start + T) * scale)[:, None] * freqs[None, :]
    return np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)


def rope(x, cos, sin):
    """Rotary position embedding (RoPE): rotate each pair (x1, x2) by its position's angle. x: (..., T, hd)."""
    h = x.shape[-1] // 2
    x1, x2 = x[..., :h], x[..., h:]
    return np.concatenate([x1 * cos - x2 * sin, x1 * sin + x2 * cos], axis=-1)


def rope_backward(d, cos, sin):
    """A rotation's gradient is the rotation backwards (its transpose)."""
    h = d.shape[-1] // 2
    d1, d2 = d[..., :h], d[..., h:]
    return np.concatenate([d1 * cos + d2 * sin, -d1 * sin + d2 * cos], axis=-1)


class Attention(Layer):
    """Causal self-attention with optional RoPE and grouped-query attention (GQA)."""

    def __init__(self, cfg: ModernConfig, rng, out_std):
        super().__init__()
        self.H, self.Hkv, self.hd = cfg.n_heads, cfg.kv_heads, cfg.d_model // cfg.n_heads
        assert self.H % self.Hkv == 0, "n_heads must be a multiple of n_kv_heads"
        D, b = cfg.d_model, cfg.bias
        self.wq = Dense(D, self.H * self.hd, rng, bias=b)
        self.wk = Dense(D, self.Hkv * self.hd, rng, bias=b)
        self.wv = Dense(D, self.Hkv * self.hd, rng, bias=b)
        self.wo = Dense(self.H * self.hd, D, rng, std=out_std, bias=b)
        self.use_rope, self.base, self.scale = cfg.pos == "rope", cfg.rope_base, cfg.rope_scale
        self.window = getattr(cfg, "window", 0)     # > 0: each token sees only the last `window` tokens (sliding window, as in Mistral)

    def forward(self, x):
        B, T, _ = x.shape
        H, Hkv, hd, g = self.H, self.Hkv, self.hd, self.H // self.Hkv
        q = self.wq.forward(x).reshape(B, T, H, hd).transpose(0, 2, 1, 3)
        k = self.wk.forward(x).reshape(B, T, Hkv, hd).transpose(0, 2, 1, 3)
        v = self.wv.forward(x).reshape(B, T, Hkv, hd).transpose(0, 2, 1, 3)
        if self.use_rope:
            self.cos, self.sin = rope_tables(T, hd, self.base, scale=self.scale)
            q, k = rope(q, self.cos, self.sin), rope(k, self.cos, self.sin)
        kr, vr = np.repeat(k, g, axis=1), np.repeat(v, g, axis=1)          # GQA: head h reads K/V group h // g
        scores = q @ kr.transpose(0, 1, 3, 2) / np.sqrt(hd)
        ahead = np.triu(np.ones((T, T), dtype=bool), k=1)
        if self.window:                                                      # also hide tokens further back than the window
            ahead |= np.tril(np.ones((T, T), dtype=bool), k=-self.window)
        scores = np.where(ahead, -1e9, scores)
        w = softmax(scores, axis=-1)
        self.q, self.kr, self.vr, self.weights = q, kr, vr, w
        self.k, self.v = k, v                                                # unshared copies: what a KV cache keeps
        return self.wo.forward((w @ vr).transpose(0, 2, 1, 3).reshape(B, T, H * hd))

    def backward(self, dout):
        B, T, _ = dout.shape
        H, Hkv, hd, g = self.H, self.Hkv, self.hd, self.H // self.Hkv
        q, kr, vr, w = self.q, self.kr, self.vr, self.weights
        do = self.wo.backward(dout).reshape(B, T, H, hd).transpose(0, 2, 1, 3)
        dw = do @ vr.transpose(0, 1, 3, 2)
        dvr = w.transpose(0, 1, 3, 2) @ do
        ds = w * (dw - (dw * w).sum(axis=-1, keepdims=True)) / np.sqrt(hd)
        dq, dkr = ds @ kr, ds.transpose(0, 1, 3, 2) @ q
        dk = dkr.reshape(B, Hkv, g, T, hd).sum(axis=2)                      # shared K/V: add up its users' gradients
        dv = dvr.reshape(B, Hkv, g, T, hd).sum(axis=2)
        if self.use_rope:
            dq, dk = rope_backward(dq, self.cos, self.sin), rope_backward(dk, self.cos, self.sin)
        back = lambda layer, d, n: layer.backward(d.transpose(0, 2, 1, 3).reshape(B, T, n * hd))   # noqa: E731
        return back(self.wq, dq, H) + back(self.wk, dk, Hkv) + back(self.wv, dv, Hkv)


class GeluMLP(Layer):
    def __init__(self, cfg, rng, out_std):
        super().__init__()
        self.up, self.act = Dense(cfg.d_model, cfg.d_ff, rng, bias=cfg.bias), GELU()
        self.down = Dense(cfg.d_ff, cfg.d_model, rng, std=out_std, bias=cfg.bias)

    def forward(self, x):
        return self.down.forward(self.act.forward(self.up.forward(x)))

    def backward(self, d):
        return self.up.backward(self.act.backward(self.down.backward(d)))


class SwiGLU(Layer):
    """down( silu(x W_gate) * (x W_up) ). One branch decides how much of the other gets through."""

    def __init__(self, cfg, rng, out_std):
        super().__init__()
        self.gate = Dense(cfg.d_model, cfg.d_ff, rng, bias=cfg.bias)
        self.up = Dense(cfg.d_model, cfg.d_ff, rng, bias=cfg.bias)
        self.down = Dense(cfg.d_ff, cfg.d_model, rng, std=out_std, bias=cfg.bias)

    def forward(self, x):
        self.a = self.gate.forward(x)
        self.s = 1.0 / (1.0 + np.exp(-self.a))
        self.silu, self.u = self.a * self.s, self.up.forward(x)
        return self.down.forward(self.silu * self.u)

    def backward(self, d):
        dh = self.down.backward(d)
        da = dh * self.u * self.s * (1 + self.a * (1 - self.s))          # d silu(a) / da
        return self.gate.backward(da) + self.up.backward(dh * self.silu)


class Embed(Layer):
    def __init__(self, cfg, rng):
        super().__init__()
        self.params["tok"] = (rng.standard_normal((cfg.vocab_size, cfg.d_model)) * 0.02).astype(np.float32)
        if cfg.pos == "learned":
            self.params["pos"] = (rng.standard_normal((cfg.context_length, cfg.d_model)) * 0.02).astype(np.float32)

    def forward(self, ids):
        self.ids = ids
        x = self.params["tok"][ids]
        return x + self.params["pos"][:ids.shape[1]] if "pos" in self.params else x

    def backward(self, d):
        dtok = np.zeros_like(self.params["tok"])
        np.add.at(dtok, self.ids.reshape(-1), d.reshape(-1, d.shape[-1]))
        self.grads["tok"] = dtok
        if "pos" in self.params:
            dpos = np.zeros_like(self.params["pos"])
            dpos[:self.ids.shape[1]] = d.sum(axis=0)
            self.grads["pos"] = dpos


class MoE(Layer):
    """Mixture of experts (advanced 6): n_experts SwiGLU MLPs and a router. Each token goes to its top_k experts,
    weighted by a softmax over their router scores; the other experts are skipped entirely. More parameters, the
    same work per token. A small load-balancing loss (Switch Transformer, Fedus et al. 2021) keeps the router from
    sending everything to one expert:  aux = coef x n_experts x sum_e (share of tokens sent to e) x (mean router probability of e)."""

    def __init__(self, cfg, rng, out_std):
        super().__init__()
        self.E, self.k, self.coef = cfg.n_experts, cfg.top_k, cfg.aux_coef
        # With one expert per token, a softmax over just the chosen score is always 1: the router would get no signal from
        # the loss at all (we found this by measuring, see advanced 6). Switch Transformer weights the one expert by its
        # router probability instead; Mixtral renormalises over its 2 chosen experts.
        self.switch = cfg.top_k == 1 and cfg.moe_gate == "auto"
        self.router = Dense(cfg.d_model, self.E, rng, bias=False)
        self.experts = [SwiGLU(cfg, rng, out_std) for _ in range(self.E)]

    def forward(self, x):
        shp = x.shape
        x2 = x.reshape(-1, shp[-1]); N = len(x2)
        logits = self.router.forward(x2)                                     # (N, E): how well each expert fits
        p = softmax(logits, axis=-1)
        top = np.argsort(-logits, axis=-1)[:, :self.k]                       # the chosen experts, per token
        w = (np.take_along_axis(p, top, axis=-1) if self.switch                # its router probability (Switch)
             else softmax(np.take_along_axis(logits, top, axis=-1), axis=-1))  # or weights over the chosen, adding up to 1
        out = np.zeros_like(x2)
        self.routes = []
        for e, expert in enumerate(self.experts):
            rows, slot = np.nonzero(top == e)
            if len(rows):
                y = expert.forward(x2[rows])                                 # only this expert's tokens
                out[rows] += w[rows, slot][:, None] * y
            self.routes.append((rows, slot, y if len(rows) else None))       # each expert remembers its own inputs
        self.share = np.bincount(top[:, 0], minlength=self.E) / N           # where each token's first choice went
        self.p, self.top, self.w, self.N = p, top, w, N
        self.aux = float(self.coef * self.E * (self.share * p.mean(axis=0)).sum())
        self.shp = shp
        return out.reshape(shp)

    def backward(self, d):
        d2 = d.reshape(-1, d.shape[-1])
        dx = np.zeros_like(d2)
        dw = np.zeros_like(self.w)
        for expert, (rows, slot, y) in zip(self.experts, self.routes):
            if not len(rows):
                for layer in (expert.gate, expert.up, expert.down):          # an idle expert gets zero gradient
                    for k, v in layer.params.items():
                        layer.grads[k] = np.zeros_like(v)
                continue
            dx[rows] += expert.backward(self.w[rows, slot][:, None] * d2[rows])
            dw[rows, slot] = (d2[rows] * y).sum(axis=-1)
        dlogits = np.zeros((self.N, self.E), dtype=d2.dtype)
        if self.switch:                                                       # w = p[e]: back through the full softmax
            dp = np.zeros_like(dlogits)
            np.put_along_axis(dp, self.top, dw, axis=-1)
            dlogits += self.p * (dp - (dp * self.p).sum(axis=-1, keepdims=True))
        else:
            dsel = self.w * (dw - (dw * self.w).sum(axis=-1, keepdims=True))  # softmax over the chosen scores
            np.put_along_axis(dlogits, self.top, dsel, axis=-1)
        g = self.coef * self.E * self.share / self.N                          # load-balancing loss, through the probabilities
        dlogits += self.p * (g - (self.p * g).sum(axis=-1, keepdims=True))
        dx += self.router.backward(dlogits)
        return dx.reshape(self.shp)


class ModernBlock(Layer):
    def __init__(self, cfg, rng):
        super().__init__()
        out_std = 0.02 / np.sqrt(2 * cfg.n_layers)
        Norm = RMSNorm if cfg.norm == "rms" else LayerNorm
        self.n1, self.attn, self.n2 = Norm(cfg.d_model), Attention(cfg, rng, out_std), Norm(cfg.d_model)
        self.mlp = {"swiglu": SwiGLU, "gelu": GeluMLP, "moe": MoE}[cfg.mlp](cfg, rng, out_std)

    def forward(self, x):
        x = x + self.attn.forward(self.n1.forward(x))
        return x + self.mlp.forward(self.n2.forward(x))

    def backward(self, d):
        d = d + self.n2.backward(self.mlp.backward(d))
        return d + self.n1.backward(self.attn.backward(d))


class ModernGPT:
    """The same interface as transformer.GPT (forward, backward, parameters, save, load), any mix of the parts."""

    def __init__(self, cfg: ModernConfig):
        self.cfg = cfg
        rng = np.random.default_rng(cfg.seed)
        self.embed = Embed(cfg, rng)
        self.blocks = [ModernBlock(cfg, rng) for _ in range(cfg.n_layers)]
        self.norm_f = (RMSNorm if cfg.norm == "rms" else LayerNorm)(cfg.d_model)

    def forward(self, ids, capture: bool = False):
        assert ids.shape[1] <= self.cfg.context_length or self.cfg.pos == "rope", "learned positions stop at context_length"
        x = self.embed.forward(ids)
        for b in self.blocks:
            x = b.forward(x)
        self.aux_loss = sum(getattr(b.mlp, "aux", 0.0) for b in self.blocks)  # mixture of experts: load-balancing loss
        self.h = self.norm_f.forward(x)
        return self.h @ self.embed.params["tok"].T                        # tied output layer, as in our GPT

    def backward(self, dlogits):
        W = self.embed.params["tok"]
        dW = dlogits.reshape(-1, W.shape[0]).T @ self.h.reshape(-1, W.shape[1])
        d = self.norm_f.backward(dlogits @ W)
        for b in reversed(self.blocks):
            d = b.backward(d)
        self.embed.backward(d)
        self.embed.grads["tok"] += dW

    def _named_layers(self):
        yield "embed", self.embed
        for i, b in enumerate(self.blocks):
            yield f"block{i}.n1", b.n1
            for n in ("wq", "wk", "wv", "wo"):
                yield f"block{i}.attn.{n}", getattr(b.attn, n)
            yield f"block{i}.n2", b.n2
            for n in ("gate", "up", "down", "router"):
                if hasattr(b.mlp, n):
                    yield f"block{i}.mlp.{n}", getattr(b.mlp, n)
            for j, ex in enumerate(getattr(b.mlp, "experts", [])):
                for n in ("gate", "up", "down"):
                    yield f"block{i}.mlp.e{j}.{n}", getattr(ex, n)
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

    def save(self, path):
        np.savez_compressed(path, __config__=json.dumps(self.cfg.to_dict()), **self.parameters())

    @classmethod
    def load(cls, path):
        data = np.load(path, allow_pickle=False)
        m = cls(ModernConfig(**json.loads(str(data["__config__"]))))
        m.set_parameters({k: data[k] for k in data.files if k != "__config__"})
        return m

    @classmethod
    def from_gpt(cls, gpt) -> "ModernGPT":
        """A GPT-2-flags ModernGPT holding exactly the weights of a transformer.GPT (to prove they compute the same)."""
        m = cls(ModernConfig(**gpt.cfg.to_dict(), **GPT2_FLAGS))
        p, D, new = gpt.parameters(), gpt.cfg.d_model, {}
        new["embed.tok"], new["embed.pos"] = p["embed.tok"], p["embed.pos"]
        for i in range(gpt.cfg.n_layers):
            W, b = p[f"block{i}.attn.qkv.W"], p[f"block{i}.attn.qkv.b"]
            for j, n in enumerate(("wq", "wk", "wv")):
                new[f"block{i}.attn.{n}.W"], new[f"block{i}.attn.{n}.b"] = W[:, j * D:(j + 1) * D], b[j * D:(j + 1) * D]
            new[f"block{i}.attn.wo.W"], new[f"block{i}.attn.wo.b"] = p[f"block{i}.attn.proj.W"], p[f"block{i}.attn.proj.b"]
            for a, c in (("n1", "ln1"), ("n2", "ln2")):
                new[f"block{i}.{a}.g"], new[f"block{i}.{a}.b"] = p[f"block{i}.{c}.g"], p[f"block{i}.{c}.b"]
            for n in ("up", "down"):
                new[f"block{i}.mlp.{n}.W"], new[f"block{i}.mlp.{n}.b"] = p[f"block{i}.mlp.{n}.W"], p[f"block{i}.mlp.{n}.b"]
        new["norm_f.g"], new["norm_f.b"] = p["ln_f.g"], p["ln_f.b"]
        m.set_parameters(new)
        return m


# ---------------------------------------------------------------------------- the ladder, measured
BASE = dict(vocab_size=768, context_length=64, d_model=64, n_heads=4, n_layers=2)
LADDER = [  # each rung changes ONE thing from the one above; d_ff is adjusted so every rung has 153,344 +- 0.2% parameters
    ("GPT-2 block (stages 1-10)", dict(GPT2_FLAGS, d_ff=256)),
    ("+ RMSNorm", dict(GPT2_FLAGS, norm="rms", d_ff=257)),
    ("+ no biases", dict(GPT2_FLAGS, norm="rms", bias=False, d_ff=262)),
    ("+ RoPE", dict(norm="rms", pos="rope", mlp="gelu", bias=False, d_ff=278)),
    ("+ SwiGLU", dict(norm="rms", pos="rope", mlp="swiglu", bias=False, d_ff=185)),
    ("+ GQA, 2 K/V groups (LLaMA-style)", dict(norm="rms", pos="rope", mlp="swiglu", bias=False, n_kv_heads=2, d_ff=206)),
]
OUT = paths.ARTIFACTS / "modern_ladder.json"
OUT_BOOKS = paths.ARTIFACTS / "modern_ladder_books.json"       # one file per seed list, so runs can go in parallel


def main() -> None:
    from .scaling import load_data, load_prose_data, train_lm
    ap = argparse.ArgumentParser(description="Advanced 2: GPT-2 block -> LLaMA-style block, one change at a time.")
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1])
    ap.add_argument("--corpus", choices=["weather", "books"], default="weather")
    a = ap.parse_args()
    _, train, val = load_data() if a.corpus == "weather" else load_prose_data("books")
    out = OUT if a.corpus == "weather" else OUT_BOOKS.with_name(f"modern_ladder_books_seeds{'-'.join(map(str, a.seeds))}.json")
    res = json.loads(out.read_text()) if out.exists() else {"rungs": []}
    done = {(r["name"], r["seed"]) for r in res["rungs"]}
    for seed in a.seeds:
        for name, flags in LADDER:
            if (name, seed) in done:
                continue
            cfg = ModernConfig(**BASE, **flags, seed=1337 + seed)
            model = ModernGPT(cfg)
            print(f"\n{name}  (seed {seed}): {model.num_parameters():,} parameters")
            log = train_lm(model, train, val, lr=3e-3, seed=seed, label=name[:8])
            res["rungs"].append({"name": name, "seed": seed, "params": model.num_parameters(), "flags": flags,
                                 "best_val": log["best_val"], "best_step": log["best_step"], "seconds": log["seconds"],
                                 "val_steps": log["val_steps"], "val_loss": log["val_loss"]})
            out.write_text(json.dumps(res, indent=1))
            if seed == a.seeds[0] and name == LADDER[-1][0] and a.corpus == "weather":
                model.save(paths.ARTIFACTS / "scaling" / "modern.npz")
    print(f"\n{'rung':<38}{'parameters':>12}{'best held-out loss (mean of seeds)':>38}")
    for name, _ in LADDER:
        rs = [r for r in res["rungs"] if r["name"] == name]
        if rs:
            print(f"{name:<38}{rs[0]['params']:>12,}{np.mean([r['best_val'] for r in rs]):>38.3f}")


if __name__ == "__main__":
    main()
