"""
ADVANCED 7 - LONG CONTEXT: READING PAST THE TRAINING WINDOW
===========================================================
Run:  python -m transparent_transformer.long_context      (about 15 minutes)

A model trained on 64-token windows is asked to read 256 tokens. With GPT-2's learned position table it cannot even
try: there is no vector for position 64. With rotary positions (RoPE, advanced 2) every position has an angle, so it
can try, but it has never seen the angles beyond 63. Two fixes, as used for real long-context models:

    position interpolation (Chen et al., 2023)   squeeze positions by 64/256, so 256 tokens use the angles of 0..63
    a short fine-tune at the new length          a few hundred steps on 256-token windows

Measured here: the loss at every position 0..255, on held-out paragraphs of eight public-domain novels.
"""
from __future__ import annotations

import json

import numpy as np

from . import paths
from .loss import log_softmax
from .modern import BASE, ModernConfig, ModernGPT
from .scaling import load_prose_data, train_lm

LLAMA = dict(norm="rms", pos="rope", mlp="swiglu", bias=False, n_kv_heads=2, d_ff=206)
SAVED = paths.ARTIFACTS / "scaling" / "llama_books.npz"
OUT = paths.ARTIFACTS / "long_context.json"
L = 256


def loss_by_position(model: ModernGPT, ids: np.ndarray, length: int) -> np.ndarray:
    """Average loss at each position of `length`-token windows, over every window of `ids`."""
    rows = []
    for s in range(0, len(ids) - length - 1, length):
        x, y = ids[s:s + length], ids[s + 1:s + length + 1]
        lp = log_softmax(model.forward(x[None]))[0]
        rows.append(-lp[np.arange(length), y])
    return np.mean(rows, axis=0)


def with_length(model: ModernGPT, length: int, scale: float) -> ModernGPT:
    """The same weights, read with a different window and position scale (RoPE has no table to resize)."""
    m = ModernGPT(ModernConfig(**{**model.cfg.to_dict(), "context_length": length, "rope_scale": scale}))
    m.set_parameters({k: v.copy() for k, v in model.parameters().items()})
    return m


def main() -> None:
    tok, train, val = load_prose_data("books")
    if SAVED.exists():
        base = ModernGPT.load(SAVED)
    else:                                                     # the LLaMA-style lesson model of advanced 2, seed 0
        base = ModernGPT(ModernConfig(**BASE, **LLAMA, seed=1337))
        train_lm(base, train, val, lr=3e-3, seed=0, label="64-token")
        base.save(SAVED)
    res = {"length": L, "trained": base.cfg.context_length, "curves": {}}
    curve = lambda m: [round(float(v), 4) for v in loss_by_position(m, val, L)]          # noqa: E731
    res["curves"]["RoPE, as trained"] = curve(with_length(base, L, 1.0))
    res["curves"]["position interpolation"] = curve(with_length(base, L, base.cfg.context_length / L))
    for name, scale in [("RoPE + 200 steps at 256", 1.0), ("interpolation + 200 steps at 256", base.cfg.context_length / L)]:
        m = with_length(base, L, scale)
        train_lm(m, train, train[:2 * L + 1], steps=200, batch=4, lr=1e-3, eval_every=200, patience=99, label=name[:8],
                 verbose=False, keep_best=False)                    # a short fine-tune; the held-out text is never used
        res["curves"][name] = curve(m)
    band = lambda c, a, b: float(np.mean(c[a:b]))                                        # noqa: E731
    print(f"{'':<36}{'positions 0-63':>16}{'64-127':>10}{'128-255':>10}")
    for name, c in res["curves"].items():
        res.setdefault("bands", {})[name] = [band(c, 0, 64), band(c, 64, 128), band(c, 128, 256)]
        print(f"{name:<36}{band(c, 0, 64):>16.3f}{band(c, 64, 128):>10.3f}{band(c, 128, 256):>10.3f}")
    OUT.write_text(json.dumps(res))
    print("\nwrote artifacts/long_context.json")


if __name__ == "__main__":
    main()
