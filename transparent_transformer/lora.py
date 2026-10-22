"""
LoRA (Low-Rank Adaptation, Hu and others, 2021): fine-tune a model by learning a SMALL change to each weight matrix.

Full fine-tuning changes every weight. LoRA freezes the trained weights W0 and learns two thin matrices per layer:

    W = W0 + scale * A @ B        A: (inputs x r),  B: (r x outputs),  r much smaller than both (here 8)

A starts random and B starts at zero, so at step 0 the model is exactly the base model. Only A and B learn. For the
flagship's 42 matrices that is 227 thousand numbers instead of 4.7 million: the change can ship as a small add-on file
next to the base weights, and one base model can carry many add-ons (one per task).

The gradient, by the chain rule (stage 7): the model already computes dL/dW for every matrix. Since W = W0 + s A B,

    dL/dA = s * dL/dW @ B.T          dL/dB = s * A.T @ dL/dW

So this file needs no new backward pass. (Real LoRA libraries never form the full dL/dW, to save memory; the
numbers are the same.) tests/test_lora.py checks both formulas against finite differences.

New tokens: the chat format uses three tokens the base model never saw (<|user|>, <|assistant|>, <|end|>). Their
embedding rows are random, so they are trained in full too: 3 x 256 more numbers.
"""
from __future__ import annotations

import numpy as np


class LoRA:
    def __init__(self, model, rank: int = 8, scale: float = 1.0, train_rows=(), seed: int = 0):
        rng = np.random.default_rng(seed)
        self.model, self.rank, self.scale, self.rows = model, rank, scale, list(train_rows)
        self.W = {k: v for k, v in model.parameters().items() if v.ndim == 2 and k != "embed.tok"}
        self.W0 = {k: v.copy() for k, v in self.W.items()}
        self.params = {}
        for k, w in self.W.items():
            self.params[k + ".A"] = rng.normal(0, 1 / np.sqrt(w.shape[0]), (w.shape[0], rank))
            self.params[k + ".B"] = np.zeros((rank, w.shape[1]))
        if self.rows:
            self.params["embed.rows"] = model.parameters()["embed.tok"][self.rows].copy()

    def num_parameters(self) -> int:
        return sum(p.size for p in self.params.values())

    def gradients(self) -> dict:
        """Turn the model's full gradients (after model.backward) into gradients for A, B and the new rows."""
        g, out = self.model.gradients(), {}
        for k in self.W:
            gw, A, B = g[k], self.params[k + ".A"], self.params[k + ".B"]
            out[k + ".A"] = self.scale * gw @ B.T
            out[k + ".B"] = self.scale * A.T @ gw
        if self.rows:
            out["embed.rows"] = g["embed.tok"][self.rows]
        return out

    def apply(self) -> None:
        """Write W0 + scale * A @ B into the model's own arrays (in place), and the trained rows."""
        for k, w in self.W.items():
            w[...] = self.W0[k] + self.scale * self.params[k + ".A"] @ self.params[k + ".B"]
        if self.rows:
            self.model.parameters()["embed.tok"][self.rows] = self.params["embed.rows"]

    def delta(self, k: str) -> np.ndarray:
        return self.scale * self.params[k + ".A"] @ self.params[k + ".B"]

    def save(self, path) -> None:
        np.savez_compressed(path, __rank__=self.rank, __scale__=self.scale, __rows__=np.array(self.rows), **self.params)

    @classmethod
    def load_into(cls, model, path) -> "LoRA":
        d = np.load(path)
        lo = cls(model, rank=int(d["__rank__"]), scale=float(d["__scale__"]), train_rows=[int(r) for r in d["__rows__"]])
        for k in lo.params:
            lo.params[k] = d[k].astype(np.float64)
        lo.apply()
        return lo
