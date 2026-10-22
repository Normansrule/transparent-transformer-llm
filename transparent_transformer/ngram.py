"""
A BASELINE FROM 1948: THE N-GRAM LANGUAGE MODEL
===============================================
Run:  python -m transparent_transformer.ngram          (a few seconds)

Before neural networks, a language model was a table of counts (Shannon 1948; AIMA chapter 23; Jurafsky and
Martin chapter 3). To predict the next token, look at the last n-1 tokens and ask: in the training text, what
came after them, and how often?

    P(next | last n-1 tokens)  =  count(last n-1 tokens, next) / count(last n-1 tokens)

Unseen contexts get probability zero, which makes the loss infinite, so the estimates are SMOOTHED: mix every
order from 0 (uniform) to n-1 tokens of context, with weights chosen on held-out text (linear interpolation).

Same tokenizer, same training text, same validation text and same loss as stage 6, so the numbers compare
directly with the transformer's. The comparison answers a fair question: what does attention buy over counting?
  - The table only sees n-1 tokens back; the transformer sees 64.
  - The table cannot share anything between contexts it has not seen; the transformer's embeddings can.
"""
from __future__ import annotations

import itertools
import json
from collections import Counter, defaultdict

import numpy as np

from . import paths
from .loss import cross_entropy
from .tokenizer import BPETokenizer
from .transformer import GPT


class NGram:
    def __init__(self, n: int, vocab_size: int):
        self.n, self.V = n, vocab_size
        self.counts = [defaultdict(Counter) for _ in range(n)]          # counts[k][context of k tokens][next]
        self.lambdas, self._totals = np.full(n + 1, 1 / (n + 1)), {}

    def fit(self, ids) -> "NGram":
        ids, self._totals = list(map(int, ids)), {}
        for i, t in enumerate(ids):
            for k in range(self.n):
                if i - k >= 0:
                    self.counts[k][tuple(ids[i - k:i])][t] += 1
        return self

    def probs_by_order(self, context: tuple, t: int) -> tuple[np.ndarray, np.ndarray]:
        """[uniform, P with 0 tokens of context, P with 1, ..., P with n-1], and which of those contexts were ever seen.
        An order whose context never occurred has no estimate; its weight is shared out among the others."""
        out, seen = [1 / self.V], [True]
        for k in range(self.n):
            ctx = context[len(context) - k:] if k else ()
            c = self.counts[k].get(ctx) if len(ctx) == k else None
            out.append(c[t] / self.total(k, ctx) if c else 0.0)
            seen.append(bool(c))
        return np.array(out), np.array(seen, dtype=float)

    def prob(self, context: tuple, t: int) -> float:
        p, seen = self.probs_by_order(context, t)
        return float((p * seen) @ self.lambdas / (seen @ self.lambdas))

    def total(self, k: int, ctx: tuple) -> int:
        key = (k, ctx)
        if key not in self._totals:
            self._totals[key] = sum(self.counts[k][ctx].values())
        return self._totals[key]

    def table(self, ids):
        ids = list(map(int, ids))
        rows = [self.probs_by_order(tuple(ids[max(0, i - self.n + 1):i]), t) for i, t in enumerate(ids)]
        return np.array([r[0] for r in rows]), np.array([r[1] for r in rows])

    def tune(self, ids) -> "NGram":
        """Pick the mixing weights that give held-out text the lowest loss (a small grid search)."""
        P, S = self.table(ids)
        best = (np.inf, None)
        steps = [0.02, 0.1, 0.3, 0.6, 1.0]
        for w in itertools.product(steps, repeat=self.n):
            lam = np.array([0.01, *w]); lam /= lam.sum()
            ce = -np.log((P * S) @ lam / (S @ lam)).mean()
            if ce < best[0]:
                best = (ce, lam)
        self.lambdas = best[1]
        return self

    def loss(self, ids) -> float:
        """Average -log P(token), in nats: the same number as the transformer's validation loss."""
        P, S = self.table(ids)
        return float(-np.log((P * S) @ self.lambdas / (S @ self.lambdas)).mean())

    def n_numbers(self) -> int:
        return sum(len(c) for k in range(self.n) for c in self.counts[k].values())

    def sample(self, ids, n_new: int, seed: int = 0) -> list[int]:
        rng, ids = np.random.default_rng(seed), list(ids)
        for _ in range(n_new):
            ctx = tuple(ids[max(0, len(ids) - self.n + 1):])
            p = np.array([self.prob(ctx, t) for t in range(self.V)])
            ids.append(int(rng.choice(self.V, p=p / p.sum())))
        return ids


def transformer_loss(model: GPT, ids: np.ndarray) -> float:
    """The transformer's loss on the same tokens, in 64-token windows (every token predicted once)."""
    T, total, n = model.cfg.context_length, 0.0, 0
    for s in range(0, len(ids) - 1, T):
        x, y = ids[s:s + T], ids[s + 1:s + T + 1]
        x = x[:len(y)]
        loss, _ = cross_entropy(model.forward(x[None]), y[None])
        total, n = total + loss * len(y), n + len(y)
    return total / n


def main() -> None:
    tok = BPETokenizer.load(paths.TOKENIZER)
    data = np.array(tok.encode((paths.DATA / "pretrain.txt").read_text()), dtype=np.int64)
    split = int(len(data) * 0.95)                                      # exactly stage 6's split
    train, val = data[:split], data[split:]
    dev = int(len(train) * 0.97)                                       # a slice of the training text to tune the mix
    model = GPT.load(paths.BASE_MODEL)
    V = model.cfg.vocab_size
    tf = transformer_loss(model, val)
    print(f"validation text: {len(val):,} tokens.  Uniform guessing: ln({V}) = {np.log(V):.2f}\n")
    log = {"uniform": float(np.log(V)), "transformer": tf, "transformer_params": model.num_parameters(), "ngram": []}
    prompt = tok.encode("The climate of Oslo")
    for n in (1, 2, 3, 4, 5):
        g = NGram(n, V).fit(train[:dev]).tune(train[dev:])
        g.fit(train[dev:])                                             # then count the tuning slice too
        row = {"n": n, "loss": g.loss(val), "numbers": g.n_numbers(), "lambdas": [round(float(x), 3) for x in g.lambdas],
               "sample": tok.decode(g.sample(prompt, 24)) if n in (2, 4) else None}
        log["ngram"].append(row)
        print(f"{n}-gram ({n - 1} tokens of context): loss {row['loss']:.3f}   table holds {row['numbers']:>7,} counts")
    print(f"transformer (64 tokens of context): loss {tf:.3f}   {log['transformer_params']:,} parameters")
    for r in log["ngram"]:
        if r["sample"]:
            print(f"\n{r['n']}-gram writes: {r['sample']!r}")
    (paths.ARTIFACTS / "ngram_log.json").write_text(json.dumps(log, indent=1))
    print("\nwrote artifacts/ngram_log.json")




def on_books(orders=(2, 3, 4, 5)) -> dict:
    """The same counting models on the eight novels (advanced 8), scored on the same held-out paragraphs."""
    from .scaling import load_prose_data
    tok, train, val = load_prose_data("books")
    dev = int(len(train) * 0.98)
    out = {}
    for n in orders:
        g = NGram(n, 768).fit(train[:dev]).tune(train[dev:])
        g.fit(train[dev:])
        out[n] = {"loss": g.loss(val), "numbers": g.n_numbers()}
        print(f"{n}-gram on the novels: held-out loss {out[n]['loss']:.3f}, {out[n]['numbers']:,} counts")
    (paths.ARTIFACTS / "ngram_books.json").write_text(json.dumps(out))
    return out


if __name__ == "__main__":
    import sys
    on_books() if "--books" in sys.argv else main()
