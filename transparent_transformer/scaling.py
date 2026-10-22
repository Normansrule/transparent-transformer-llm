"""
ADVANCED 1 - SCALE: WHAT DO MORE PARAMETERS BUY?
================================================
Run:  python -m transparent_transformer.scaling                  (weather text: six sizes, about an hour; resumable)
      python data/get_books.py && python -m transparent_transformer.scaling --corpus books   (40x more text, a few hours)
      python -m transparent_transformer.scaling --only nano       (one size, minutes)

The same data, the same tokenizer, the same recipe; only the size changes, from 39 thousand to 2.8 million
parameters. Each run trains for up to 3,000 steps, stops early when the held-out loss has not improved for 300 steps, and keeps its best checkpoint, so every
size gets its fairest score. The result is this repository's own small "scaling law" plot, and its catch:

    loss falls as parameters grow ... until the DATA runs out.

Our training text is about 45 thousand tokens. The Chinchilla rule of thumb (Hoffmann et al., 2022) says a
compute-optimal model sees about 20 training tokens per parameter; ours see far fewer, so the bigger models
memorise instead of generalise. Frontier models are big AND fed trillions of tokens.

A second corpus, --corpus books, is eight public-domain novels: about 1.8 million training tokens, 40 times the
weather text and far more varied. There the bigger models have something to learn. More data lets more parameters
pay off: Chinchilla in miniature.

Also here: train_lm(), the training loop with early stopping that advanced/02 (the modern block) reuses.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from . import paths
from .config import Config
from .loss import cross_entropy
from .optimizer import AdamW, clip_gradients, cosine_schedule
from .tokenizer import BPETokenizer
from .transformer import GPT

# name: (d_model, n_layers, n_heads, peak learning rate). d_ff = 4 x d_model, as in GPT-2 and GPT-3.
SIZES = {
    "nano":   (32, 1, 2, 3e-3),
    "micro":  (48, 2, 4, 3e-3),
    "lesson": (64, 2, 4, 3e-3),
    "small":  (96, 3, 4, 2e-3),
    "medium": (128, 4, 4, 1.5e-3),
    "large":  (192, 6, 6, 1e-3),
}
OUT = paths.ARTIFACTS / "scaling.json"
PROMPT = {"books": "It was a"}
BOOKS_OUT = paths.ARTIFACTS / "scaling_books.json"
BOOKS_TOKENIZER = paths.ARTIFACTS / "scaling" / "books_tokenizer.json"


def config_for(name: str, vocab_size: int = 768) -> Config:
    d, L, H, _ = SIZES[name]
    return Config(vocab_size=vocab_size, context_length=64, d_model=d, n_heads=H, n_layers=L, d_ff=4 * d)


def load_data():
    """Stage 6's tokens and its exact 95% / 5% split."""
    tok = BPETokenizer.load(paths.TOKENIZER)
    data = np.array(tok.encode((paths.DATA / "pretrain.txt").read_text()), dtype=np.int64)
    split = int(len(data) * 0.95)
    return tok, data[:split], data[split:]


def books_corpus() -> str:
    """The third corpus: eight public-domain novels (Austen, Carroll, Chesterton, Melville), one paragraph per line.
    Download them first with  python data/get_books.py  (about 4.6 MB; not stored in the repository)."""
    folder = paths.ROOT / "data_books"
    files = sorted(folder.glob("*.txt"))
    if not files:
        raise SystemExit("no books yet: run  python data/get_books.py")
    paras = []
    for f in files:
        for p in f.read_text(errors="ignore").split("\n\n"):
            p = " ".join(p.split())
            if len(p.split()) >= 4:
                paras.append(p)
    return "\n".join(paras) + "\n"


def library_tokens():
    """The 26 extra novels (python data/get_library.py), in the novels' tokenizer: (training tokens, held-out tokens).
    Split by paragraph like the books: 1% held out (at most 20,000 tokens). Cached, since encoding 28 MB takes minutes."""
    folder = paths.ROOT / "data_library"
    files = sorted(folder.glob("*.txt"))
    if not files:
        raise SystemExit("no library yet: run  python data/get_library.py")
    import hashlib
    key = hashlib.sha256("".join(f"{f.name}:{f.stat().st_size}" for f in files).encode()).hexdigest()[:12]
    cache = paths.ARTIFACTS / "scaling" / f"library_tokens_{key}.npz"
    if cache.exists():
        d = np.load(cache)
        return d["train"], d["val"]
    tok, _, _ = load_prose_data("books")
    paras = [" ".join(p.split()) for f in files for p in f.read_text(errors="ignore").split("\n\n")]
    paras = [p for p in paras if len(p.split()) >= 4]
    np.random.default_rng(0).shuffle(paras)
    cut = int(len(paras) * 0.99)
    enc = lambda ps: np.array(tok.encode("\n".join(ps) + "\n"), dtype=np.int64)       # noqa: E731
    train, val = enc(paras[:cut]), enc(paras[cut:])[:20_000]
    cache.parent.mkdir(exist_ok=True)
    np.savez_compressed(cache, train=train, val=val)
    return train, val


def load_prose_data(corpus: str = "books"):
    """The books, their own 768-token tokenizer, and a split by PARAGRAPH (shuffled once), so the held-out text is new
    paragraphs, not a copy of training ones: 1% held out (at most 20,000 tokens).
    corpus="library": the same tokenizer and the SAME held-out text, but training adds 26 more novels (advanced 9)."""
    if corpus == "library":
        tok, train, val = load_prose_data("books")
        lib_train, _ = library_tokens()
        return tok, np.concatenate([train, lib_train]), val
    text = books_corpus()
    tok_path = BOOKS_TOKENIZER
    if tok_path.exists():
        tok = BPETokenizer.load(tok_path)
    else:
        tok = BPETokenizer(); tok.train(text, 768)
        tok_path.parent.mkdir(exist_ok=True); tok.save(tok_path)
    paras = text.splitlines()
    np.random.default_rng(0).shuffle(paras)
    cut = int(len(paras) * 0.99)
    enc = lambda ps: np.array(tok.encode("\n".join(ps) + "\n"), dtype=np.int64)       # noqa: E731
    return tok, enc(paras[:cut]), enc(paras[cut:])[:20_000]


def full_loss(model, ids: np.ndarray) -> float:
    """Average loss over EVERY token of `ids`, each predicted once, in context-sized windows. Deterministic, so
    two models are always compared on exactly the same predictions."""
    T, total, n = model.cfg.context_length, 0.0, 0
    for s in range(0, len(ids) - 1, T):
        x, y = ids[s:s + T], ids[s + 1:s + T + 1]
        loss, _ = cross_entropy(model.forward(x[:len(y)][None]), y[None])
        total, n = total + loss * len(y), n + len(y)
    return total / n


def train_lm(model, train: np.ndarray, val: np.ndarray, steps: int = 3000, batch: int = 16, lr: float = 3e-3,
             eval_every: int = 50, patience: int = 6, seed: int = 0, verbose: bool = True, label: str = "",
             keep_best: bool = True) -> dict:
    """Stage 6's loop (AdamW, clipping, warmup + cosine) plus early stopping on the held-out loss.
    The model ends holding its BEST weights, not its last ones."""
    opt, rng, T = AdamW(model.parameters(), lr=lr), np.random.default_rng(seed), model.cfg.context_length
    log = {"steps": [], "train_loss": [], "val_steps": [], "val_loss": [], "best_val": np.inf, "best_step": 0}
    best, bad, t0 = None, 0, time.time()
    for step in range(steps + 1):
        if step % eval_every == 0 or step == steps:
            v = full_loss(model, val)
            log["val_steps"].append(step); log["val_loss"].append(v)
            if v < log["best_val"]:
                log["best_val"], log["best_step"], bad = v, step, 0
                best = {k: p.copy() for k, p in model.parameters().items()}
            else:
                bad += 1
            if verbose:
                tl = np.mean(log["train_loss"][-eval_every:]) if log["train_loss"] else float("nan")
                print(f"  {label:>8} step {step:>5} | train {tl:.3f} | held-out {v:.3f} | best {log['best_val']:.3f} "
                      f"@ {log['best_step']} | {time.time() - t0:5.0f}s")
            if bad >= patience:
                break
        if step == steps:
            break
        starts = rng.integers(0, len(train) - T - 1, size=batch)
        x = np.stack([train[s:s + T] for s in starts]); y = np.stack([train[s + 1:s + T + 1] for s in starts])
        loss, dlogits = cross_entropy(model.forward(x), y)
        model.backward(dlogits)
        grads = model.gradients()
        clip_gradients(grads, 1.0)
        opt.step(grads, lr=cosine_schedule(step, steps, lr))
        log["steps"].append(step); log["train_loss"].append(float(loss))
    if keep_best:
        model.set_parameters(best)
    log["seconds"] = round(time.time() - t0, 1)
    log["stopped_at"] = log["val_steps"][-1]
    log["train_loss_at_best"] = full_loss(model, train[:len(val) * 4])   # same measure as held-out, on training text
    return log


def run(names, verbose: bool = True, corpus: str = "weather") -> dict:
    tok, train, val = load_data() if corpus == "weather" else load_prose_data(corpus)
    out = {"weather": OUT, "books": BOOKS_OUT}[corpus]
    res = json.loads(out.read_text()) if out.exists() else {"train_tokens": int(len(train)), "val_tokens": int(len(val)), "runs": {}}
    for name in names:
        if name in res["runs"]:
            print(f"{name}: already measured (delete it from {out.name} to redo)")
            continue
        cfg = config_for(name, tok.vocab_size)
        model = GPT(cfg)
        n = model.num_parameters()
        print(f"\n{name}: {n:,} parameters ({cfg.n_layers} blocks, d_model {cfg.d_model}, {cfg.n_heads} heads), "
              f"{len(train) / n:.2f} training tokens per parameter")
        every = 100 if corpus == "books" else 50                  # the books' held-out set is bigger: check less often
        log = train_lm(model, train, val, lr=SIZES[name][3], verbose=verbose, label=name, eval_every=every, patience=300 // every)
        tokens_seen = log["best_step"] * 16 * cfg.context_length
        res["runs"][name] = {"params": n, "config": cfg.to_dict(), "best_val": log["best_val"], "best_step": log["best_step"],
                             "train_loss_at_best": log["train_loss_at_best"], "stopped_at": log["stopped_at"],
                             "seconds": log["seconds"], "val_steps": log["val_steps"], "val_loss": log["val_loss"],
                             "train_curve": [float(np.mean(log["train_loss"][i:i + 50])) for i in range(0, len(log["train_loss"]), 50)],
                             "tokens_seen": tokens_seen, "epochs": tokens_seen / len(train),
                             "train_flops": 6 * n * tokens_seen}
        (paths.ARTIFACTS / "scaling").mkdir(exist_ok=True)
        if name in ("nano", "medium") and corpus == "weather":    # used by advanced 4 (speculative decoding)
            model.save(paths.ARTIFACTS / "scaling" / f"{name}.npz")
        if corpus == "books":
            res["samples"] = res.get("samples", {})
            from .sampling import generate
            res["samples"][name] = tok.decode(generate(model, tok.encode(PROMPT[corpus]), max_new_tokens=40, temperature=0))
        out.write_text(json.dumps(res, indent=1))                 # after every size: an interrupted run resumes
        print(f"{name}: best held-out loss {log['best_val']:.3f} at step {log['best_step']}  ({log['seconds']:.0f}s)")
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="Advanced 1: the same recipe at six sizes.")
    ap.add_argument("--only", nargs="*", choices=list(SIZES))
    ap.add_argument("--corpus", choices=["weather", "books"], default="weather",
                    help="weather: stage 6's text; books: eight public-domain novels (python data/get_books.py first)")
    a = ap.parse_args()
    res = run(a.only or list(SIZES), corpus=a.corpus)
    print(f"\n{'size':<8}{'parameters':>12}{'tokens/param':>14}{'best held-out loss':>20}{'train loss':>12}")
    for name, r in res["runs"].items():
        print(f"{name:<8}{r['params']:>12,}{res['train_tokens'] / r['params']:>14.2f}{r['best_val']:>20.3f}{r['train_loss_at_best']:>12.3f}")


if __name__ == "__main__":
    main()
