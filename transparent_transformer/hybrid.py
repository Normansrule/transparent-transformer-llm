"""
Advanced 9 - the flagship: a hybrid of attention and recurrence, and the biggest model in this repository.

Advanced 8 found two opposite strengths at the same size:
  - the gated linear recurrence predicted the novels best and needs a tiny, fixed memory while writing;
  - attention (with RoPE) was the only design that could copy 32 random tokens exactly.
A hybrid stacks both kinds of block. The pattern is a string, one letter per block:
  "a" = a LLaMA-style attention block (advanced 2), "r" = a gated-recurrence block (advanced 8).
"aa" is the LLaMA-style lesson model, "rr" is advanced 8's recurrence, "ra" puts recurrence first, and so on.
Jamba (AI21, 2024) uses one attention block for every seven Mamba blocks; NVIDIA's Nemotron-H hybrids are similar.

Run:  python -m transparent_transformer.hybrid --study       hybrids at the lesson size, against both parents
      python -m transparent_transformer.hybrid --flagship    the 4.7-million-parameter flagship (about an hour; resumable)
      python -m transparent_transformer.hybrid --flagship attention   its all-attention rival, same size
      python -m transparent_transformer.hybrid --long        reading 256 tokens, with and without a sliding window
      python -m transparent_transformer.hybrid --write "It was a dark night"
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import paths
from .modern import ModernBlock, ModernConfig, ModernGPT, RMSNorm
from .recurrent import SSMBlock


@dataclass
class HybridConfig(ModernConfig):
    pattern: str = ""             # one letter per block: "a" attention, "r" gated recurrence; "" = all attention
    window: int = 0               # > 0: attention sees only the last `window` tokens (a sliding window, as in Mistral)

    def __post_init__(self):
        if self.pattern:
            assert set(self.pattern) <= {"a", "r"}, "pattern letters: a (attention) or r (recurrence)"
            self.n_layers = len(self.pattern)
        else:
            self.pattern = "a" * self.n_layers


class HybridLM(ModernGPT):
    """ModernGPT with any mix of attention and recurrence blocks. Same interface: forward, backward, save, load."""

    def __init__(self, cfg: HybridConfig):
        assert cfg.pos == "rope", "a hybrid uses RoPE: no position table, so it can read any length"
        self.cfg = cfg
        rng = np.random.default_rng(cfg.seed)
        from .modern import Embed
        self.embed = Embed(cfg, rng)
        self.blocks = [ModernBlock(cfg, rng) if k == "a" else SSMBlock(cfg, rng) for k in cfg.pattern]
        self.norm_f = RMSNorm(cfg.d_model)

    def _named_layers(self):
        yield "embed", self.embed
        for i, b in enumerate(self.blocks):
            yield f"block{i}.n1", b.n1
            if isinstance(b, SSMBlock):
                for n in ("wv", "wa", "wg", "wo"):
                    yield f"block{i}.mix.{n}", getattr(b.mix, n)
            else:
                for n in ("wq", "wk", "wv", "wo"):
                    yield f"block{i}.attn.{n}", getattr(b.attn, n)
            yield f"block{i}.n2", b.n2
            for n in ("gate", "up", "down"):
                yield f"block{i}.mlp.{n}", getattr(b.mlp, n)
        yield "norm_f", self.norm_f

    @classmethod
    def from_modern(cls, m: ModernGPT) -> "HybridLM":
        """A LLaMA-style ModernGPT as an all-attention hybrid with the same weights."""
        h = cls(HybridConfig(**m.cfg.to_dict()))
        h.set_parameters(m.parameters())
        return h

    @classmethod
    def load(cls, path):
        data = np.load(path, allow_pickle=False)
        m = cls(HybridConfig(**json.loads(str(data["__config__"]))))
        m.set_parameters({k: data[k] for k in data.files if k != "__config__"})
        return m

    def memory_bytes(self, tokens: int) -> int:
        """Memory carried while writing, at 16 bits per number: a key and a value per earlier token in every
        attention block (the KV cache), plus one fixed state per recurrence block."""
        c = self.cfg
        kv = c.pattern.count("a") * 2 * c.kv_heads * (c.d_model // c.n_heads) * tokens
        return 2 * (kv + c.pattern.count("r") * c.d_model)


def read_long(model, val, length: int = 256, window: int | None = None) -> list[float]:
    """Average held-out loss at positions 0-63, 64-127 and 128-255 of 256-token windows, after training on 64.
    window=64 limits attention to the distances it was trained on; the recurrence blocks still carry everything older."""
    from .recurrent import token_losses
    for b in model.blocks:
        if hasattr(b, "attn"):
            b.attn.window = model.cfg.context_length if window is None else window
    c = token_losses(model, val, length)[0].mean(axis=0)
    for b in model.blocks:
        if hasattr(b, "attn"):
            b.attn.window = model.cfg.window
    return [float(c[:64].mean()), float(c[64:128].mean()), float(c[128:].mean())]


def sliding_window_study() -> dict:
    """Reading 256 tokens with a 64-token sliding window: attention only (LLaMA style, advanced 2) against the hybrids."""
    from .scaling import load_prose_data
    _, _, val = load_prose_data("books")
    res = json.loads(STUDY_OUT.read_text())
    res["long_window"] = {}
    models = [("attention only", HybridLM.from_modern(ModernGPT.load(paths.ARTIFACTS / "scaling" / "llama_books.npz")))]
    models += [(n, HybridLM.load(paths.ARTIFACTS / "scaling" / f"hybrid_{p}.npz")) for n, p, _ in STUDY
               if (paths.ARTIFACTS / "scaling" / f"hybrid_{p}.npz").exists()]
    for name, m in models:
        res["long_window"][name] = read_long(m, val)
        print(f"  {name:<28} 256 tokens, 64-token window: " + "  ".join(f"{v:.3f}" for v in res["long_window"][name]))
    STUDY_OUT.write_text(json.dumps(res, indent=1))
    return res


def make(pattern: str, d_model: int = 64, n_heads: int = 4, n_kv_heads: int = 2, d_ff: int = 206, seed: int = 1337,
         context_length: int = 64) -> HybridLM:
    return HybridLM(HybridConfig(vocab_size=768, context_length=context_length, d_model=d_model, n_heads=n_heads,
                                 n_layers=len(pattern), d_ff=d_ff, norm="rms", pos="rope", mlp="swiglu", bias=False,
                                 n_kv_heads=n_kv_heads, pattern=pattern, seed=seed))


# ------------------------------------------------------------------------------- 1. the design study
# d_ff is set so each design has the lesson model's 153 thousand parameters (+- 0.2%)
STUDY = [("recurrence, then attention", "ra", 196), ("attention, then recurrence", "ar", 196)]
STUDY_OUT = paths.ARTIFACTS / "hybrid_study.json"


def study(seeds=(0, 1)) -> dict:
    from .recurrent import token_losses
    from .scaling import load_prose_data, train_lm
    tok, train, val = load_prose_data("books")
    res = json.loads(STUDY_OUT.read_text()) if STUDY_OUT.exists() else {"runs": [], "copy": {}, "long": {}}
    done = {(r["name"], r["seed"]) for r in res["runs"]}
    for seed in seeds:
        for name, pattern, d_ff in STUDY:
            if (name, seed) in done:
                continue
            m = make(pattern, d_ff=d_ff, seed=1337 + seed)
            print(f"\n{name} ({pattern}, seed {seed}): {m.num_parameters():,} parameters")
            log = train_lm(m, train, val, lr=3e-3, seed=seed, label=pattern)
            res["runs"].append({"name": name, "pattern": pattern, "seed": seed, "params": m.num_parameters(),
                                "best_val": log["best_val"], "seconds": log["seconds"]})
            if seed == 0:                                                   # reading 256 tokens, as in advanced 7 and 8
                c = token_losses(m, val, 256)[0].mean(axis=0)
                res["long"][name] = [float(c[:64].mean()), float(c[64:128].mean()), float(c[128:].mean())]
                m.save(paths.ARTIFACTS / "scaling" / f"hybrid_{pattern}.npz")
            STUDY_OUT.write_text(json.dumps(res, indent=1))
    for name, pattern, d_ff in STUDY:                                       # the copy task of advanced 8
        for n in (8, 32):
            key = f"{name} | {n}"
            if key not in res["copy"]:
                res["copy"][key] = {"name": name, "length": n, **copy_score(lambda: make(pattern, d_ff=d_ff), n)}
                print(f"  copy {n:>2} tokens | {name:<28} {100 * res['copy'][key]['accuracy']:5.1f}% right")
                STUDY_OUT.write_text(json.dumps(res, indent=1))
    return res


def copy_score(make_model, n: int, steps: int = 1500, symbols: int = 32, seed: int = 0) -> dict:
    """The copy task of advanced 8 (see recurrent.copy_task): n random tokens, then the same n again."""
    from .loss import cross_entropy
    from .optimizer import AdamW, clip_gradients, cosine_schedule
    rng = np.random.default_rng(seed)
    test = rng.integers(3, 3 + symbols, size=(256, n))
    m, t0 = make_model(), time.time()
    opt, mask = AdamW(m.parameters(), lr=3e-3), np.zeros((16, 2 * n - 1))
    mask[:, n - 1:] = 1
    for step in range(steps):
        s = rng.integers(3, 3 + symbols, size=(16, n))
        full = np.concatenate([s, s], 1)
        _, dl = cross_entropy(m.forward(full[:, :-1]), full[:, 1:], mask)
        m.backward(dl)
        g = m.gradients()
        clip_gradients(g, 1.0)
        opt.step(g, lr=cosine_schedule(step, steps, 3e-3))
    full = np.concatenate([test, test], 1)
    pred = m.forward(full[:, :-1]).argmax(-1)[:, n - 1:]
    return {"accuracy": float((pred == full[:, n:]).mean()), "seconds": round(time.time() - t0, 1)}


# ------------------------------------------------------------------------------------ 2. the flagship
# 6 blocks, width 256: four recurrence blocks and two attention blocks (one attention block in every three).
# Its rival has the same size and budget but attention in every block (d_ff wider to match the parameter count).
FLAGSHIPS = {"hybrid": dict(pattern="rrarra", d_model=256, n_heads=8, n_kv_heads=2, d_ff=683),
             "attention": dict(pattern="aaaaaa", d_model=256, n_heads=8, n_kv_heads=2, d_ff=769)}


def flagship(name: str = "hybrid", steps: int = 3000, every: int = 100, corpus: str = "books", more: bool = False) -> dict:
    """Train the flagship on the novels with the same budget as advanced 1's six sizes (3,000 steps of 16 x 64 tokens),
    so its loss can be compared with the line through them. Saves a checkpoint at every evaluation and resumes from it.
    more=True: continue a finished run of `steps` steps for `steps` more, starting from its best weights, with a fresh
    learning-rate cycle at half the peak (a "warm restart"; the optimizer's running averages start again from zero)."""
    from .loss import cross_entropy
    from .optimizer import AdamW, clip_gradients, cosine_schedule
    from .scaling import full_loss, load_prose_data
    from .sampling import generate
    tok, train, val = load_prose_data(corpus)                              # "library": 7 times the text, same held-out set
    m = make(**FLAGSHIPS[name])
    base = f"flagship_{name}" + ("" if corpus == "books" else f"_{corpus}")
    offset, peak, warmup = 0, 3e-3, 50
    if more:                                                               # continue the finished run of `steps` steps
        m.set_parameters(HybridLM.load(paths.ARTIFACTS / "scaling" / f"{base}_{steps}.npz").parameters())
        offset, peak, warmup = steps, 1.5e-3, 250
    stem = base + ("" if steps + offset == 3000 else f"_{steps + offset}")
    best_file = paths.ARTIFACTS / "scaling" / f"{stem}.npz"
    out = paths.ARTIFACTS / f"{stem}.json"
    ck = paths.ARTIFACTS / "scaling" / f"{stem}_checkpoint.npz"
    log = {"params": m.num_parameters(), "config": m.cfg.to_dict(), "val_steps": [], "val_loss": [], "train_curve": [],
           "best_val": float("inf"), "best_step": 0, "seconds": 0.0, "step": 0, "samples": {}, "continued_from": offset or None}
    opt = AdamW(m.parameters(), lr=peak)
    if ck.exists() and out.exists():                               # resume: weights, optimizer moments, log
        data = np.load(ck)
        m.set_parameters({k[2:]: data[k] for k in data.files if k.startswith("p.")})
        opt.m = {k[2:]: data[k] for k in data.files if k.startswith("m.")}
        opt.v = {k[2:]: data[k] for k in data.files if k.startswith("v.")}
        opt.t = int(data["t"])
        opt.params = m.parameters()       # set_parameters put NEW arrays in the model: point the optimizer at them,
        log = json.loads(out.read_text())  # or its in-place updates would go to the old ones and the model would freeze
        print(f"resuming at step {log['step']:,}")
    print(f"flagship ({name}): {m.num_parameters():,} parameters, pattern {m.cfg.pattern}, width {m.cfg.d_model}")
    rng = np.random.default_rng(log["step"] + offset)
    T, t0, losses = m.cfg.context_length, time.time() - log["seconds"], []
    for step in range(log["step"], steps + 1):
        if (step % every == 0 or step == steps) and log["val_steps"][-1:] != [step + offset]:  # a resume: already measured
            v = full_loss(m, val)
            log["val_steps"].append(step + offset); log["val_loss"].append(v)
            if losses:
                log["train_curve"].append(float(np.mean(losses))); losses = []
            if v < log["best_val"]:
                log["best_val"], log["best_step"] = v, step + offset
                m.save(best_file)
            log["step"], log["seconds"] = step, round(time.time() - t0, 1)
            np.savez(ck, t=opt.t, **{f"p.{k}": p for k, p in m.parameters().items()},
                     **{f"m.{k}": a for k, a in opt.m.items()}, **{f"v.{k}": a for k, a in opt.v.items()})
            out.write_text(json.dumps(log, indent=1))
            print(f"  step {step:>5} | held-out {v:.3f} | best {log['best_val']:.3f} @ {log['best_step']} | {log['seconds']:6.0f}s", flush=True)
        if step == steps:
            break
        starts = rng.integers(0, len(train) - T - 1, size=16)
        x = np.stack([train[s:s + T] for s in starts]); y = np.stack([train[s + 1:s + T + 1] for s in starts])
        loss, dl = cross_entropy(m.forward(x), y)
        m.backward(dl)
        g = m.gradients()
        clip_gradients(g, 1.0)
        opt.step(g, lr=cosine_schedule(step, steps, peak, warmup=warmup))
        losses.append(loss)
    best = HybridLM.load(best_file)
    log["corpus"], log["train_tokens"] = corpus, int(len(train))
    log["train_loss_at_best"] = full_loss(best, train[:len(val) * 4])        # memorising? compare with the held-out loss
    if corpus == "library":
        from .scaling import library_tokens
        log["library_val"] = full_loss(best, library_tokens()[1])            # held-out paragraphs of the 26 new books
    for p in ("It was a", "\"I do not know,\" said", "The house"):
        log["samples"][p] = tok.decode(generate(best, tok.encode(p), max_new_tokens=48, temperature=0))
    out.write_text(json.dumps(log, indent=1))
    ck.unlink(missing_ok=True)
    return log


def agreement(draft, target, ids: np.ndarray, T: int = 64) -> dict:
    """How well a draft model predicts what the target will say, on held-out text (advanced 4's acceptance rates):
    greedy: share of positions where both pick the same most likely token (a greedy guess is kept);
    sampled: average of sum_x min(p(x), q(x)), the chance a sampled guess is kept by speculative sampling."""
    from .loss import log_softmax
    same, kept, n = 0, 0.0, 0
    for s in range(0, len(ids) - T, T):
        x = ids[s:s + T][None]
        p, q = np.exp(log_softmax(target.forward(x)))[0], np.exp(log_softmax(draft.forward(x)))[0]
        same += int((p.argmax(-1) == q.argmax(-1)).sum()); kept += float(np.minimum(p, q).sum()); n += T
    return {"greedy": same / n, "sampled": kept / n}


def distill_draft(steps: int = 3000) -> dict:
    """Advanced 9: a better draft for speculative decoding. The same lesson-size hybrid ("ra", 153 thousand parameters),
    the same text and the same 3,000 steps as the study's draft, but it learns the flagship's whole probability
    distribution for every next token (soft targets) instead of only the token that came next (distillation)."""
    from .loss import log_softmax
    from .optimizer import AdamW, clip_gradients, cosine_schedule
    from .scaling import full_loss, load_prose_data
    _, train, val = load_prose_data("books")
    teacher = HybridLM.load(trained_flagship_file())
    out = paths.ARTIFACTS / "draft_distill.json"
    m, rng, T, t0 = make("ra", d_ff=196, seed=1337), np.random.default_rng(0), 64, time.time()
    opt = AdamW(m.parameters(), lr=3e-3)
    for step in range(steps):
        starts = rng.integers(0, len(train) - T - 1, size=16)
        x = np.stack([train[s:s + T] for s in starts])
        p = np.exp(log_softmax(teacher.forward(x)))                       # the flagship's probabilities
        logits = m.forward(x)
        q = np.exp(log_softmax(logits))
        m.backward(((q - p) / (16 * T)).astype(np.float32))               # gradient of cross-entropy with soft targets
        g = m.gradients()
        clip_gradients(g, 1.0)
        opt.step(g, lr=cosine_schedule(step, steps, 3e-3))
        if step % 500 == 0:
            print(f"  distil step {step:>5} | {time.time() - t0:5.0f}s", flush=True)
    m.save(paths.ARTIFACTS / "scaling" / "hybrid_ra_distilled.npz")
    old = HybridLM.load(paths.ARTIFACTS / "scaling" / "hybrid_ra.npz")
    res = {"teacher": trained_flagship_file().name, "steps": steps, "seconds": round(time.time() - t0, 1),
           "trained_on_text": {"loss": full_loss(old, val), **agreement(old, teacher, val)},
           "distilled": {"loss": full_loss(m, val), **agreement(m, teacher, val)}}
    out.write_text(json.dumps(res, indent=1))
    for k in ("trained_on_text", "distilled"):
        r = res[k]
        print(f"  draft {k:<16} held-out loss {r['loss']:.3f} | same top token as the flagship {r['greedy']:.0%} | sampled guess kept {r['sampled']:.0%}")
    return res


def flagship_long() -> None:
    """Both flagships reading 256 tokens after training on 64: with full attention, and with a 64-token sliding window."""
    from .scaling import load_prose_data
    _, _, val = load_prose_data("books")
    for name in FLAGSHIPS:
        f, out = paths.ARTIFACTS / "scaling" / f"flagship_{name}.npz", paths.ARTIFACTS / f"flagship_{name}.json"
        if f.exists() and out.exists():
            m, L = HybridLM.load(f), json.loads(out.read_text())
            L["long"], L["long_window"] = read_long(m, val, window=0), read_long(m, val)
            out.write_text(json.dumps(L, indent=1))
            print(f"  {name:<10} 256 tokens: full attention " + " ".join(f"{v:.3f}" for v in L["long"]) +
                  " | 64-token window " + " ".join(f"{v:.3f}" for v in L["long_window"]))


def power_law(sizes: dict) -> dict:
    """Fit held-out loss = E + A / N^alpha through advanced 1's six sizes (all GPT-2 style, same novels, same budget).
    E is the loss no amount of parameters can remove at this budget; alpha is how fast more parameters help."""
    from scipy.optimize import curve_fit
    N = np.array([r["params"] for r in sizes.values()], dtype=float)
    L = np.array([r["best_val"] for r in sizes.values()])
    f = lambda n, E, A, al: E + A * n ** -al
    (E, A, al), _ = curve_fit(f, N, L, p0=(2.8, 30.0, 0.25), maxfev=20000)
    return {"E": float(E), "A": float(A), "alpha": float(al), "fit": [float(f(n, E, A, al)) for n in N]}


def trained_flagship_file() -> Path:
    """The best FINISHED hybrid flagship on disk: trained on the library if that run is done, else 9,000 steps on the
    novels, else 3,000 steps. A run still in progress also saves weights, so "finished" is checked in its log."""
    for stem in ("flagship_hybrid_library_18000", "flagship_hybrid_library_9000", "flagship_hybrid_9000", "flagship_hybrid"):
        f, log = paths.ARTIFACTS / "scaling" / f"{stem}.npz", paths.ARTIFACTS / f"{stem}.json"
        if f.exists() and log.exists() and json.loads(log.read_text()).get("samples"):
            return f
    raise FileNotFoundError("no trained flagship: python -m transparent_transformer.hybrid --flagship")


def dequantize(meta: dict, variant: str = "8") -> dict:
    """Rebuild 32-bit weights from the browser's file (docs/flagship.bin or flagship4.bin): W = q x s."""
    v = meta["variants"][variant]
    buf, new = (paths.ROOT / "docs" / v["file"]).read_bytes(), {}
    for e in v["layout"]:
        shape, n = e["shape"], int(np.prod(e["shape"]))
        if "f" in e:
            new[e["name"]] = np.frombuffer(buf, np.float32, n, e["f"]).reshape(shape).copy()
            continue
        if e["bits"] == 4:
            u = np.frombuffer(buf, np.uint8, (n + 1) // 2, e["q"])
            q = np.stack([u & 15, u >> 4], 1).reshape(-1)[:n].astype(np.float32) - 8
        else:
            q = np.frombuffer(buf, np.int8, n, e["q"]).astype(np.float32)
        q = q.reshape(shape)
        along, g = e["along"], e["group"]
        ng = -(-shape[along] // g)
        s = np.frombuffer(buf, np.float32, ng * shape[1 - along], e["s"]).reshape((ng, shape[1]) if along == 0 else (shape[0], ng))
        new[e["name"]] = q * np.repeat(s, g, axis=along)[:shape[0], :shape[1]]
    return new


def load_flagship() -> HybridLM:
    """The trained flagship: its 32-bit weights if you trained it here, otherwise the 8-bit copy the browser uses
    (docs/flagship.bin, shipped with the repository; it scores the same held-out loss to 4 decimals)."""
    try:
        return HybridLM.load(trained_flagship_file())
    except FileNotFoundError:
        meta = json.loads((paths.ROOT / "docs" / "flagship_meta.js").read_text().split("=", 1)[1].rstrip().rstrip(";"))
        m = HybridLM(HybridConfig(**meta["config"]))
        m.set_parameters(dequantize(meta, "8"))
        return m


def write(prompt: str, tokens: int = 80, temperature: float = 0.8, seed: int = 0) -> str:
    from .flagship_chat import shipped_tokenizer
    from .sampling import generate
    tok = shipped_tokenizer()                                    # the flagship's tokenizer, from docs/ (no novels needed)
    m = load_flagship()
    return prompt + tok.decode(generate(m, tok.encode(prompt), max_new_tokens=tokens, temperature=temperature, seed=seed))


def main() -> None:
    ap = argparse.ArgumentParser(description="Advanced 9: hybrids of attention and recurrence, and the flagship.")
    ap.add_argument("--study", action="store_true", help="two hybrids at the lesson size, 2 runs each, plus the copy task")
    ap.add_argument("--flagship", nargs="?", const="hybrid", choices=list(FLAGSHIPS),
                    help="train the flagship (about an hour on one core; resumable); --flagship attention trains its rival")
    ap.add_argument("--corpus", default="books", choices=["books", "library"], help="with --flagship: library = 26 more novels")
    ap.add_argument("--more", action="store_true", help="with --flagship: continue a finished run of --steps for as many again")
    ap.add_argument("--steps", type=int, default=3000, help="with --flagship: training steps (3000 = the budget of advanced 1)")
    ap.add_argument("--distill", action="store_true", help="a better draft for speculative decoding: learn the flagship's odds")
    ap.add_argument("--long", action="store_true", help="reading 256 tokens with a sliding window: the study models and both flagships")
    ap.add_argument("--write", metavar="PROMPT", help="let the trained flagship continue a prompt")
    a = ap.parse_args()
    if a.study:
        study()
    if a.flagship:
        flagship(a.flagship, steps=a.steps, every=100 if a.steps <= 3000 else 250, corpus=a.corpus, more=a.more)
    if a.distill:
        distill_draft()
    if a.long:
        sliding_window_study()
        flagship_long()
    if a.write:
        print(write(a.write))
    if not (a.study or a.flagship or a.long or a.write or a.distill):
        ap.print_help()


if __name__ == "__main__":
    main()
