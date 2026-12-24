r"""How bigger AIs run: our model split across workers and served to many users, every number measured on it.

A frontier model is the same kind of transformer as ours, too big for one chip and asked by thousands of people at
once. The ideas that make that work can all be run, for real, on our 153,344-weight model:

  tensor parallel    each worker holds some heads and some MLP neurons; two sums per block join their parts
                     (Megatron-LM, Shoeybi et al. 2019)
  pipeline parallel  each worker holds some blocks; activations are handed on; micro-batches fill the pipe
                     (GPipe, Huang et al. 2019)
  data parallel      each worker holds all the weights and a share of the batch; gradients are averaged
  expert parallel    each worker holds some experts; tokens travel to their expert (recorded mixture-of-experts runs)
  serving            a key/value cache kept in pages (vLLM, Kwon et al. 2023) and continuous batching (Orca, Yu et
                     al. 2022), measured on eight real answers of the lesson model

    python -m transparent_transformer.parallel        writes artifacts/parallel.json (seconds)

Browser twin: web/public/js/parallel.js (window.PAR) runs the same splits on docs/engine.js's float32 numbers; the
lesson docs/learn/parallel.html reruns them at build time. tests/test_parallel.py checks the two agree. This file
computes in float64, so a split that only reorders additions differs from the whole by about 1e-16 here and by about
1e-7 in the browser's float32: addition of rounded numbers is not associative.
"""
from __future__ import annotations

import json
import math

import numpy as np

from . import paths

QUESTIONS = ["What is the weather in Los Angeles?", "Is it raining in Paris?", "What is the weather like in Tokyo in summer?",
             "Should I bring a coat to Oslo?", "Is Cairo hot?", "What should I wear in London today?", "Hi!", "Is it windy in Chicago?"]
WORKERS = (1, 2, 4)
MAX_NEW = 40
PAGE = 16                          # tokens per page of the key/value cache
SLOTS = 4                          # requests the server runs side by side
MICRO = (1, 2, 4, 8, 16)


# ======================================================================================== the model, plainly
def load(path=None) -> tuple[dict, dict]:
    z = np.load(path or paths.ALIGNED_MODEL, allow_pickle=False)
    cfg = json.loads(str(z["__config__"]))
    return {k: z[k].astype(np.float64) for k in z.files if k != "__config__"}, cfg


def layer_norm(x, g, b):
    mu = x.mean(-1, keepdims=True)
    return (x - mu) / np.sqrt(((x - mu) ** 2).mean(-1, keepdims=True) + 1e-5) * g + b


def gelu(x):
    return 0.5 * x * (1 + np.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x ** 3)))


def heads_attn(qkv, d, H, heads):
    """Causal attention for the listed heads only. qkv: (T, 3d). Returns (T, d_head * len(heads))."""
    T, hd = qkv.shape[0], d // H
    out = []
    mask = np.triu(np.full((T, T), -np.inf), 1)
    for h in heads:
        q, k, v = (qkv[:, j * d + h * hd: j * d + (h + 1) * hd] for j in range(3))
        s = q @ k.T / math.sqrt(hd) + mask
        a = np.exp(s - s.max(-1, keepdims=True))
        out.append((a / a.sum(-1, keepdims=True)) @ v)
    return np.concatenate(out, 1)


def block(w, l, x, cfg):
    p, d, H = f"block{l}.", cfg["d_model"], cfg["n_heads"]
    n1 = layer_norm(x, w[p + "ln1.g"], w[p + "ln1.b"])
    qkv = n1 @ w[p + "attn.qkv.W"] + w[p + "attn.qkv.b"]
    x = x + heads_attn(qkv, d, H, range(H)) @ w[p + "attn.proj.W"] + w[p + "attn.proj.b"]
    n2 = layer_norm(x, w[p + "ln2.g"], w[p + "ln2.b"])
    return x + gelu(n2 @ w[p + "mlp.up.W"] + w[p + "mlp.up.b"]) @ w[p + "mlp.down.W"] + w[p + "mlp.down.b"]


def embed(w, ids):
    return w["embed.tok"][ids] + w["embed.pos"][: len(ids)]


def head(w, x):
    return layer_norm(x, w["ln_f.g"], w["ln_f.b"]) @ w["embed.tok"].T


def forward(w, ids, cfg):
    x = embed(w, ids)
    for l in range(cfg["n_layers"]):
        x = block(w, l, x, cfg)
    return head(w, x)


# ======================================================================================== tensor parallelism
def block_tp(w, l, x, cfg, n):
    """One block on n workers. Worker k holds heads k*H/n .. and MLP neurons k*F/n .. : the columns of W_qkv and
    W_up for them (column parallel) and the matching rows of W_proj and W_down (row parallel). Each worker's
    partial output is summed across workers (an all-reduce), twice per block."""
    p, d, H, F = f"block{l}.", cfg["d_model"], cfg["n_heads"], cfg["d_ff"]
    hd, hp, fp = d // H, H // n, F // n
    n1 = layer_norm(x, w[p + "ln1.g"], w[p + "ln1.b"])        # every worker computes the same layer norm
    parts = []
    for k in range(n):
        heads = range(k * hp, (k + 1) * hp)
        cols = [j * d + h * hd + i for j in range(3) for h in heads for i in range(hd)]
        qkv = np.zeros((x.shape[0], 3 * d))
        qkv[:, cols] = n1 @ w[p + "attn.qkv.W"][:, cols] + w[p + "attn.qkv.b"][cols]
        rows = [h * hd + i for h in heads for i in range(hd)]
        parts.append(heads_attn(qkv, d, H, heads) @ w[p + "attn.proj.W"][rows])
    x = x + sum(parts) + w[p + "attn.proj.b"]                   # all-reduce 1
    n2 = layer_norm(x, w[p + "ln2.g"], w[p + "ln2.b"])
    parts = []
    for k in range(n):
        sl = slice(k * fp, (k + 1) * fp)
        parts.append(gelu(n2 @ w[p + "mlp.up.W"][:, sl] + w[p + "mlp.up.b"][sl]) @ w[p + "mlp.down.W"][sl])
    return x + sum(parts) + w[p + "mlp.down.b"]                 # all-reduce 2


def forward_tp(w, ids, cfg, n):
    x = embed(w, ids)
    for l in range(cfg["n_layers"]):
        x = block_tp(w, l, x, cfg, n)
    return head(w, x)


def tp_shards(cfg, n) -> dict:
    """What each worker stores and what the all-reduces move, per token."""
    d, F, L = cfg["d_model"], cfg["d_ff"], cfg["n_layers"]
    per_block = (d * 3 * d + 3 * d) // n + (d * d) // n + (d * F + F) // n + (F * d) // n    # its shards
    shared = 4 * d + d + d                                                                       # norms and the two output biases, copied
    return {"workers": n, "block_weights_per_worker": per_block + shared,
            "allreduce_per_token": 2 * L * d,                                                    # numbers summed per token
            "ring_sent_per_worker": round(2 * (n - 1) / n * 2 * L * d, 3) if n > 1 else 0}


# ====================================================================================== pipeline parallelism
def forward_pp(w, ids, cfg, cut):
    """Stage 1 = embedding + blocks [0, cut); stage 2 = the rest + the head. Stage 1 hands its (T, d) activations on."""
    x = embed(w, ids)
    for l in range(cut):
        x = block(w, l, x, cfg)
    handoff = x.copy()                                          # what travels from worker 1 to worker 2
    for l in range(cut, cfg["n_layers"]):
        handoff = block(w, l, handoff, cfg)
    return head(w, handoff), x


def stage_macs(cfg, T) -> dict:
    """Multiply-adds for one sequence of T tokens: embedding (0, only additions), each block, and the head."""
    d, F, V, H = cfg["d_model"], cfg["d_ff"], cfg["vocab_size"], cfg["n_heads"]
    att = T * (T + 1) // 2 * (d // H) * 2 * H                     # scores and the weighted sum, causal triangle
    blk = T * (d * 3 * d + d * d + 2 * d * F) + att
    return {"embed": 0, "block": blk, "head": T * d * V}


def gpipe(costs: list, m: int) -> dict:
    """The forward pass of a batch cut into m micro-batches flowing through len(costs) stages (GPipe's schedule).
    Stage s may start micro-batch j when stage s-1 has finished it and stage s has finished micro-batch j-1."""
    p, cells, end = len(costs), [], [[0.0] * m for _ in costs]
    for j in range(m):
        for s in range(p):
            start = max(end[s - 1][j] if s else 0.0, end[s][j - 1] if j else 0.0)
            end[s][j] = start + costs[s] / m
            cells.append({"stage": s, "micro": j, "start": start, "end": end[s][j]})
    total = end[-1][-1]
    return {"m": m, "total": total, "cells": cells, "busy": sum(costs) / (p * total), "bubble": 1 - sum(costs) / (p * total),
            "formula": (p - 1) / (m + p - 1)}


# ========================================================================================== data parallelism
def data_parallel(n_seq: int = 8, T: int = 32, workers=(1, 2, 4, 8)) -> dict:
    """One training batch of n_seq windows of the pretraining text. The full-batch gradient against the average of
    the workers' gradients, each on n_seq / n of the windows (equal shares, so the plain average is exact)."""
    from .loss import cross_entropy
    from .tokenizer import BPETokenizer
    from .transformer import GPT
    tok = BPETokenizer.load(paths.TOKENIZER)
    ids = tok.encode((paths.DATA / "pretrain.txt").read_text()[:20000])
    starts = [i * 211 for i in range(n_seq)]
    X = np.array([ids[s: s + T] for s in starts]); Y = np.array([ids[s + 1: s + T + 1] for s in starts])
    model = GPT.load(paths.ALIGNED_MODEL)

    def grads(x, y):
        loss, dlogits = cross_entropy(model.forward(x), y)
        model.backward(dlogits)
        return loss, {k: v.astype(np.float64).copy() for k, v in model.gradients().items()}

    loss, full = grads(X, Y)
    out = {"n_seq": n_seq, "T": T, "loss": float(loss), "numbers": int(sum(v.size for v in full.values())), "rows": []}
    for n in workers:
        k = n_seq // n
        parts = [grads(X[i * k:(i + 1) * k], Y[i * k:(i + 1) * k]) for i in range(n)]
        avg = {name: sum(g[name] for _, g in parts) / n for name in full}
        diff = max(float(np.abs(avg[name] - full[name]).max()) for name in full)
        scale = max(float(np.abs(full[name]).max()) for name in full)
        out["rows"].append({"workers": n, "per_worker": k, "losses": [float(l) for l, _ in parts], "max_diff": diff, "max_grad": scale})
    return out


# ============================================================================== serving: cache, pages, batches
def greedy(w, cfg, ids, end, max_new=MAX_NEW, fwd=None):
    fwd = fwd or (lambda s: forward(w, s, cfg))
    seq, out = list(ids), []
    for _ in range(max_new):
        t = int(np.argmax(fwd(seq[-cfg["context_length"]:])[-1]))
        out.append(t)
        if t == end:
            break
        seq.append(t)
    return out


def decode_paged(w, cfg, ids, end, max_new=MAX_NEW, page=PAGE):
    """Greedy decoding with a key/value cache stored in pages of `page` tokens. Each step computes only the newest
    position; its keys and values go into the next free slot of the request's last page (a new page when full).
    Attention reads the cache back through the page table. Returns the tokens, every step's logits and the table."""
    d, H, L = cfg["d_model"], cfg["n_heads"], cfg["n_layers"]
    hd = d // H
    pages, table = [], []                                      # the pool, and this request's list of page numbers
    seq, out, logits = list(ids), [], []

    def put(l, pos, k, v):
        if pos % page == 0 and l == 0:
            table.append(len(pages)); pages.append(np.zeros((L, 2, page, d)))
        pages[table[pos // page]][l, :, pos % page] = (k, v)

    def get(l, n):
        kv = np.concatenate([pages[t][l] for t in table], 1)[:, :n]
        return kv[0], kv[1]

    def step(pos, tid):
        x = w["embed.tok"][tid] + w["embed.pos"][pos]
        for l in range(L):
            p = f"block{l}."
            qkv = layer_norm(x, w[p + "ln1.g"], w[p + "ln1.b"]) @ w[p + "attn.qkv.W"] + w[p + "attn.qkv.b"]
            put(l, pos, qkv[d:2 * d], qkv[2 * d:])
            K, V = get(l, pos + 1)
            mix = []
            for h in range(H):
                s = K[:, h * hd:(h + 1) * hd] @ qkv[h * hd:(h + 1) * hd] / math.sqrt(hd)
                a = np.exp(s - s.max()); a /= a.sum()
                mix.append(a @ V[:, h * hd:(h + 1) * hd])
            x = x + np.concatenate(mix) @ w[p + "attn.proj.W"] + w[p + "attn.proj.b"]
            n2 = layer_norm(x, w[p + "ln2.g"], w[p + "ln2.b"])
            x = x + gelu(n2 @ w[p + "mlp.up.W"] + w[p + "mlp.up.b"]) @ w[p + "mlp.down.W"] + w[p + "mlp.down.b"]
        return head(w, x[None])[0]

    for pos, t in enumerate(seq):                              # the prompt fills the cache (prefill)
        lg = step(pos, t)
    for _ in range(max_new):
        if len(seq) >= cfg["context_length"]:
            break
        logits.append(lg)
        t = int(np.argmax(lg))
        out.append(t)
        if t == end:
            break
        seq.append(t)
        lg = step(len(seq) - 1, t)
    return out, logits, table


def kv_numbers_per_token(cfg) -> int:
    return 2 * cfg["n_layers"] * cfg["d_model"]                # a key and a value of width d, in every block


def memory(lengths, cfg, page=PAGE) -> dict:
    """Cache numbers reserved for these requests: contiguous (room for the whole window, reserved up front) against
    paged (whole pages, taken as the request grows)."""
    per, ctx = kv_numbers_per_token(cfg), cfg["context_length"]
    used = sum(lengths) * per
    contiguous = len(lengths) * ctx * per
    paged = sum(math.ceil(n / page) * page for n in lengths) * per
    return {"per_token": per, "used": used, "contiguous": contiguous, "paged": paged, "page": page,
            "pages": [math.ceil(n / page) for n in lengths], "waste_contiguous": 1 - used / contiguous, "waste_paged": 1 - used / paged}


def batching(gen: list[int], slots: int = SLOTS) -> dict:
    """Decode steps for requests that write gen[i] tokens, run `slots` at a time. Static: a batch of `slots` starts
    together and every slot is held until the longest is done. Continuous: a finished request's slot is given to the
    next one at the next step. Prefill is left out of both (it is the same work)."""
    static_steps, groups = 0, []
    for i in range(0, len(gen), slots):
        g = gen[i:i + slots]
        groups.append({"requests": list(range(i, i + len(g))), "steps": max(g)})
        static_steps += max(g)
    left, active, step, timeline = list(range(len(gen))), {}, 0, []
    while left or active:
        while left and len(active) < slots:
            r = left.pop(0); active[r] = gen[r]; timeline.append({"request": r, "start": step})
        step += 1
        for r in list(active):
            active[r] -= 1
            if active[r] == 0:
                del active[r]; next(t for t in timeline if t["request"] == r)["end"] = step
    useful = sum(gen)
    return {"slots": slots, "gen": gen, "useful": useful, "static_steps": static_steps, "static_slot_steps": static_steps * slots,
            "static_groups": groups, "continuous_steps": step, "continuous_slot_steps": step * slots, "timeline": timeline,
            "static_busy": useful / (static_steps * slots), "continuous_busy": useful / (step * slots)}


# ========================================================================================== expert parallelism
def experts() -> list[dict]:
    """Recorded mixture-of-experts runs (moe.py, eight novels): each expert's share of the tokens. With one expert per
    worker, a step waits for the busiest one; with capacity factor c, an expert takes at most c * tokens / experts."""
    rec = json.loads((paths.ARTIFACTS / "moe.json").read_text())
    out = []
    for r in rec["runs"]:
        if "experts" not in r:
            continue
        sh = [e["share"] for e in r["experts"]]
        E, k = len(sh), (2 if "top-2" in r["name"] else 1)
        out.append({"name": r["name"], "seed": r["seed"], "params": r["params"], "active": r["active"], "k": k, "shares": sh,
                    "balance": (sum(sh) / E) / max(sh), "dropped_c1": sum(max(0.0, s - sum(sh) / E) for s in sh) / sum(sh),
                    "tokens": [e["tokens"][:6] for e in r["experts"]]})
    return out


def main() -> None:
    from .tokenizer import BPETokenizer
    tok = BPETokenizer.load(paths.TOKENIZER)
    w, cfg = load()
    end = tok.special["<|end|>"]
    q = tok.encode(f"<|user|>{QUESTIONS[0]}<|assistant|>")
    base = forward(w, q, cfg)
    tp = []
    for n in WORKERS:
        lg = forward_tp(w, q, cfg, n)
        ans = greedy(w, cfg, q, end, fwd=lambda s, n=n: forward_tp(w, s, cfg, n))
        tp.append({**tp_shards(cfg, n), "max_diff": float(np.abs(lg - base).max()), "answer": tok.decode([t for t in ans if t != end]).strip(), "ids": ans})
    lp, handoff = forward_pp(w, q, cfg, 1)
    T = len(q)
    mac = stage_macs(cfg, T)
    stages = [mac["embed"] + mac["block"], mac["block"] + mac["head"]]          # cut after block 0
    stages3 = [mac["embed"] + mac["block"], mac["block"], mac["head"]]           # the head on a worker of its own
    reqs = []
    for qq in QUESTIONS:
        ids = tok.encode(f"<|user|>{qq}<|assistant|>")
        g = greedy(w, cfg, ids, end)
        reqs.append({"q": qq, "prompt": len(ids), "gen": len(g), "answer": tok.decode([t for t in g if t != end]).strip(), "ids": g})
    pg, plog, table = decode_paged(w, cfg, q, end)
    full = [forward(w, q + pg[:i], cfg)[-1] for i in range(len(pg))]
    rec = {"question": QUESTIONS[0], "cfg": cfg, "T": T, "tp": tp,
           "pp": {"cut": 1, "max_diff": float(np.abs(lp - base).max()), "handoff": list(handoff.shape), "macs": mac, "stages": stages,
                  "schedules": [{k: v for k, v in gpipe(stages, m).items() if k != "cells"} for m in MICRO],
                  "stages3": stages3, "schedules3": [{k: v for k, v in gpipe(stages3, m).items() if k != "cells"} for m in MICRO]},
           "dp": data_parallel(),
           "kv": {"ids": pg, "same_as_full": pg == reqs[0]["ids"], "max_diff": float(max(np.abs(a - b).max() for a, b in zip(plog, full))),
                  "table": table, "per_token": kv_numbers_per_token(cfg)},
           "requests": reqs, "memory": memory([r["prompt"] + r["gen"] for r in reqs], cfg),
           "batching": batching([r["gen"] for r in reqs]), "experts": experts()}
    (paths.ARTIFACTS / "parallel.json").write_text(json.dumps(rec, indent=1))
    for r in tp:
        print(f"tensor parallel x{r['workers']}: max |logit diff| {r['max_diff']:.2e}, answer {r['answer']!r}")
    print(f"pipeline: max diff {rec['pp']['max_diff']}, stages {stages}, bubbles", [round(s["bubble"], 3) for s in rec["pp"]["schedules"]],
          "3 stages", [round(s["bubble"], 3) for s in rec["pp"]["schedules3"]], "formula", [round(s["formula"], 3) for s in rec["pp"]["schedules3"]])
    print("data parallel:", [(r["workers"], f"{r['max_diff']:.1e}") for r in rec["dp"]["rows"]], "of", f"{rec['dp']['rows'][0]['max_grad']:.2e}")
    print(f"paged cache: same tokens {rec['kv']['same_as_full']}, max diff {rec['kv']['max_diff']:.1e}, pages {table}")
    m, b = rec["memory"], rec["batching"]
    print(f"memory: used {m['used']}, contiguous {m['contiguous']} (waste {m['waste_contiguous']:.0%}), paged {m['paged']} (waste {m['waste_paged']:.0%})")
    print(f"batching: gen {b['gen']}, static {b['static_steps']} steps ({b['static_busy']:.0%} busy), continuous {b['continuous_steps']} ({b['continuous_busy']:.0%})")
    for e in rec["experts"]:
        print(e["name"], e["seed"], [round(s, 3) for s in e["shares"]], f"balance {e['balance']:.2f}, dropped at c=1 {e['dropped_c1']:.1%}")


if __name__ == "__main__":
    main()
