r"""Every step of a harness: one full turn of the tool-use model, every piece measured as it happens.

A harness is the ordinary software around a language model. The model only ever does one thing: given token ids, score
the next token. Everything else on this page is the harness, and each step below is measured on the course's
153,344-parameter tool-use model (artifacts/tools.npz, a 64-token window):

  1. template      the question is wrapped in <|user|> ... <|assistant|>: these special tokens are the only way the model
                   knows who is speaking. A "system prompt" is just more text in front; ours was never trained with
                   one, and we measure what that does.
  2. the call      the model writes <tool>weather Los Angeles</tool> one token at a time; every token's chance is kept.
  3. parse         a regular expression decides: a tool call, a malformed call, or a final answer.
  4. run           the tool is ordinary code: weather() is a hash of the city's letters (canned, so copying is checkable).
  5. loop          the call and its result are pasted back into a longer prompt, and the model is asked again.
  6. cache         positions computed with and without a key/value cache.
  7. window        a conversation fills the 64-token window: raw history (the window keeps the last 64 tokens),
                   only the current question, and a working memory that rewrites follow-ups.
  8. retries       at high temperature some drafts of the call are broken; the harness checks each draft and asks again.

    python -m transparent_transformer.harness_steps        writes artifacts/harness_steps.json (about two minutes)

Browser twin: web/public/js/hsteps.js (window.HSTEPS), run by the lesson's build; tests/test_harness_steps.py checks
that the two agree. The retry draws use mulberry32 and Engine.sampleNext's rule, so both sides draw the same tokens.
"""
from __future__ import annotations

import json
import math

import numpy as np

from . import paths
from .agent_harness import PARTS, Session
from .classic_games import rng as mulberry32
from .harness import SKIES
from .tool_use import TOOLS, LocalClient, build_prompt, parse, repair_argument

QUESTION = "What is the weather in Los Angeles?"
PREFIXES = ["", "You are a weather helper. ", "Answer briefly. ", "<|user|>Be helpful.<|end|>"]
CHAT = ["What is the weather in Los Angeles?", "What about Paris?", "What about Tokyo?", "And in Celsius?"]
STRATEGIES = {                      # which harness parts are on (agent_harness.PARTS); the rest off
    "raw": ("tools", "cache"),                       # raw history pasted in; generate keeps the last 64 tokens
    "fresh": ("tools", "cache", "compact"),          # only the current question goes in
    "memory": ("tools", "cache", "compact", "memory"),  # ... and a working memory rewrites follow-ups
}
RETRY_CITIES = ["Los Angeles", "Torrance", "Carson", "Gardena", "Long Beach", "San Pedro", "Pasadena", "Anaheim"]
TEMPS = (0.7, 1.0, 1.5, 2.0)
TRIES = 4
MAX_NEW = 32


# ================================================================================ the tokens, labelled by source
def segments(question: str, transcript=(), prefix: str = "") -> list[tuple[str, str]]:
    """build_prompt's text, cut where each piece came from (special tokens and harness text, the question, the
    model's call, the tool's result). Cuts fall on word boundaries, so encoding the pieces one by one gives exactly
    the ids of encoding the whole prompt (checked in labelled_ids)."""
    s = [(prefix, "prefix")] if prefix else []
    s += [("<|user|>", "special"), (question, "question"), ("<|assistant|>", "special")]
    for call, result in transcript:
        s += [(" " + call, "call"), ("<|end|>", "special"), ("<|user|>", "special"), ("result:", "harness"),
              (" " + result, "result"), ("<|assistant|>", "special")]
    return s


def labelled_ids(tok, segs) -> list[dict]:
    out = []
    for text, role in segs:
        for i in tok.encode(text):
            out.append({"id": i, "piece": tok.token_str(i), "role": role})
    assert [t["id"] for t in out] == tok.encode("".join(t for t, _ in segs)), "segments must encode like the whole prompt"
    return out


# ============================================================================== one greedy call, every token kept
def softmax64(logits: np.ndarray) -> np.ndarray:
    z = logits.astype(np.float64)
    e = np.exp(z - z.max())
    return e / e.sum()


def write(model, tok, ids: list[int], max_new: int = MAX_NEW) -> list[dict]:
    """Greedy writing that keeps, for every new token, its chance and the five best candidates (the browser's
    Engine.generate keeps the same)."""
    end, ctx, seq, out = tok.special["<|end|>"], model.cfg.context_length, list(ids), []
    for _ in range(max_new):
        window = seq[-ctx:]
        p = softmax64(model.forward(np.array([window]))[0, -1])
        best = int(np.argmax(p))
        top = [int(i) for i in np.argsort(-p, kind="stable")[:5]]
        out.append({"id": best, "piece": "<|end|>" if best == end else tok.token_str(best), "p": float(p[best]),
                    "window": len(window), "top": [{"id": i, "p": float(p[i])} for i in top]})
        if best == end:
            break
        seq.append(best)
    return out


def text_of(tok, steps) -> str:
    end = tok.special["<|end|>"]
    return tok.decode([s["id"] for s in steps if s["id"] != end]).strip()


def lcp(a, b) -> int:
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    return n


def tool_math(city: str) -> dict:
    """weather(city), opened up: h = sum of (code point x position), temperature 35 + h mod 70, sky SKIES[h mod 8]."""
    terms = [{"ch": ch, "cp": ord(ch), "k": i + 1, "v": ord(ch) * (i + 1)} for i, ch in enumerate(city)]
    h = sum(t["v"] for t in terms)
    return {"city": city, "terms": terms, "h": h, "t": 35 + h % 70, "sky_i": h % len(SKIES), "sky": SKIES[h % len(SKIES)],
            "result": TOOLS["weather"](city)}


# =============================================================================================== 1-6. one turn
def turn(model, tok, question: str = QUESTION, max_steps: int = 3) -> dict:
    """The agent loop of tool_use.run_agent, greedy, with every call's labelled prompt, every written token, the
    parse, the tool's arithmetic and the positions a key/value cache saves."""
    transcript, calls, cache = [], [], []
    for _ in range(max_steps + 1):
        segs = segments(question, transcript)
        prompt = "".join(t for t, _ in segs)
        lab = labelled_ids(tok, segs)
        ids = [t["id"] for t in lab]
        steps = write(model, tok, ids)
        reply = text_of(tok, steps)
        kind, *rest = parse(reply)
        plain = cached = 0
        gen = [s["id"] for s in steps if s["piece"] != "<|end|>"]
        for k in range(len(steps)):                       # one forward pass per written token
            w = (ids + gen[:k])[-model.cfg.context_length:]
            plain += len(w)
            cached += len(w) - lcp(w, cache)
            cache = w
        c = {"prompt": prompt, "tokens": lab, "steps": steps, "reply": reply, "kind": kind, "plain": plain, "cached": cached}
        calls.append(c)
        if kind != "tool":
            break
        name, arg = rest
        c.update(tool=name, arg=arg, result=TOOLS[name](arg), math=tool_math(arg) if name == "weather" else None)
        transcript.append((reply, c["result"]))
    return {"question": question, "calls": calls, "answer": calls[-1]["reply"],
            "plain": sum(c["plain"] for c in calls), "cached": sum(c["cached"] for c in calls)}


def prefixes(model, tok, question: str = QUESTION, items=PREFIXES) -> list[dict]:
    """A 'system prompt' is text in front of the template. The model was never trained with one: what does it cost
    (tokens of the 64) and what does it change (the first reply)?"""
    out = []
    for pre in items:
        ids = tok.encode(pre + build_prompt(question))
        steps = write(model, tok, ids)
        reply = text_of(tok, steps)
        kind, *rest = parse(reply)
        out.append({"prefix": pre, "n": len(ids), "n_prefix": len(tok.encode(pre)) if pre else 0, "reply": reply, "kind": kind,
                    "arg": rest[1] if kind == "tool" else None, "ok": kind == "tool" and rest[1] == "Los Angeles"})
    return out


# ================================================================================== 7. the window, turn by turn
def conversation(client, questions=CHAT, strategies=STRATEGIES) -> dict:
    """The same four questions under three ways of filling the window (agent_harness.Session with parts switched on
    or off). For every model call: how many tokens the prompt has, how many the 64-token window could keep."""
    out = {}
    for key, on in strategies.items():
        s = Session(client, on=on)
        turns = []
        for q in questions:
            t = s.ask(q)
            turns.append({"question": q, "asked": t["asked"], "answer": t["answer"],
                          "calls": [{"n": st["n_prompt"], "prompt": st["prompt"], "reply": st["reply"], "kind": st["kind"]} for st in t["steps"]],
                          "memory": t["memory"]})
        out[key] = turns
    return out


# ================================================================================ 8. retries at high temperature
def sample_next(logits: np.ndarray, temperature: float, r: float) -> int:
    """Engine.sampleNext without top-k or top-p: softmax(logits / T), then walk the cumulative sum with one draw."""
    p = softmax64(np.asarray(logits, dtype=np.float64) / temperature)
    for i, v in enumerate(p):
        r -= v
        if r <= 0:
            return i
    return len(p) - 1


def draft(model, tok, ids: list[int], temperature: float, seed: int, max_new: int = MAX_NEW) -> list[int]:
    rand, seq, out, end = mulberry32(seed), list(ids), [], tok.special["<|end|>"]
    for _ in range(max_new):
        logits = model.forward(np.array([seq[-model.cfg.context_length:]]))[0, -1]
        t = sample_next(logits, temperature, rand())
        out.append(t)
        if t == end:
            break
        seq.append(t)
    return out


def check_draft(question: str, reply: str) -> dict:
    """The harness's checks on one draft of the first call: it parses, names a known tool, and its argument is a
    name copied from the question (repair_argument leaves it alone)."""
    kind, *rest = parse(reply)
    if kind != "tool":
        return {"kind": kind, "ok": False, "why": "does not parse as a tool call" if kind == "malformed" else "no tool call"}
    name, arg = rest
    if name not in TOOLS:
        return {"kind": kind, "ok": False, "why": f"no tool named {name}"}
    if repair_argument(question, arg) != arg:
        return {"kind": kind, "ok": False, "why": f"argument \"{arg}\" is not in the question", "fixable": True}
    return {"kind": kind, "ok": True, "why": "ok"}


def retries(model, tok, cities=RETRY_CITIES, temps=TEMPS, tries: int = TRIES) -> dict:
    """For each temperature and city, up to `tries` drafts of the first call (seed = try number + 1). A turn
    succeeds at the first draft that passes check_draft. 'with repair' also accepts a draft whose only fault is an
    argument the check can fix."""
    out = {}
    for T in temps:
        rows = []
        for c in cities:
            q = f"What is the weather in {c}?"
            ids = tok.encode(build_prompt(q))
            drafts = []
            for a in range(tries):
                new = draft(model, tok, ids, T, a + 1)
                reply = text_of(tok, [{"id": i} for i in new])
                drafts.append({"ids": new, "reply": reply, **check_draft(q, reply)})
            g = text_of(tok, write(model, tok, ids))
            rows.append({"city": c, "drafts": drafts, "greedy": g, "greedy_ok": check_draft(q, g)["ok"]})
        within = [sum(any(d["ok"] for d in r["drafts"][:k]) for r in rows) for k in range(1, tries + 1)]
        repaired = [sum(any(d["ok"] or d.get("fixable") for d in r["drafts"][:k]) for r in rows) for k in range(1, tries + 1)]
        out[f"{T:g}"] = {"rows": rows, "within": within, "repaired": repaired,
                       "drafts_ok": sum(d["ok"] for r in rows for d in r["drafts"]), "drafts": len(rows) * tries,
                       "greedy_ok": sum(r["greedy_ok"] for r in rows)}
    return out


def main() -> None:
    client = LocalClient()
    model, tok = client.model("tools"), client.tok
    rec = {"question": QUESTION, "ctx": model.cfg.context_length, "turn": turn(model, tok), "prefixes": prefixes(model, tok),
           "chat": conversation(client), "retries": retries(model, tok),
           "special": {k: int(v) for k, v in tok.special.items()}, "skies": list(SKIES)}
    (paths.ARTIFACTS / "harness_steps.json").write_text(json.dumps(rec, indent=1))
    t = rec["turn"]
    for c in t["calls"]:
        print(f"{len(c['tokens'])} tokens in -> {c['reply']!r} ({c['kind']})" + (f" -> {c['result']}" if "result" in c else ""))
    print(f"positions computed: {t['plain']} without a cache, {t['cached']} with one")
    for p in rec["prefixes"]:
        print(f"prefix {p['prefix']!r}: {p['n']} tokens -> {p['reply']!r}")
    for k, turns in rec["chat"].items():
        print(k, [(c["n"] for c in x["calls"]) and max(c["n"] for c in x["calls"]) for x in turns], [x["answer"] for x in turns])
    for T, r in rec["retries"].items():
        print(f"T {T}: success within 1..{TRIES} tries {r['within']}, with repair {r['repaired']}, drafts ok {r['drafts_ok']}/{r['drafts']}, greedy {r['greedy_ok']}")


if __name__ == "__main__":
    main()
