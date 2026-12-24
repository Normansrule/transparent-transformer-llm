r"""
STAGE 13 - THE SIX PARTS OF AN AGENT HARNESS, ON THE TOOL-USE MODEL
===================================================================
Run:  python -m transparent_transformer.agent_harness                 (the demo session, every part on)
      python -m transparent_transformer.agent_harness --off memory    (the same session with one part switched off)

Sebastian Raschka's "Components of a Coding Agent" (Ahead of AI, 4 April 2026) names six parts of the software
around a coding model. Each one is here, in a few lines, around the 153,344-parameter tool-use model of stage 12
(tools.npz, a 64-token window), so its effect can be MEASURED by switching it off:

  1. context    facts the harness knows before the model runs. Here: nicknames ("LA" -> "Los Angeles").
  2. cache      a stable prompt prefix is computed once and reused (a key/value cache). Changes no answer; it
                changes how many token positions go through the model. Counted, not guessed.
  3. tools      every tool call is checked before it runs: a known tool, allowed here, its argument copied
                from the question (tool_use.repair_argument), at most max_steps calls.
  4. compact    old turns are NOT pasted into the prompt; only the current question goes in. Off: the raw
                history is pasted in front and the 64-token window overflows.
  5. memory     a small working memory (task, city, degrees F) turns follow-ups ("And in Celsius?") into
                full questions. The model itself remembers nothing between calls.
  6. subagents  "Is it warmer in A or B?" goes to two bounded subagents (weather tool only, 2 steps, no
                subagents of their own); the harness compares their numbers in code.

The browser runs the same logic (docs/agent_harness.js); tests/test_agent_harness.py checks they agree turn by turn.
"""
from __future__ import annotations

import argparse
import json
import re

from .harness import ALIASES
from .sampling import generate
from .tool_use import TOOLS, LocalClient, build_prompt, parse, repair_argument

PARTS = ("context", "cache", "tools", "compact", "memory", "subagents")
DEMO = ["What is the weather in LA right now?", "What about Tokio?", "And in Celsius?", "Is it warmer in Paris or Cairo right now?"]
CMP = re.compile(r"\b(warmer|colder|hotter|cooler)\b.*?\bin ([A-Z][A-Za-z]*(?: [A-Z][A-Za-z]*)*) or (?:in )?([A-Z][A-Za-z]*(?: [A-Z][A-Za-z]*)*)")
ABOUT = re.compile(r"(?:[Ww]hat|[Hh]ow) about ([A-Z][A-Za-z]*(?: [A-Z][A-Za-z]*)*)\s*\??")


def expand_aliases(q: str) -> str:
    """1. context: the harness's own facts, applied before the model sees the question."""
    for short, full in ALIASES.items():
        q = re.sub(rf"(?<![\w.]){re.escape(short)}(?![\w])", full, q)
    return q


def rewrite_followup(q: str, mem: dict) -> str:
    """5. memory: a follow-up becomes a full question the model was trained on."""
    if re.search(r"\bcelsius\b", q, re.I) and not re.search(r"\d", q) and mem.get("f") is not None:
        return f"What is {mem['f']} F in Celsius?"
    m = ABOUT.fullmatch(q.strip())
    if m and mem.get("task") == "weather":
        return f"What is the weather in {m.group(1)} right now?"
    return q


def lcp(a: list, b: list) -> int:
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    return n


class Session:
    """One conversation: the transcript (everything), the working memory (a few facts) and the model's cache."""

    def __init__(self, client: LocalClient | None = None, on=PARTS, model: str = "tools"):
        self.client, self.on, self.model = client or LocalClient(), set(on), model
        self.tok, self.ctx = self.client.tok, self.client.model(model).cfg.context_length
        self.end = self.tok.special["<|end|>"]
        self.memory = {"task": None, "city": None, "f": None}
        self.transcript, self.history = [], ""

    # ---- one model call, with the forward passes counted with and without a key/value cache
    def call(self, prompt: str, cache: dict) -> dict:
        ids, calls = self.tok.encode(prompt), []
        new = generate(self.client.model(self.model), ids, max_new_tokens=32, stop_id=self.end, temperature=0.0,
                       on_step=lambda t, i: calls.append(t))
        plain = cached = 0
        for k in range(len(calls)):
            w = (ids + new[:k])[-self.ctx:]
            plain += len(w)
            cached += len(w) - lcp(w, cache["ids"])       # 2. cache: only positions after the shared prefix are computed
            cache["ids"] = w
        return {"prompt": prompt, "n_prompt": len(ids), "reply": self.tok.decode(new).strip(), "plain": plain, "cached": cached}

    # ---- the agent loop of stage 12, with 3. the tool gate and an allow-list
    def agent(self, question: str, prefix: str, cache: dict, allowed=tuple(TOOLS), max_steps: int = 3) -> dict:
        transcript, steps = [], []
        for _ in range(max_steps + 1):
            c = self.call(prefix + build_prompt(question, transcript), cache)
            kind, *rest = parse(c["reply"])
            c["kind"] = kind
            steps.append(c)
            if kind != "tool":
                return {"answer": c["reply"], "steps": steps}
            name, arg = rest
            call = c["reply"]
            if "tools" in self.on:
                fixed = repair_argument(question, arg)
                if fixed != arg:
                    c["repaired_from"], arg, call = arg, fixed, f"<tool>{name} {fixed}</tool>"
                if name not in allowed:
                    c["result"] = f"error: tool {name} is not allowed here"
                else:
                    c["result"] = TOOLS[name](arg)
            else:
                c["result"] = TOOLS[name](arg) if name in TOOLS else f"error: no tool named {name}. tools: {', '.join(TOOLS)}"
            c["tool"], c["arg"] = name, arg
            transcript.append((call, c["result"]))
        return {"answer": "", "steps": steps}

    def ask(self, question: str) -> dict:
        turn = {"question": question, "rewrites": []}
        q = question
        if "context" in self.on and expand_aliases(q) != q:
            q = expand_aliases(q); turn["rewrites"].append(["context", q])
        if "memory" in self.on and rewrite_followup(q, self.memory) != q:
            q = rewrite_followup(q, self.memory); turn["rewrites"].append(["memory", q])
        turn["asked"] = q
        m = CMP.search(q) if "subagents" in self.on else None
        if m:                                                   # 6. two bounded subagents, then a comparison in code
            word, cities, subs = m.group(1), [m.group(2), m.group(3)], []
            for city in cities:
                r = self.agent(f"What is the weather in {city} right now?", "", {"ids": []}, allowed=("weather",), max_steps=2)
                deg = next((int(s["result"].split()[0]) for s in r["steps"] if s.get("tool") == "weather" and s["result"][:1].isdigit()), None)
                subs.append({"city": city, "degrees": deg, **r})
            turn["subagents"], turn["steps"] = subs, [s for r in subs for s in r["steps"]]
            (a, b) = subs
            if a["degrees"] is None or b["degrees"] is None:
                turn["answer"] = "I could not get the weather for " + " and ".join(s["city"] for s in subs if s["degrees"] is None) + "."
            elif a["degrees"] == b["degrees"]:
                turn["answer"] = f"It is {a['degrees']} degrees in both {a['city']} and {b['city']}."
            else:
                hi, lo = (a, b) if (a["degrees"] > b["degrees"]) == (word in ("warmer", "hotter")) else (b, a)
                turn["answer"] = f"{hi['city']} is {word}: {hi['degrees']} degrees, against {lo['degrees']} in {lo['city']}."
            w = max(subs, key=lambda s: -999 if s["degrees"] is None else s["degrees"])
            self.memory = {"task": "weather", "city": w["city"], "f": w["degrees"]}
        else:
            prefix = "" if "compact" in self.on else self.history          # 4. compact: no raw history in the prompt
            cache = getattr(self, "_cache", None) or {"ids": []}
            self._cache = cache
            r = self.agent(q, prefix, cache)
            turn["answer"], turn["steps"] = r["answer"], r["steps"]
            for s in r["steps"]:                                       # 5. memory: what a follow-up may need
                if s.get("tool") == "weather" and s["result"][:1].isdigit():
                    self.memory = {"task": "weather", "city": s["arg"], "f": int(s["result"].split()[0])}
                elif s.get("tool") == "celsius":
                    self.memory = {"task": "celsius", "city": self.memory.get("city"), "f": int(s["arg"]) if re.fullmatch(r"-?\d+", s["arg"]) else None}
            self.history += r["steps"][-1]["prompt"][len(prefix):] + " " + r["answer"] + "<|end|>"
        turn["memory"] = dict(self.memory)
        turn["plain"] = sum(s["plain"] for s in turn["steps"])
        turn["cached"] = sum(s["cached"] for s in turn["steps"])
        turn["max_prompt"] = max(s["n_prompt"] for s in turn["steps"])
        self.transcript.append(turn)
        return turn


def run(questions=DEMO, on=PARTS, client=None) -> list[dict]:
    s = Session(client, on)
    return [s.ask(q) for q in questions]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("questions", nargs="*", default=DEMO)
    ap.add_argument("--off", nargs="*", default=[], choices=PARTS)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    turns = run(a.questions, [p for p in PARTS if p not in a.off])
    if a.json:
        print(json.dumps(turns, indent=1)); return
    for t in turns:
        print(f"you:   {t['question']}")
        for part, q in t["rewrites"]:
            print(f"       [{part}] -> {q}")
        for s in t["steps"]:
            print(f"       model ({s['n_prompt']} tokens in): {s['reply']}" + (f"  -> {s['result']}" if "result" in s else ""))
        print(f"agent: {t['answer']}\n       positions computed: {t['plain']} without a cache, {t['cached']} with one\n")


if __name__ == "__main__":
    main()
