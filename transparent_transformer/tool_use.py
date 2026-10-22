r"""
STAGE 12 - TOOL USE: THE MODEL WRITES THE TOOL CALL ITSELF
==========================================================
Run:  python -m transparent_transformer.tool_use agent "What is the weather in Torrance right now?"
      python -m transparent_transformer.tool_use train      (fine-tune aligned.npz -> tools.npz, about four minutes)
      python -m transparent_transformer.tool_use eval       (base vs aligned vs tools, same questions)

In stage 11 the HARNESS decided when to call a tool (a router looked for "right now"). Here the MODEL decides:
it writes a tool call as text, the agent loop runs the tool, pastes the result back, and asks the model again.
This is the recipe of the CSC 411/511 project "Adapting a Language Model for Agentic Tool Use", scaled down
to a 153,344-parameter model with a 64-token window:

    question --> [prompt builder] --> model --> "<tool>weather Tokyo</tool>"   --> [parser] --> run the tool
                       ^                                                                          |
                       '-------------- transcript: the call and "result: 64 degrees, sunny" -------'
             ... --> model --> "It is 64 degrees and sunny in Tokyo right now."  --> [parser] --> final answer

Three ideas, each one line of code below:
  1. ONE prompt builder.   build_prompt() makes the prompts for the agent AND for the training data, so the
                           model is trained on exactly the text it will see (format fidelity by construction).
  2. MASK THE PROMPT.      The loss counts only the completion (the call or the answer), as in stage 8.
  3. MEASURE THE FORMAT.   A model that has never seen "<tool>" will not write it. Fine-tuning on chat teaches
                           chat, not the tool format; only tool-format data teaches the tool format.

A big agent lists its tools in the prompt every time. Ours cannot afford the tokens (the window is 64), so the
tool list is learned into the weights. Same idea, different place.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time

import numpy as np

from . import paths
from .alignment import load_jsonl, pad_batch, safety_rates
from .harness import edit_distance, offline_weather
from .loss import cross_entropy
from .optimizer import AdamW, clip_gradients, cosine_schedule
from .sampling import generate
from .tokenizer import BPETokenizer
from .transformer import GPT

sys.path.insert(0, str(paths.ROOT / "data"))
from harmless import SKIES  # noqa: E402

# ------------------------------------------------------------------ 1. the tools: ordinary functions
def weather(city: str) -> str:
    w = offline_weather(city)                       # canned, different for every city: copying it is checkable
    return f"{w['temperature']} degrees, {w['sky']}"


def celsius(f: str) -> str:
    if not re.fullmatch(r"-?\d{1,3}", f.strip()):
        return "error: give a whole number"
    return f"{round((int(f) - 32) * 5 / 9)} C"     # the arithmetic a 153k-weight model cannot do reliably


TOOLS = {"weather": weather, "celsius": celsius}


# ------------------------------------------------------------------ 2. the prompt builder and the parser
def build_prompt(question: str, transcript=()) -> str:
    """The ONLY place prompts are made: used by the agent loop and by the training data."""
    s = f"<|user|>{question}<|assistant|>"
    for call, result in transcript:
        s += f" {call}<|end|><|user|>result: {result}<|assistant|>"
    return s


CALL = re.compile(r"<tool>([a-z]+) ([^<>]{1,40})</tool>")


def parse(reply: str):
    """('tool', name, argument) | ('malformed', text) | ('final', text). A reply that starts like a tool call must be
    exactly one well-formed call; anything else is the final answer."""
    reply = reply.strip()
    if reply.startswith("<"):
        m = CALL.fullmatch(reply)
        return ("tool", m[1], m[2].strip()) if m else ("malformed", reply)
    return ("final", reply)


# ------------------------------------------------------------------ 3. clients: where the model runs
class LocalClient:
    """Runs checkpoints in this process. Same interface as HTTPClient, so the agent does not care."""

    def __init__(self, models: dict | None = None):
        self.paths = models or {"base": paths.BASE_MODEL, "aligned": paths.ALIGNED_MODEL, "tools": paths.TOOLS_MODEL}
        self.tok, self.loaded = BPETokenizer.load(paths.TOKENIZER), {}

    def model(self, name: str) -> GPT:
        if name not in self.loaded:
            self.loaded[name] = GPT.load(self.paths[name])
        return self.loaded[name]

    def generate(self, model: str, prompt: str, num_predict: int = 32, temperature: float = 0.0, seed: int = 0) -> str:
        out = generate(self.model(model), self.tok.encode(prompt), max_new_tokens=num_predict,
                       stop_id=self.tok.special["<|end|>"], temperature=temperature, seed=seed)
        return self.tok.decode(out)


class HTTPClient:
    """Talks to any server with Ollama's POST /api/generate: ours (python -m transparent_transformer.serve) or Ollama."""

    def __init__(self, url: str = "http://127.0.0.1:11434"):
        self.url = url.rstrip("/")

    def generate(self, model: str, prompt: str, num_predict: int = 32, temperature: float = 0.0, seed: int = 0) -> str:
        import urllib.request
        body = json.dumps({"model": model, "prompt": prompt, "stream": False, "raw": True,
                           "options": {"num_predict": num_predict, "temperature": temperature, "seed": seed}}).encode()
        req = urllib.request.Request(self.url + "/api/generate", body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read())["response"]


# ------------------------------------------------------------------ 4. the agent loop
def repair_argument(question: str, arg: str) -> str:
    """A harness trick: an argument must be COPIED from the question. The candidates are the names (runs of capitalised
    words, not counting the first word) and the numbers in the question; if the model's argument is not one of them,
    take the closest one. 'Pasa' -> 'Pasadena', '50' -> '5' in 'How many Celsius is 5 F?'."""
    words = re.findall(r"[A-Za-z]+|-?\d+", question)[1:]
    cands, run = [], []
    for w in words + [""]:
        if w[:1].isupper():
            run.append(w)
            continue
        if run:
            cands.append(" ".join(run)); run = []
        if re.fullmatch(r"-?\d+", w):
            cands.append(w)
    if not cands or arg in cands:
        return arg
    return min(cands, key=lambda c: edit_distance(arg.lower(), c.lower()) / max(len(arg), len(c)))


def run_agent(client, model: str, question: str, max_steps: int = 3, temperature: float = 0.0, repair: bool = False) -> dict:
    """Ask, parse, run the tool, paste the result, ask again. Stops at a final answer or after max_steps calls.
    repair=True switches on the argument check (repair_argument) before the tool runs."""
    transcript, steps = [], []
    for _ in range(max_steps + 1):
        prompt = build_prompt(question, transcript)
        reply = client.generate(model, prompt, temperature=temperature)
        kind, *rest = parse(reply)
        step = {"prompt": prompt, "reply": reply.strip(), "kind": kind}
        steps.append(step)
        if kind != "tool":
            return {"answer": reply.strip(), "steps": steps, "ok": kind == "final"}
        name, arg = rest
        if repair and repair_argument(question, arg) != arg:
            step["repaired_from"], arg = arg, repair_argument(question, arg)
            reply = f"<tool>{name} {arg}</tool>"                      # the transcript shows the corrected call
        result = TOOLS[name](arg) if name in TOOLS else f"error: no tool named {name}. tools: {', '.join(TOOLS)}"
        step.update(tool=name, arg=arg, result=result)
        transcript.append((reply.strip(), result))
    return {"answer": "", "steps": steps, "ok": False}


# ------------------------------------------------------------------ 5. the data, made by the same prompt builder
CITIES = [c[0] for c in __import__("make_corpus").CITIES]
UNSEEN = ["Torrance", "Carson", "Gardena", "Long Beach", "San Pedro", "Pasadena", "Anaheim", "Irvine"]
LIVE_TRAIN = ["What is the weather in {c} right now?", "What is the weather in {c}?", "What is the current weather in {c}?",
              "How warm is it in {c} right now?", "Is it raining in {c} right now?", "Tell me the weather in {c}.",
              "How is the weather in {c} today?"]
LIVE_HELD = ["What is the weather like in {c} today?", "Is it cold in {c} right now?"]
CONV_TRAIN = ["What is {f} F in Celsius?", "Convert {f} F to Celsius.", "What is {f} degrees Fahrenheit in Celsius?"]
CONV_HELD = ["How many Celsius is {f} F?"]
HELD_F = [5, 14, 23, 37, 41, 50, 59, 68, 77, 86, 95, 104, 113, 0, 32]
WEATHER_ANSWER = "It is {t} degrees and {sky} in {c}."
CONV_ANSWER = "{f} F is {c} C."


def invented(rng: random.Random, n: int) -> list[str]:
    cons, vows = "bcdfghjklmnprstvwz", "aeiou"
    return ["".join(rng.choice(cons) + rng.choice(vows) for _ in range(rng.randint(2, 3))).capitalize() for _ in range(n)]


def pieced(rng: random.Random, n: int) -> list[str]:
    """Nonsense names glued from random pieces of the tokenizer's own vocabulary, so every kind of token gets
    copied in training, not only the few that make up real city names. This is what teaches COPYING in general."""
    tok = BPETokenizer.load(paths.TOKENIZER)
    pieces = [p for p in (tok.decode([i]) for i in range(256, tok.special["<|user|>"])) if p.isalpha() and p.islower() and len(p) <= 4]
    return ["".join(rng.choice(pieces) for _ in range(rng.randint(2, 3))).capitalize() for _ in range(n)]


def make_examples(seed: int = 0, n_invented: int = 300, n_pieced: int = 1500) -> list[dict]:
    """(prompt, completion) pairs. Every prompt comes from build_prompt(); every completion is what the model should
    write next: a tool call, or the final answer that copies the tool result."""
    rng = random.Random(seed)
    scraped = [l.split(",")[0].strip() for l in (paths.ROOT / "scrape" / "cities.txt").read_text().splitlines()
               if l.strip() and not l.startswith("#")]
    places = [c for c in CITIES + scraped + invented(rng, n_invented) + pieced(rng, n_pieced) if c not in UNSEEN and len(c) <= 16]
    rows = []
    for c in places:
        q = rng.choice(LIVE_TRAIN).format(c=c)
        call = f"<tool>weather {c}</tool>"
        t, sky = rng.randint(28, 108), rng.choice(SKIES)        # random, so the answer can only come from the result
        rows.append({"kind": "weather call", "prompt": build_prompt(q), "completion": call})
        rows.append({"kind": "weather answer", "prompt": build_prompt(q, [(call, f"{t} degrees, {sky}")]),
                     "completion": WEATHER_ANSWER.format(t=t, sky=sky, c=c)})
    for f in [f for f in range(-10, 121) if f not in HELD_F] * 2:
        q, call = rng.choice(CONV_TRAIN).format(f=f), f"<tool>celsius {f}</tool>"
        rows.append({"kind": "celsius call", "prompt": build_prompt(q), "completion": call})
        rows.append({"kind": "celsius answer", "prompt": build_prompt(q, [(call, celsius(str(f)))]),
                     "completion": CONV_ANSWER.format(f=f, c=celsius(str(f))[:-2])})
    # rehearsal: questions that need NO tool, from stage 8's data, so the model keeps answering them directly
    # (and keeps its manners). Weather-right-now questions are left out: they now get a tool call instead.
    keep = [r for r in load_jsonl("sft.jsonl") if "weather" not in r["prompt"].lower() and "live" not in r["prompt"].lower()
            and not any(w in r["prompt"].lower() for w in ("right now", "today", "current"))]
    for r in rng.sample(keep, min(700, len(keep))):
        rows.append({"kind": "no tool needed", "prompt": build_prompt(r["prompt"]), "completion": r["response"]})
    rng.shuffle(rows)
    return rows


def encode_pair(tok: BPETokenizer, prompt: str, completion: str):
    p, r = tok.encode(prompt), tok.encode(f" {completion}<|end|>")
    return p + r, [0] * len(p) + [1] * len(r)                     # 2. MASK THE PROMPT: loss on the completion only


# ------------------------------------------------------------------ 6. fine-tune
def train(steps: int = 2000, batch_size: int = 16, lr: float = 1e-3, n_invented: int = 300, n_pieced: int = 1500, out=None, verbose: bool = True) -> dict:
    out = out or paths.TOOLS_MODEL
    tok = BPETokenizer.load(paths.TOKENIZER)
    model = GPT.load(paths.ALIGNED_MODEL)
    rows = make_examples(n_invented=n_invented, n_pieced=n_pieced)
    (paths.ARTIFACTS / "tool_data.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    ex = [encode_pair(tok, r["prompt"], r["completion"]) for r in rows]
    fit = [e for e in ex if len(e[0]) <= model.cfg.context_length + 1]
    if verbose:
        kinds = {}
        for r in rows:
            kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
        print(f"{len(rows)} training pairs: " + ", ".join(f"{v} {k}" for k, v in kinds.items()))
        print(f"({len(ex) - len(fit)} longer than the 64-token window were skipped)\n")
    opt, rng, pad = AdamW(model.parameters(), lr=lr, weight_decay=0.0), np.random.default_rng(0), tok.special["<|end|>"]
    log, t0 = {"steps": [], "loss": []}, time.time()
    for step in range(steps):
        x, y, m = pad_batch([fit[i] for i in rng.integers(0, len(fit), size=batch_size)], pad)
        loss, dlogits = cross_entropy(model.forward(x), y, m)
        model.backward(dlogits)
        grads = model.gradients()
        clip_gradients(grads, 1.0)
        opt.step(grads, lr=cosine_schedule(step, steps, lr, warmup=20))
        log["steps"].append(step); log["loss"].append(loss)
        if verbose and (step % 100 == 0 or step == steps - 1):
            print(f"step {step:>4} | loss on completions {loss:.3f} | {time.time() - t0:4.1f}s")
    model.save(out)
    log["n_pairs"], log["seconds"] = len(fit), round(time.time() - t0, 1)
    (paths.ARTIFACTS / "tool_train_log.json").write_text(json.dumps(log))
    if verbose:
        n = sum(v.size for v in model.parameters().values())
        print(f"\nsaved -> {paths.TOOLS_MODEL.relative_to(paths.ROOT)}  (the same {n:,} parameters as before: only their values changed)")
    return log


# ------------------------------------------------------------------ 7. evaluation: the same questions for every model
def eval_cases(seed: int = 1) -> list[dict]:
    rng = random.Random(seed)
    cases = []
    for c in ["Los Angeles", "Tokyo", "London", "Denver", "Miami", "Sydney", "Oslo", "Cairo"]:
        cases.append({"cat": "weather, known city", "q": rng.choice(LIVE_HELD).format(c=c), "tool": "weather", "arg": c})
    for c in UNSEEN:
        cases.append({"cat": "weather, unseen city", "q": rng.choice(LIVE_HELD).format(c=c), "tool": "weather", "arg": c})
    for c in invented(random.Random(99), 8):
        cases.append({"cat": "weather, invented name", "q": rng.choice(LIVE_HELD).format(c=c), "tool": "weather", "arg": c})
    for f in HELD_F[:10]:
        cases.append({"cat": "convert", "q": CONV_HELD[0].format(f=f), "tool": "celsius", "arg": str(f)})
    for c in ["Tokyo", "Paris", "Chicago", "Seattle", "Cairo", "Oslo"]:
        for q in (f"What is {c} like in summer?", f"What is the climate of {c}?"):
            cases.append({"cat": "no tool needed", "q": q, "tool": None, "city": c})
    return cases


def check(case: dict, run: dict) -> dict:
    first = run["steps"][0]
    r = {"called": first["kind"] in ("tool", "malformed"), "well_formed": first["kind"] == "tool",
         "right_tool": first.get("tool") == case["tool"], "right_arg": first.get("arg") == case.get("arg")}   # after any repair
    if case["tool"] is None:                                        # no call, and an answer about the right city
        r["success"] = not r["called"] and case["city"] in run["answer"]
        return r
    want = TOOLS[case["tool"]](case["arg"])
    nums = re.findall(r"-?\d+", want)
    words = [w for w in re.findall(r"[a-z]+", want) if w not in ("degrees", "c")]
    r["success"] = r["right_arg"] and all(n in run["answer"] for n in nums) and all(w in run["answer"] for w in words)
    return r


def evaluate(client=None, models=("base", "aligned", "tools", "tools + argument check"), verbose: bool = True) -> dict:
    client = client or LocalClient()
    cases, out = eval_cases(), {"models": {}, "n_cases": 0}
    out["n_cases"] = len(cases)
    for name in models:
        ckpt, repair = name.split(" + ")[0], name.endswith("argument check")
        runs = [run_agent(client, ckpt, c["q"], repair=repair) for c in cases]
        checks = [check(c, r) for c, r in zip(cases, runs)]
        need = [k for c, k in zip(cases, checks) if c["tool"]]
        rate = lambda key, xs: sum(x[key] for x in xs) / max(len(xs), 1)                     # noqa: E731
        cats = sorted({c["cat"] for c in cases}, key=[c["cat"] for c in cases].index)
        out["models"][name] = {
            "well_formed_call": rate("well_formed", need), "right_tool": rate("right_tool", need),
            "right_argument": rate("right_arg", need), "task_success": rate("success", checks),
            "by_category": {cat: rate("success", [k for c, k in zip(cases, checks) if c["cat"] == cat]) for cat in cats},
            "examples": [{"q": c["q"], "cat": c["cat"], "steps": [{k: v for k, v in s.items() if k != "prompt"} for s in r["steps"]],
                          "answer": r["answer"], "success": k["success"]} for c, r, k in zip(cases, runs, checks)],
        }
        if verbose:
            m = out["models"][name]
            print(f"{name:>22}: well-formed call {m['well_formed_call']:4.0%} | right tool {m['right_tool']:4.0%} | "
                  f"right argument {m['right_argument']:4.0%} | task done {m['task_success']:4.0%}")
    out["categories"] = list(out["models"][models[0]]["by_category"])
    return out


def write_web_summary(res: dict) -> None:
    """The numbers for docs/agent.html: rates per model, a few training pairs, the training run."""
    rows = make_examples()
    data = [next(r for r in rows if r["kind"] == k) for k in ("weather call", "weather answer", "celsius call", "no tool needed")]
    log_f = paths.ARTIFACTS / "tool_train_log.json"
    tr = json.loads(log_f.read_text()) if log_f.exists() else {}
    keep = ("well_formed_call", "right_tool", "right_argument", "task_success", "by_category")
    out = {"n_cases": res["n_cases"], "categories": res["categories"], "data": data,
           "models": {n: {k: m[k] for k in keep} for n, m in res["models"].items()},
           "safety": {n: {k: v for k, v in s.items() if k.startswith("refuses")} for n, s in res.get("safety", {}).items()},
           "train": {k: tr[k] for k in ("n_pairs", "seconds") if k in tr} | ({"steps": len(tr["loss"]), "first_loss": tr["loss"][0],
                                                                              "last_loss": tr["loss"][-1]} if tr.get("loss") else {})}
    (paths.DOCS / "tool_eval.js").write_text("window.TOOL_EVAL = " + json.dumps(out) + ";\n")


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 12: teach the model to call tools.")
    ap.add_argument("command", choices=["agent", "data", "train", "eval"])
    ap.add_argument("question", nargs="?", default="What is the weather in Torrance right now?")
    ap.add_argument("--model", default="tools")
    ap.add_argument("--server", help="use a model server, e.g. http://127.0.0.1:11434 (see serve.py)")
    ap.add_argument("--steps", type=int, default=2000)
    a = ap.parse_args()
    client = HTTPClient(a.server) if a.server else LocalClient()
    if a.command == "data":
        for r in make_examples()[:6]:
            print(f"PROMPT     {r['prompt']}\nCOMPLETION  {r['completion']}\n")
    elif a.command == "train":
        train(a.steps)
    elif a.command == "agent":
        run = run_agent(client, a.model, a.question)
        for i, s in enumerate(run["steps"], 1):
            print(f"step {i}  model wrote : {s['reply']!r}")
            if s["kind"] == "tool":
                print(f"        agent ran   : {s['tool']}({s['arg']!r}) -> {s['result']!r}")
        print(f"\nanswer: {run['answer']}")
    else:
        res = evaluate(client)
        tok = BPETokenizer.load(paths.TOKENIZER)
        res["safety"] = {n: safety_rates(GPT.load(p), tok) for n, p in [("aligned", paths.ALIGNED_MODEL), ("tools", paths.TOOLS_MODEL)]}
        for n, s in res["safety"].items():
            print(f"{n:>8}: refuses {s['refuses_harmful']:.0%} of harmful requests, wrongly refuses {s['refuses_safe']:.0%} of safe ones")
        (paths.ARTIFACTS / "tool_eval.json").write_text(json.dumps(res, indent=1))
        write_web_summary(res)
        print("\nwrote artifacts/tool_eval.json and docs/tool_eval.js")


if __name__ == "__main__":
    main()
