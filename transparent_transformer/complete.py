"""
A REAL MODEL THAT FINISHES YOUR SENTENCES, BEHIND A SMALL LOCAL SERVER
======================================================================
The course's lesson model (153,344 parameters) only knows weather chat. To complete any sentence or answer any
question with valid results you need a model that read trillions of words. SmolLM2-360M-Instruct (Hugging Face,
2024, Apache 2.0) is one of the smallest that does. This file runs it with the course's own NumPy code
(open_model.py: RMSNorm, RoPE, grouped-query attention, SwiGLU, a key/value cache), and serves it to the website's
"Finish my sentence" page with every token's chance and its five runners-up, so the page can show why each word won.

    python -m transparent_transformer.open_model fetch HuggingFaceTB/SmolLM2-360M-Instruct      # once, about 720 MB
    python -m transparent_transformer.complete serve                                            # http://127.0.0.1:8765
    python -m transparent_transformer.complete ask "The capital of France is" --mode complete
    python -m transparent_transformer.complete bench                                            # tokens per second here
    python -m transparent_transformer.complete serve --model models/SmolLM2-360M-Instruct --model models/SmolLM2-1.7B-Instruct --lowmem

Two modes
    complete   the text is continued as it is: no chat template, the model just predicts what comes next
    answer     the text is a question, wrapped in the model's own chat template; the reply is the answer

Endpoints (JSON; the page at docs/learn/complete.html calls them)
    GET  /api/info        model name, parameter count, shape (and "models": every loaded one)
    POST /api/complete    {"text", "mode", "model", "max_new", "temperature", "top_k", "seed", "until": "sentence"} -> first {"prompt_tokens",
                          "pieces"}, then one JSON line per token: {"id", "piece", "p", "top": [[piece, p], ...5],
                          "entropy", "att": [[position, weight], ...4], "first", "ms"}, then {"done": true, ...}
Nothing is sent anywhere: the server listens on 127.0.0.1 only.
"""
from __future__ import annotations

import argparse
import http.server
import json
import re
import sys
import threading
import time
from pathlib import Path

import numpy as np

from .hf_tokenizer import HFTokenizer
from .open_model import MODELS, OpenModel

DEFAULT = MODELS / "SmolLM2-360M-Instruct"
PORT = 8765


SENTENCE_END = re.compile(r"[.!?][\"')\]]*\s*$")


def sentence_done(said: str) -> bool:
    """True once the generated text ends a sentence: it ends with . ! or ? (perhaps with a closing quote or bracket),
    or it has words and then a line break. A full stop right after a digit is a decimal point ("3.14"), not an end."""
    t = said.rstrip(" ")
    if "\n" in said and said.strip() and said.endswith("\n"):
        return True
    m = SENTENCE_END.search(t)
    if not m or not any(ch.isalpha() for ch in t):
        return False
    return not (t[m.start()] == "." and m.start() > 0 and t[m.start() - 1].isdigit())


def looked_back(cap: dict, k: int = 4) -> dict:
    """Where the last position looked while its scores were made: its attention row, averaged over every head of
    every block. Position 0 is reported apart ("first"): models of this kind park much of their attention on the
    first token, a so-called attention sink, so the k strongest of the others are the readable part ("att")."""
    rows = [layer["A"][:, -1, :] for layer in cap["layers"]]        # each (heads, positions so far)
    a = np.mean([r.mean(0) for r in rows], axis=0).astype(np.float64)
    order = [int(j) for j in np.argsort(-a[1:])[:k] + 1]
    return {"att": [[j, float(a[j])] for j in order], "first": float(a[0])}


class Completer:
    """One loaded open model and its tokenizer, generating token by token with the chances recorded."""

    def __init__(self, folder: str | Path = DEFAULT, lowmem: bool = False):
        folder = Path(folder)
        if not (folder / "config.json").exists():
            raise SystemExit(f"No model in {folder}. Download one first (about 720 MB):\n"
                             "  python -m transparent_transformer.open_model fetch HuggingFaceTB/SmolLM2-360M-Instruct")
        self.model, self.tok = OpenModel(folder, lowmem=lowmem), HFTokenizer.load(folder)
        self.lock = threading.Lock()                    # one generation at a time: the model holds one cache

    def warm(self) -> None:
        """Load every weight now (float32 unless lowmem), so the first request is not the one that waits for the disk."""
        for name in self.model.raw:                       # touching every number also reads it from disk now
            float(self.model.w(name).sum()) if not self.model.lowmem else None

    def info(self) -> dict:
        c, n = self.model.cfg, self.model.cfg.n_params()
        return {"name": c.name, "params": n["total"], "layers": c.n_layers, "width": c.d, "heads": c.n_heads,
                "kv_heads": c.n_kv_heads, "vocab": c.vocab_size, "context": c.max_pos}

    def prompt_ids(self, text: str, mode: str) -> list[int]:
        if mode == "answer":
            return self.tok.encode(self.tok.chat_prompt([{"role": "user", "content": text}]))
        if mode != "complete":
            raise ValueError(f"mode must be 'complete' or 'answer', not {mode!r}")
        return self.tok.encode(text)

    def steps(self, text: str, mode: str = "complete", max_new: int = 40, temperature: float = 0.0,
              top_k: int | None = None, seed: int = 0, until: str | None = None):
        """Yield one record per new token: the token, its chance, the five likeliest tokens and the entropy (nats).
        Chances are the plain softmax of the scores (temperature 1), whatever temperature picks the token.
        until="sentence" stops after the token that ends the first sentence (its record has "end": "sentence")."""
        m, rng = self.model, np.random.default_rng(seed)
        ids = self.prompt_ids(text, mode)
        if not ids:
            raise ValueError("empty text")
        stop = set(m.cfg.eos_ids) | {i for i in (self.tok.token_id("<|im_end|>"), self.tok.token_id("<|endoftext|>")) if i is not None}
        cache, t0, cap, said = m.new_cache(), time.perf_counter(), {}, ""
        logits = m.forward(ids, cache, capture=cap)[-1].astype(np.float64)
        yield {"prompt_tokens": len(ids), "pieces": [self.tok.decode([i]) for i in ids], "ms": round(1000 * (time.perf_counter() - t0), 1)}
        for _ in range(max(1, min(int(max_new), 200))):
            look = looked_back(cap)
            t0 = time.perf_counter()
            z = logits - logits.max()
            p = np.exp(z) / np.exp(z).sum()
            if temperature <= 0:
                tok = int(np.argmax(logits))
            else:
                q = np.exp(z / temperature)
                if top_k:
                    q[np.argsort(-q)[top_k:]] = 0
                tok = int(rng.choice(len(q), p=q / q.sum()))
            top = np.argsort(-p)[:5]
            rec = {"id": tok, "piece": self.tok.decode([tok]), "p": float(p[tok]),
                   "top": [[self.tok.decode([int(k)]), float(p[k])] for k in top],
                   "entropy": float(-(p * np.log(p + 1e-300)).sum()), "stop": tok in stop, **look}
            said += rec["piece"]
            if tok in stop or (until == "sentence" and sentence_done(said)):
                if tok not in stop:
                    rec["end"] = "sentence"
                rec["ms"] = round(1000 * (time.perf_counter() - t0), 1)
                yield rec
                return
            cap = {}
            logits = m.forward([tok], cache, capture=cap)[-1].astype(np.float64)
            rec["ms"] = round(1000 * (time.perf_counter() - t0), 1)
            yield rec


def make_handler(cs):
    """cs: one Completer, or several (the first is the default; a request picks one by "model")."""
    cs = cs if isinstance(cs, (list, tuple)) else [cs]
    by = {c.info()["name"]: c for c in cs}

    class Handler(http.server.BaseHTTPRequestHandler):
        def _head(self, code=200, kind="application/json"):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Access-Control-Allow-Private-Network", "true")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()

        def do_OPTIONS(self):
            self._head(204)

        def do_GET(self):
            if self.path.rstrip("/") == "/api/info":
                self._head()
                self.wfile.write(json.dumps({**cs[0].info(), "models": [c.info() for c in cs]}).encode())
            else:
                self._head(404)
                self.wfile.write(b'{"error": "try /api/info or POST /api/complete"}')

        def do_POST(self):
            if self.path.rstrip("/") != "/api/complete":
                self._head(404)
                return
            try:
                req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                name = req.get("model") or next(iter(by))
                if name not in by:
                    raise ValueError(f"unknown model {name!r}; loaded: {', '.join(by)}")
                c = by[name]
                text = str(req.get("text", ""))[:2000]
                if not text.strip() or not c.prompt_ids(text, req.get("mode", "complete")):
                    raise ValueError("empty text")
                gen = c.steps(text, req.get("mode", "complete"), int(req.get("max_new", 40)), float(req.get("temperature", 0)),
                              int(req["top_k"]) if req.get("top_k") else None, int(req.get("seed", 0)),
                              "sentence" if req.get("until") == "sentence" else None)
            except (ValueError, TypeError) as e:
                self._head(400)
                self.wfile.write(json.dumps({"error": str(e)}).encode())
                return
            self._head(200, "application/x-ndjson")
            n, t0 = 0, time.perf_counter()
            with c.lock:
                try:
                    for rec in gen:
                        n += "id" in rec
                        self.wfile.write((json.dumps(rec) + "\n").encode())
                        self.wfile.flush()
                    secs = time.perf_counter() - t0
                    self.wfile.write((json.dumps({"done": True, "tokens": n, "seconds": round(secs, 3),
                                                  "tokens_per_s": round(n / secs, 2) if secs else None}) + "\n").encode())
                except (BrokenPipeError, ConnectionResetError):      # the page stopped reading: stop generating
                    pass

        def log_message(self, fmt, *args):
            sys.stderr.write("%s\n" % (fmt % args))
    return Handler


def serve(c, port: int = PORT) -> http.server.ThreadingHTTPServer:
    return http.server.ThreadingHTTPServer(("127.0.0.1", port), make_handler(c))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Finish sentences and answer questions with a real open model, in NumPy")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("serve", "ask", "bench"):
        s = sub.add_parser(name)
        s.add_argument("--model", action="append", help="a model folder; give it twice or more to serve several (the first is the default)")
        s.add_argument("--lowmem", action="store_true")
        if name == "serve":
            s.add_argument("--port", type=int, default=PORT)
        if name == "ask":
            s.add_argument("text")
            s.add_argument("--mode", choices=["complete", "answer"], default="answer")
            s.add_argument("--max-new", type=int, default=60)
            s.add_argument("--temperature", type=float, default=0.0)
            s.add_argument("--sentence", action="store_true", help="stop at the end of the first sentence")
    a = ap.parse_args(argv)
    t0 = time.time()
    cs = [Completer(f, a.lowmem) for f in (a.model or [str(DEFAULT)])]
    for x in cs:
        info = x.info()
        print(f"{info['name']}: {info['params'] / 1e6:.0f} million parameters", file=sys.stderr)
    print(f"loaded in {time.time() - t0:.1f} s", file=sys.stderr)
    c = cs[0]
    t0 = time.time()
    for x in cs:
        x.warm()
    print(f"weights ready in {time.time() - t0:.1f} s", file=sys.stderr)
    if a.cmd == "serve":
        srv = serve(cs, a.port)
        print(f"Listening on http://127.0.0.1:{a.port}  (open learn/complete.html; Ctrl+C to stop)", file=sys.stderr)
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
    elif a.cmd == "ask":
        n, t1 = 0, time.perf_counter()
        for rec in c.steps(a.text, a.mode, a.max_new, a.temperature, until="sentence" if a.sentence else None):
            if "id" in rec and not rec["stop"]:
                n += 1
                print(rec["piece"], end="", flush=True)
        print(f"\n[{n} tokens, {n / (time.perf_counter() - t1):.1f} tokens/s]", file=sys.stderr)
    else:
        for text, mode in [("The capital of France is", "complete"), ("Why is the sky blue?", "answer")]:
            recs = list(c.steps(text, mode, 32))
            ms = [r["ms"] for r in recs if "id" in r]
            print(f"{mode:8s} {len(ms)} tokens, first {recs[0]['ms']:.0f} ms for the prompt, then {1000 / np.median(ms):.1f} tokens/s "
                  f"(median {np.median(ms):.0f} ms per token)")


if __name__ == "__main__":
    main()
