"""
A MODEL SERVER WITH OLLAMA'S API
================================
Run:  python -m transparent_transformer.serve                              (base, sft, aligned, tools on port 11434)
      python -m transparent_transformer.serve --model base=artifacts/base.npz --model tools=artifacts/tools.npz

Then any program that speaks Ollama's API can use our model, including the agent in tool_use.py:

    curl -s localhost:11434/api/generate -d '{"model": "tools", "prompt": "<|user|>Is it cold in Oslo right now?<|assistant|>", "stream": false}'
    python -m transparent_transformer.tool_use agent "Is it cold in Oslo right now?" --server http://127.0.0.1:11434

Same idea as serve_model.py in the CSC 411/511 project: the model is a function behind an HTTP endpoint, and the
agent is a separate program that calls it. Swapping the model (base, aligned, tools) is one field in the request.

Endpoints
    GET  /api/tags        the loaded models
    POST /api/generate    {"model", "prompt", "stream", "options": {"num_predict", "temperature", "seed"}}
                          The prompt is used as raw text (our chat template, written by the caller).
                          An empty "model" means the first one; an unknown name is a 404 that lists the loaded ones.
"""
from __future__ import annotations

import argparse
import functools
import http.server
import json
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import paths
from .sampling import sample_next
from .tokenizer import BPETokenizer
from .transformer import GPT


def default_models() -> dict[str, Path]:
    named = {"base": paths.BASE_MODEL, "sft": paths.SFT_MODEL, "aligned": paths.ALIGNED_MODEL, "tools": paths.TOOLS_MODEL}
    return {k: v for k, v in named.items() if v.exists()}


class ModelServer:
    """Holds named checkpoints (loaded on first use) and answers /api/generate and /api/tags requests."""

    def __init__(self, models: dict[str, Path] | None = None):
        self.paths = dict(models or default_models())
        self.tok, self.loaded, self.lock = BPETokenizer.load(paths.TOKENIZER), {}, threading.Lock()

    def model(self, name: str) -> GPT:
        with self.lock:
            if name not in self.loaded:
                self.loaded[name] = GPT.load(self.paths[name])
            return self.loaded[name]

    def tags(self) -> dict:
        return {"models": [{"name": n, "model": n, "size": p.stat().st_size, "details": {"format": "npz", "family": "transparent-gpt"}}
                           for n, p in self.paths.items()]}

    def resolve(self, name: str | None):
        """(name, None) or (None, error message)."""
        if not name:
            return next(iter(self.paths), None), None
        name = name.split(":")[0]                                   # accept Ollama-style "tools:latest"
        if name in self.paths:
            return name, None
        return None, f"model '{name}' not loaded. have: {', '.join(self.paths)}"

    def stream(self, body: dict):
        """Yields (token text, done-record or None) one token at a time: the same loop as stage 9."""
        name, err = self.resolve(body.get("model"))
        if err:
            raise KeyError(err)
        o = body.get("options") or {}
        model, ids = self.model(name), self.tok.encode(body.get("prompt", ""))
        n = int(o.get("num_predict", 64))
        n = 256 if n < 0 else min(n, 256)
        end, ctx, rng = self.tok.special["<|end|>"], model.cfg.context_length, np.random.default_rng(int(o.get("seed", 0)))
        window, out, t0 = list(ids), [], time.time()
        for _ in range(n):                                          # stage 9's loop, one token per yield
            logits = model.forward(np.array([window[-ctx:]]))[0, -1]
            tok, _ = sample_next(logits, float(o.get("temperature", 0.0)), o.get("top_k", 20), o.get("top_p", 0.95), rng)
            if tok == end:
                break
            window.append(tok)
            out.append(tok)
            yield self.tok.decode([tok]), None
        yield "", {"model": name, "created_at": datetime.now(timezone.utc).isoformat(), "done": True,
                   "done_reason": "stop" if len(out) < n else "length", "response": self.tok.decode(out),
                   "prompt_eval_count": len(ids), "eval_count": len(out),
                   "truncated": len(ids) + len(out) > ctx,             # the window dropped the start of the prompt
                   "total_duration": int((time.time() - t0) * 1e9)}

    def generate(self, body: dict) -> dict:
        *_, (_, done) = self.stream(body)
        return done


class Handler(http.server.SimpleHTTPRequestHandler):
    server_models: ModelServer = None                             # set by make_handler

    def log_message(self, *a):
        pass

    def send_json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def handle_model_get(self, path: str) -> bool:
        if path == "/api/tags":
            self.send_json(self.server_models.tags())
            return True
        if path == "/api/version":
            self.send_json({"version": "transparent-transformer"})
            return True
        return False

    def handle_model_post(self, path: str, body: dict) -> bool:
        if path != "/api/generate":
            return False
        ms = self.server_models
        name, err = ms.resolve(body.get("model"))
        if err:
            self.send_json({"error": err}, 404)
            return True
        if body.get("stream", True) is False:
            self.send_json(ms.generate(body))
            return True
        self.send_response(200)                                     # streaming: one JSON object per line
        self.send_header("Content-Type", "application/x-ndjson")
        self.end_headers()
        for piece, done in ms.stream(body):
            rec = done or {"model": name, "response": piece, "done": False}
            self.wfile.write((json.dumps(rec) + "\n").encode())
            self.wfile.flush()
        return True

    def do_GET(self):
        if not self.handle_model_get(self.path.split("?")[0]):
            self.send_json({"error": "unknown endpoint"}, 404)

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        try:
            body = json.loads(self.rfile.read(n) or b"{}")
        except json.JSONDecodeError:
            return self.send_json({"error": "body is not JSON"}, 400)
        if not self.handle_model_post(self.path, body):
            self.send_json({"error": "unknown endpoint"}, 404)


def make_server(port: int = 11434, models: dict | None = None, host: str = "127.0.0.1"):
    handler = type("BoundHandler", (Handler,), {"server_models": ModelServer(models)})
    return http.server.ThreadingHTTPServer((host, port), functools.partial(handler, directory=str(paths.DOCS)))


def main() -> None:
    ap = argparse.ArgumentParser(description="Serve the checkpoints with Ollama's /api/generate.")
    ap.add_argument("--model", action="append", default=[], metavar="NAME=PATH", help="repeatable; default: every checkpoint in artifacts/")
    ap.add_argument("--port", type=int, default=11434)
    a = ap.parse_args()
    models = {k: Path(v) for k, v in (m.split("=", 1) for m in a.model)} or None
    srv = make_server(a.port, models)
    print(f"serving {', '.join(models or default_models())} on http://127.0.0.1:{a.port}/api/generate   (Ctrl+C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")


if __name__ == "__main__":
    main()
