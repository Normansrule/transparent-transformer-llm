"""
Run the Transparent Transformer Studio on this computer:
    python app.py               then open the address it prints (it tries to open your browser for you)

It serves the docs/ folder on a local port, plus Ollama's /api/generate for the checkpoints (see transparent_transformer/serve.py),
plus a training engine: on the "Train your own model" page you can choose
"Python on this computer", which trains with this repository's NumPy code (transparent_transformer/train_job.py),
several times faster than in the browser. Nothing leaves your computer except the live weather lookup.
"""
import functools
import http.server
import json
import socket
import sys
import threading
import webbrowser
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent
DOCS = ROOT / "docs"
sys.path.insert(0, str(ROOT))
JOB = {"job": None}
MODELS = {"server": None}            # the Ollama-style model server (transparent_transformer/serve.py), made on first use


def model_server():
    if MODELS["server"] is None:
        from transparent_transformer.serve import ModelServer
        MODELS["server"] = ModelServer()
    return MODELS["server"]


def free_port(start: int = 8765) -> int:
    for port in range(start, start + 50):
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    raise SystemExit("no free port between 8765 and 8815")


class Handler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a):                                   # keep the terminal quiet
        pass

    def _json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    send_json = _json                                            # the name serve.Handler uses

    def do_GET(self):
        u = urlparse(self.path)
        if not u.path.startswith("/api/"):
            return super().do_GET()
        job = JOB["job"]
        if u.path == "/api/tags":
            return self._json(model_server().tags())
        if u.path == "/api/ping":
            import numpy
            return self._json({"engine": "python", "numpy": numpy.__version__})
        if u.path == "/api/train/status":
            since = int(parse_qs(u.query).get("since", ["0"])[0])
            return self._json(job.status(since) if job else {"error": "no job"}, 200 if job else 404)
        if u.path == "/api/train/model":
            return self._json(job.export() if job and getattr(job, "model", None) is not None else {"error": "no model yet"},
                              200 if job else 404)
        return self._json({"error": "unknown endpoint"}, 404)

    def do_POST(self):
        u = urlparse(self.path)
        n = int(self.headers.get("Content-Length", 0))
        if n > 6_000_000:
            return self._json({"error": "request too large"}, 413)
        body = json.loads(self.rfile.read(n) or b"{}")
        if u.path == "/api/train":
            from transparent_transformer.train_job import TrainJob
            if JOB["job"] and not JOB["job"].state["done"]:
                JOB["job"].stop_flag.set()
            try:
                JOB["job"] = TrainJob(body["text"], int(body["vocab_size"]), body["cfg"], int(body["batch"]), int(body["steps"]),
                                      float(body["lr"]), prompt=body.get("prompt", "The climate of")[:200]).start()
            except (KeyError, ValueError) as e:
                return self._json({"error": str(e)}, 400)
            return self._json({"ok": True})
        if u.path == "/api/generate":                         # Ollama's API: the agent in tool_use.py can use the studio
            from transparent_transformer.serve import Handler as ModelHandler
            self.server_models = model_server()
            ModelHandler.handle_model_post(self, u.path, body)
            return None
        if u.path == "/api/train/stop":
            if JOB["job"]:
                JOB["job"].stop_flag.set()
            return self._json({"ok": True})
        return self._json({"error": "unknown endpoint"}, 404)


def main() -> None:
    port = int(sys.argv[1]) if len(sys.argv) > 1 else free_port()
    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), functools.partial(Handler, directory=str(DOCS)))
    url = f"http://localhost:{port}/app.html"
    print(f"Transparent Transformer Studio is running at  {url}\n(Ctrl+C to stop)")
    threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")


if __name__ == "__main__":
    main()
