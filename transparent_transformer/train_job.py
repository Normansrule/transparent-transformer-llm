"""
TRAIN YOUR OWN MODEL, FROM THE APP
==================================
The train page (docs/train.html) can train in the browser (docs/trainer.js) or, when you run `python app.py`, with this
file: the same loop as pretrain.py (tokenizer -> batches -> forward -> loss -> backward -> clip -> AdamW, cosine
schedule), run in a background thread so the page can watch it. NumPy makes it several times faster than the browser.

The page talks to it through four small endpoints in app.py:
    POST /api/train          start a job           GET /api/train/status   loss so far, samples, one step's math
    POST /api/train/stop     stop it               GET /api/train/model    the trained model, as the page's JSON format
"""
from __future__ import annotations

import base64
import threading
import time

import numpy as np

from .config import Config
from .loss import cross_entropy
from .optimizer import AdamW, clip_gradients, cosine_schedule
from .sampling import generate
from .tokenizer import BPETokenizer
from .transformer import GPT

LIMITS = {"text": 5_000_000, "steps": 20_000, "params": 3_000_000}


def get_batch(data, B, T, rng):
    starts = rng.integers(0, len(data) - T - 1, size=B)
    return np.stack([data[s:s + T] for s in starts]), np.stack([data[s + 1:s + T + 1] for s in starts])


def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()


class TrainJob:
    def __init__(self, text: str, vocab_size: int, cfg: dict, batch: int, steps: int, lr: float,
                 inspect_every: int = 10, sample_every: int = 100, prompt: str = "The climate of"):
        if len(text) > LIMITS["text"] or steps > LIMITS["steps"]:
            raise ValueError("text or steps too large for one job")
        self.text, self.vocab_size, self.cfg_in, self.batch, self.steps, self.lr = text, vocab_size, cfg, batch, steps, lr
        self.inspect_every, self.sample_every, self.prompt = inspect_every, sample_every, prompt
        self.state = {"phase": "tokenizer", "step": 0, "steps": steps, "loss": [], "val": [], "lr": [], "gnorm": [],
                      "samples": [], "look": None, "rec": None, "merges_done": 0, "done": False, "error": None,
                      "seconds": 0.0, "tokens": 0, "params": 0}
        self.stop_flag = threading.Event()
        self.lock = threading.Lock()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.thread.start()
        return self

    def status(self, since: int = 0) -> dict:
        with self.lock:
            s = dict(self.state)
            for k in ("loss", "lr", "gnorm"):
                s[k] = self.state[k][since:]
            s["since"] = since
            return s

    def _run(self):
        try:
            self._train()
        except Exception as e:                                   # report, don't crash the server
            with self.lock:
                self.state["error"] = f"{type(e).__name__}: {e}"
                self.state["done"] = True

    def _train(self):
        t0 = time.time()
        tok = BPETokenizer()
        tok.train(self.text, self.vocab_size)
        ids = np.array(tok.encode(self.text), dtype=np.int64)
        cfg = Config(vocab_size=tok.vocab_size, **{k: int(self.cfg_in[k]) for k in ("context_length", "d_model", "n_heads", "n_layers", "d_ff")},
                     seed=int(self.cfg_in.get("seed", 1337)))
        T = cfg.context_length
        if len(ids) < 4 * (T + 2):
            raise ValueError(f"the text is too short: {len(ids)} tokens for a context of {T}")
        split = int(len(ids) * 0.95)
        train, val = ids[:split], ids[split:] if len(ids) - split > T + 1 else ids[:split]
        model = GPT(cfg)
        if model.num_parameters() > LIMITS["params"]:
            raise ValueError("model too large for one job")
        opt, rng = AdamW(model.parameters(), lr=self.lr), np.random.default_rng(cfg.seed)
        vx, vy = get_batch(val, 16, T, np.random.default_rng(0))
        self.tok, self.model = tok, model
        with self.lock:
            self.state.update(phase="training", params=model.num_parameters(), merges_done=len(tok.merges), vocab=tok.vocab_size,
                              tokens_total=len(ids), chars_per_token=len(self.text) / max(1, len(ids)))
        for step in range(self.steps):
            if self.stop_flag.is_set():
                break
            if step % 25 == 0:
                vloss, _ = cross_entropy(model.forward(vx), vy)
                with self.lock:
                    self.state["val"].append([step, vloss])
            if step % self.sample_every == 0:
                self._sample(step)
            x, y = get_batch(train, self.batch, T, rng)
            logits = model.forward(x)
            loss, dlogits = cross_entropy(logits, y)
            model.backward(dlogits)
            grads = model.gradients()
            gnorm = clip_gradients(grads, 1.0)
            lr = cosine_schedule(step, self.steps, self.lr)
            look = rec = None
            if step % self.inspect_every == 0:
                look, watch = self._look(x, y, logits, dlogits), max(((k, int(np.abs(g).argmax()), float(np.abs(g).max())) for k, g in grads.items()), key=lambda r: r[2])
                k, i = watch[0], watch[1]
                p, g = model.parameters()[k].reshape(-1), grads[k].reshape(-1)
                b1, b2 = opt.betas
                m = b1 * opt.m[k].reshape(-1)[i] + (1 - b1) * g[i]
                v = b2 * opt.v[k].reshape(-1)[i] + (1 - b2) * g[i] ** 2
                rec = {"name": k, "index": i, "g": float(g[i]), "m": float(m), "v": float(v), "mh": float(m / (1 - b1 ** (opt.t + 1))),
                       "vh": float(v / (1 - b2 ** (opt.t + 1))), "lr": lr, "decay": model.parameters()[k].ndim > 1, "before": float(p[i]), "t": opt.t + 1}
            opt.step(grads, lr=lr)
            if rec:
                rec["after"] = float(model.parameters()[rec["name"]].reshape(-1)[rec["index"]])
            with self.lock:
                st = self.state
                st["step"] = step + 1; st["loss"].append(loss); st["lr"].append(lr); st["gnorm"].append(gnorm)
                st["tokens"] += x.size; st["seconds"] = time.time() - t0
                if look:
                    st["look"], st["rec"] = look, rec
        vloss, _ = cross_entropy(model.forward(vx), vy)
        self._sample(self.state["step"])
        with self.lock:
            self.state["val"].append([self.state["step"], vloss])
            self.state.update(done=True, phase="done", seconds=time.time() - t0)

    def _look(self, x, y, logits, dlogits):
        B, T, V = logits.shape
        p = softmax(logits[-1, -1].astype(np.float64))
        top = np.argsort(-p)[:6]
        n = B * T
        return {"context": x[-1].tolist(), "target": int(y[-1, -1]), "p_target": float(p[y[-1, -1]]),
                "top": [[int(i), float(p[i])] for i in top], "dl": [float(dlogits[-1, -1, i]) * n for i in top],
                "dl_target": float(dlogits[-1, -1, y[-1, -1]]) * n,
                "context_text": [self.tok.token_str(i) for i in x[-1].tolist()], "target_text": self.tok.token_str(int(y[-1, -1])),
                "top_text": [self.tok.token_str(int(i)) for i in top]}

    def _sample(self, step):
        new = generate(self.model, self.tok.encode(self.prompt), max_new_tokens=24, temperature=0.7, top_k=20, top_p=None, seed=1)
        with self.lock:
            self.state["samples"].append([step, self.prompt + self.tok.decode(new)])

    def export(self) -> dict:
        m = self.model
        params = {k: {"shape": list(v.shape), "data": base64.b64encode(v.astype("<f4").tobytes()).decode()} for k, v in m.parameters().items()}
        cfg = m.cfg.to_dict()
        return {"format": "transparent-transformer/v1", "config": cfg, "merges": [list(p) for p in self.tok.merges], "params": params,
                "steps": self.state["step"], "engine": "python"}
