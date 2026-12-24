r"""
OPEN MODELS 2 - A REAL 1-2 BILLION PARAMETER ASSISTANT, RUN BY CODE YOU CAN READ
================================================================================
The lesson model has 153,344 parameters and was trained by this repository. Chat assistants that answer
questions about facts and logic are about 10,000 times larger. Training one from scratch takes thousands of
GPU-hours, but RUNNING one is the same arithmetic as stages 3 to 10, just with bigger matrices. This file runs
open-weight models of the LLaMA family in plain NumPy, one readable line per equation:

    model family        examples (open licences)                         size
    llama               SmolLM2-1.7B-Instruct, SmolLM2-360M, Llama 3.2 1B  1.7 B, 0.36 B, 1.2 B parameters
    qwen2               Qwen2.5-1.5B-Instruct, Qwen2.5-0.5B-Instruct        1.5 B, 0.5 B
    qwen3               Qwen3-1.7B                                         1.7 B

Every block is the "modern block" of advanced lesson 2:

    h  = RMSNorm(x)                                   divide each row by its root-mean-square, times g
    q, k, v = h Wq, h Wk, h Wv  (+ bias for Qwen2)    then Qwen3 RMS-normalises q and k per head
    q, k = RoPE(q, pos), RoPE(k, pos)                 rotate pairs of numbers by position x frequency
    A  = softmax(q k^T / sqrt(d_head) + mask)         grouped-query attention: several q heads share one k, v
    x  = x + concat(A v) Wo
    x  = x + ( SiLU(h2 Wgate) * (h2 Wup) ) Wdown      SwiGLU, with h2 = RMSNorm(x)
    logits = RMSNorm(x_last) W_E^T                    (or a separate lm_head)

Weights are read straight from the .safetensors files the model is published in (a JSON header and raw
numbers; bfloat16 becomes float32 by appending 16 zero bits). tests/test_open_model.py builds random LLaMA, Qwen2
and Qwen3 models with the Hugging Face `transformers` library and checks that this file computes the same logits.

    python -m transparent_transformer.open_model fetch HuggingFaceTB/SmolLM2-1.7B-Instruct
    python -m transparent_transformer.open_model ask models/SmolLM2-1.7B-Instruct "Is 17 a prime number?"
    python -m transparent_transformer.open_model chat models/SmolLM2-1.7B-Instruct
    python -m transparent_transformer.open_model trace models/SmolLM2-1.7B-Instruct "What is the capital of France?"
"""
from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .hf_tokenizer import HFTokenizer
from .paths import ROOT

MODELS = ROOT / "models"
SUPPORTED = ("llama", "qwen2", "qwen3")


# ------------------------------------------------------------------------------------------- config
@dataclass
class OpenConfig:
    model_type: str
    vocab_size: int
    d: int                      # hidden_size: width of the residual stream
    n_layers: int
    n_heads: int
    n_kv_heads: int             # fewer than n_heads = grouped-query attention (GQA)
    head_dim: int
    d_ff: int                   # intermediate_size of the SwiGLU MLP
    rms_eps: float
    rope_theta: float
    rope_scaling: dict | None
    tie: bool                   # output layer reuses the embedding table
    attn_bias: bool             # Qwen2 adds biases to q, k and v
    qk_norm: bool               # Qwen3 RMS-normalises q and k per head
    max_pos: int
    bos_id: int | None = None
    eos_ids: list = field(default_factory=list)
    name: str = ""

    @classmethod
    def from_hf(cls, c: dict, name: str = "") -> "OpenConfig":
        mt = c.get("model_type")
        if mt not in SUPPORTED:
            raise ValueError(f"model_type {mt!r} not supported (supported: {', '.join(SUPPORTED)})")
        n_heads = c["num_attention_heads"]
        eos = c.get("eos_token_id")
        rp = c.get("rope_parameters") or {}                 # transformers 5 moved rope_theta and rope_scaling here
        theta = c.get("rope_theta") or rp.get("rope_theta", 10000.0)
        scaling = c.get("rope_scaling") or ({k: v for k, v in rp.items() if k != "rope_theta"} if rp.get("rope_type", "default") != "default" else None)
        return cls(model_type=mt, vocab_size=c["vocab_size"], d=c["hidden_size"], n_layers=c["num_hidden_layers"],
                   n_heads=n_heads, n_kv_heads=c.get("num_key_value_heads") or n_heads,
                   head_dim=c.get("head_dim") or c["hidden_size"] // n_heads, d_ff=c["intermediate_size"],
                   rms_eps=c.get("rms_norm_eps", 1e-6), rope_theta=float(theta), rope_scaling=scaling, tie=bool(c.get("tie_word_embeddings", False)),
                   attn_bias=bool(c.get("attention_bias", mt == "qwen2")), qk_norm=mt == "qwen3",
                   max_pos=c.get("max_position_embeddings", 2048), bos_id=c.get("bos_token_id"),
                   eos_ids=eos if isinstance(eos, list) else ([eos] if eos is not None else []), name=name)

    def n_params(self) -> dict:
        """Exact parameter count, part by part, from the shapes alone."""
        d, hd, H, Hk, f, V = self.d, self.head_dim, self.n_heads, self.n_kv_heads, self.d_ff, self.vocab_size
        attn = d * H * hd + 2 * d * Hk * hd + H * hd * d + (H * hd + 2 * Hk * hd if self.attn_bias else 0) + (2 * hd if self.qk_norm else 0)
        mlp = 3 * d * f
        norms = 2 * d
        per_block = attn + mlp + norms
        embed = V * d
        head = 0 if self.tie else V * d
        total = embed + self.n_layers * per_block + d + head
        return {"embedding": embed, "attention_per_block": attn, "mlp_per_block": mlp, "norms_per_block": norms,
                "per_block": per_block, "blocks": self.n_layers * per_block, "final_norm": d, "lm_head": head, "total": total}


# ------------------------------------------------------------------------------------- safetensors
_DTYPES = {"F32": np.float32, "F16": np.float16, "BF16": np.uint16, "I64": np.int64, "I32": np.int32}


def read_safetensors(path: Path) -> dict[str, np.ndarray]:
    """The format: 8 bytes of header length, a JSON header (name -> dtype, shape, byte range), then raw numbers.
    Arrays are memory-mapped, so nothing is read until it is used. bfloat16 arrays come back as raw uint16."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    base = 8 + n
    out = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        dt = _DTYPES[info["dtype"]]
        start, end = info["data_offsets"]
        count = (end - start) // np.dtype(dt).itemsize
        arr = np.memmap(path, dtype=dt, mode="r", offset=base + start, shape=(count,)).reshape(info["shape"])
        out[name] = (arr, info["dtype"])
    return out


def to_f32(arr: np.ndarray, dtype: str) -> np.ndarray:
    """bfloat16 is the top half of a float32: shift the 16 bits up and read them as float32. Exact."""
    if dtype == "BF16":
        return (arr.astype(np.uint32) << 16).view(np.float32)
    return np.asarray(arr, dtype=np.float32)


def write_safetensors(path: Path, tensors: dict[str, np.ndarray]) -> None:
    """The reverse, float32 only (used by the tests and by tools that save small models)."""
    header, offset, blobs = {}, 0, []
    for name, a in tensors.items():
        a = np.ascontiguousarray(a, dtype=np.float32)
        header[name] = {"dtype": "F32", "shape": list(a.shape), "data_offsets": [offset, offset + a.nbytes]}
        blobs.append(a.tobytes())
        offset += a.nbytes
    h = json.dumps(header).encode()
    h += b" " * (-len(h) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h + b"".join(blobs))


# ------------------------------------------------------------------------------------------ pieces
def rms_norm(x: np.ndarray, g: np.ndarray, eps: float) -> np.ndarray:
    """x / sqrt(mean(x^2) + eps) * g, row by row."""
    return x / np.sqrt((x * x).mean(axis=-1, keepdims=True) + eps) * g


def silu(x: np.ndarray) -> np.ndarray:
    """SiLU(x) = x * sigmoid(x) = x / (1 + e^-x). Written so large negative x does not overflow."""
    return x * (0.5 * (1.0 + np.tanh(0.5 * x)))


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    e = np.exp(x - x.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)


def rope_inv_freq(cfg: OpenConfig) -> np.ndarray:
    """One rotation speed per pair of numbers: theta^(-2i/d_head). Llama 3 slows down the low frequencies."""
    hd = cfg.head_dim
    inv = 1.0 / (cfg.rope_theta ** (np.arange(0, hd, 2, dtype=np.float64) / hd))
    rs = cfg.rope_scaling or {}
    kind = rs.get("rope_type", rs.get("type"))
    if kind in (None, "default"):
        return inv
    if kind == "linear":
        return inv / rs["factor"]
    if kind == "llama3":
        factor, lo, hi, old = rs["factor"], rs["low_freq_factor"], rs["high_freq_factor"], rs["original_max_position_embeddings"]
        wavelen = 2 * math.pi / inv
        scaled = np.where(wavelen > old / lo, inv / factor, inv)
        smooth = (old / wavelen - lo) / (hi - lo)
        smoothed = (1 - smooth) * scaled / factor + smooth * scaled
        medium = ~(wavelen < old / hi) & ~(wavelen > old / lo)
        return np.where(medium, smoothed, scaled)
    raise ValueError(f"rope_scaling type {kind!r} is not supported")


def rope(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    """Rotate pair (x_i, x_{i+d/2}) by angle pos * freq_i. x: (heads, T, d_head); cos, sin: (T, d_head/2)."""
    h = x.shape[-1] // 2
    x1, x2 = x[..., :h], x[..., h:]
    return np.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)


# ------------------------------------------------------------------------------------------- model
class OpenModel:
    def __init__(self, folder: str | Path, lowmem: bool = False):
        self.folder = Path(folder)
        self.cfg = OpenConfig.from_hf(json.loads((self.folder / "config.json").read_text(encoding="utf-8")), self.folder.name)
        self.lowmem = lowmem            # True: keep bfloat16 on disk-backed memory, convert each matrix when used
        self.raw = {}
        index = self.folder / "model.safetensors.index.json"
        files = sorted(set(json.loads(index.read_text())["weight_map"].values())) if index.exists() else ["model.safetensors"]
        for f in files:
            self.raw.update(read_safetensors(self.folder / f))
        self._f32: dict[str, np.ndarray] = {}
        self.inv_freq = rope_inv_freq(self.cfg)

    def w(self, name: str) -> np.ndarray:
        """A weight as float32. Linear layers are stored (out, in); this course multiplies x W, so use .T views."""
        if name in self._f32:
            return self._f32[name]
        arr, dt = self.raw[name]
        a = to_f32(arr, dt)
        if not self.lowmem:
            self._f32[name] = a
        return a

    def rows(self, name: str, idx) -> np.ndarray:
        """Embedding lookup: only the rows asked for are converted, so --lowmem never converts the whole table."""
        if name in self._f32:
            return self._f32[name][np.asarray(idx)].copy()
        arr, dt = self.raw[name]
        return to_f32(np.asarray(arr[np.asarray(idx)]), dt)

    def has(self, name: str) -> bool:
        return name in self.raw

    def lin(self, x, prefix: str):
        """y = x W^T + b with W as stored (out, in): the same x W of the course, W being the transpose."""
        y = x @ self.w(prefix + ".weight").T
        if self.has(prefix + ".bias"):
            y = y + self.w(prefix + ".bias")
        return y

    # -------------------------------------------------------------- forward
    def forward(self, ids: list[int], cache: dict | None = None, capture: dict | None = None) -> np.ndarray:
        """ids of NEW tokens -> logits (T_new, vocab). cache holds keys and values of earlier tokens (KV cache).
        capture, if a dict, receives every intermediate tensor (for traces and the step-by-step maths)."""
        c = self.cfg
        H, Hk, hd = c.n_heads, c.n_kv_heads, c.head_dim
        start = cache["len"] if cache else 0
        T = len(ids)
        pos = np.arange(start, start + T)
        ang = pos[:, None] * self.inv_freq[None, :]
        cos, sin = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
        x = self.rows("model.embed_tokens.weight", ids)
        if capture is not None:
            capture.update(ids=list(ids), start=start, embed=x.copy(), layers=[], cos=cos, sin=sin)
        for l in range(c.n_layers):
            p = f"model.layers.{l}."
            h = rms_norm(x, self.w(p + "input_layernorm.weight"), c.rms_eps)
            q = self.lin(h, p + "self_attn.q_proj").reshape(T, H, hd).transpose(1, 0, 2)
            k = self.lin(h, p + "self_attn.k_proj").reshape(T, Hk, hd).transpose(1, 0, 2)
            v = self.lin(h, p + "self_attn.v_proj").reshape(T, Hk, hd).transpose(1, 0, 2)
            q_pre, k_pre = q, k
            if c.qk_norm:
                q = rms_norm(q, self.w(p + "self_attn.q_norm.weight"), c.rms_eps)
                k = rms_norm(k, self.w(p + "self_attn.k_norm.weight"), c.rms_eps)
            q, k = rope(q, cos, sin), rope(k, cos, sin)
            if cache is not None:
                if l not in cache["k"]:
                    cache["k"][l], cache["v"][l] = k, v
                else:
                    cache["k"][l] = np.concatenate([cache["k"][l], k], axis=1)
                    cache["v"][l] = np.concatenate([cache["v"][l], v], axis=1)
                K, Vv = cache["k"][l], cache["v"][l]
            else:
                K, Vv = k, v
            rep = H // Hk                                         # GQA: query head j uses key/value head j // rep
            K, Vv = np.repeat(K, rep, axis=0), np.repeat(Vv, rep, axis=0)
            S = q @ K.transpose(0, 2, 1) / math.sqrt(hd)          # (H, T, start+T)
            mask = np.arange(start + T)[None, :] > pos[:, None]   # key position after query position: the future
            S = np.where(mask[None], -np.inf, S)
            A = softmax(S, axis=-1)
            Z = (A @ Vv).transpose(1, 0, 2).reshape(T, H * hd)
            o = self.lin(Z, p + "self_attn.o_proj")
            x_mid = x + o
            h2 = rms_norm(x_mid, self.w(p + "post_attention_layernorm.weight"), c.rms_eps)
            gate = self.lin(h2, p + "mlp.gate_proj")
            up = self.lin(h2, p + "mlp.up_proj")
            act = silu(gate) * up
            m = self.lin(act, p + "mlp.down_proj")
            x_out = x_mid + m
            if capture is not None:
                capture["layers"].append(dict(x_in=x, h=h, q_pre=q_pre, k_pre=k_pre, q=q, k=k, v=v, S=S, A=A, Z=Z, o=o,
                                              x_mid=x_mid, h2=h2, gate=gate, up=up, act=act, m=m, x_out=x_out))
            x = x_out
        if cache is not None:
            cache["len"] = start + T
        hf = rms_norm(x, self.w("model.norm.weight"), c.rms_eps)
        head = self.w("model.embed_tokens.weight") if c.tie or not self.has("lm_head.weight") else self.w("lm_head.weight")
        logits = hf @ head.T
        if capture is not None:
            capture.update(final=hf, logits=logits)
        return logits

    @staticmethod
    def new_cache() -> dict:
        return {"len": 0, "k": {}, "v": {}}

    # -------------------------------------------------------------- generation
    def generate(self, ids: list[int], max_new: int = 128, temperature: float = 0.0, top_k: int | None = None,
                 top_p: float | None = None, seed: int = 0, stop: set | None = None, on_token=None) -> list[int]:
        from .sampling import sample_next
        rng = np.random.default_rng(seed)
        cache = self.new_cache()
        stop = set(stop or self.cfg.eos_ids)
        logits = self.forward(ids, cache)[-1]
        out = []
        for _ in range(max_new):
            if temperature <= 0:
                tok = int(np.argmax(logits))
            else:
                tok, _ = sample_next(logits, temperature, top_k, top_p, rng)
            out.append(tok)
            if on_token:
                on_token(tok)
            if tok in stop:
                break
            logits = self.forward([tok], cache)[-1]
        return out


# --------------------------------------------------------------------------------- download helper
FILES = ["config.json", "tokenizer.json", "tokenizer_config.json", "generation_config.json", "special_tokens_map.json"]


def fetch(repo: str, dest: Path | None = None, token: str | None = None) -> Path:
    """Download a model from the Hugging Face hub with plain HTTPS (no extra packages). Resumes partial files."""
    dest = dest or MODELS / repo.split("/")[-1]
    dest.mkdir(parents=True, exist_ok=True)
    token = token or os.environ.get("HF_TOKEN")
    base = f"https://huggingface.co/{repo}/resolve/main/"

    def get(name: str, required: bool = True) -> bool:
        target = dest / name
        part = target.with_suffix(target.suffix + ".part")
        if target.exists():
            return True
        req = urllib.request.Request(base + name, headers={"User-Agent": "transparent-transformer-llm"})
        if token:
            req.add_header("Authorization", f"Bearer {token}")
        have = part.stat().st_size if part.exists() else 0
        if have:
            req.add_header("Range", f"bytes={have}-")
        try:
            with urllib.request.urlopen(req) as r, open(part, "ab" if have else "wb") as f:
                total = int(r.headers.get("Content-Length", 0)) + have
                got, t0 = have, time.time()
                while chunk := r.read(1 << 20):
                    f.write(chunk)
                    got += len(chunk)
                    if total > 50_000_000:
                        print(f"\r  {name}: {got / 1e9:.2f} / {total / 1e9:.2f} GB  ({(got - have) / 1e6 / max(1e-3, time.time() - t0):.0f} MB/s)", end="", flush=True)
            if total > 50_000_000:
                print()
            part.rename(target)
            return True
        except urllib.error.HTTPError as e:
            if not required and e.code == 404:
                return False
            if e.code in (401, 403):
                raise SystemExit(f"{repo}: access denied. Gated models (Llama) need you to accept the licence on the website and set HF_TOKEN.")
            raise

    for name in FILES:
        get(name, required=name in ("config.json", "tokenizer.json"))
    if get("model.safetensors.index.json", required=False):
        index = json.loads((dest / "model.safetensors.index.json").read_text())
        for shard in sorted(set(index["weight_map"].values())):
            get(shard)
    else:
        get("model.safetensors")
    print(f"saved to {dest}")
    return dest


# --------------------------------------------------------------------------------------------- CLI
def _load(folder: str, lowmem: bool):
    folder = Path(folder)
    if not (folder / "config.json").exists() and (MODELS / folder.name / "config.json").exists():
        folder = MODELS / folder.name
    t0 = time.time()
    model, tok = OpenModel(folder, lowmem=lowmem), HFTokenizer.load(folder)
    return model, tok, time.time() - t0


def _info(model: OpenModel) -> str:
    c, n = model.cfg, model.cfg.n_params()
    gqa = f", grouped-query attention ({c.n_heads} query heads share {c.n_kv_heads} key/value heads)" if c.n_kv_heads < c.n_heads else ""
    return (f"{c.name}: {c.model_type}, {n['total'] / 1e9:.3f} billion parameters, {c.n_layers} blocks, width {c.d}, "
            f"{c.n_heads} heads of {c.head_dim}{gqa}, MLP width {c.d_ff}, vocabulary {c.vocab_size:,}, "
            f"RoPE base {c.rope_theta:g}. Float32 weights need {n['total'] * 4 / 1e9:.1f} GB of memory "
            f"({n['total'] * 2 / 1e9:.1f} GB with --lowmem).")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Run open 1-2B models with the course's NumPy code")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch", help="download a model, e.g. HuggingFaceTB/SmolLM2-1.7B-Instruct")
    f.add_argument("repo")
    f.add_argument("--dir")
    for name in ("info", "ask", "chat", "trace"):
        s = sub.add_parser(name)
        s.add_argument("model")
        if name in ("ask", "trace"):
            s.add_argument("question")
        s.add_argument("--lowmem", action="store_true", help="keep weights in bfloat16, convert each matrix when used (half the memory, slower)")
        s.add_argument("--temperature", type=float, default=0.0)
        s.add_argument("--top-k", type=int)
        s.add_argument("--top-p", type=float)
        s.add_argument("--max-new", type=int, default=200 if name != "trace" else 40)
        s.add_argument("--system", default=None, help="optional system message")
        if name == "trace":
            s.add_argument("--out", help="output folder, default docs/traces/<model>")
            s.add_argument("--all-layers", action="store_true", help="record every block's tensors, not only the first and last (bigger file)")
    a = ap.parse_args(argv)
    if a.cmd == "fetch":
        fetch(a.repo, Path(a.dir) if a.dir else None)
        return
    model, tok, secs = _load(a.model, a.lowmem)
    print(_info(model), f"Loaded in {secs:.1f} s.", file=sys.stderr)
    if a.cmd == "info":
        print(json.dumps(model.cfg.n_params(), indent=1))
        return

    def messages(q, history=()):
        m = ([{"role": "system", "content": a.system}] if a.system else []) + list(history)
        return m + [{"role": "user", "content": q}]

    if a.cmd == "ask":
        ids = tok.encode(tok.chat_prompt(messages(a.question)))
        t0, n = time.time(), [0]
        def show(t):
            n[0] += 1
            if t not in model.cfg.eos_ids:
                print(tok.decode([t]), end="", flush=True)
        model.generate(ids, a.max_new, a.temperature, a.top_k, a.top_p, on_token=show)
        print(f"\n[{len(ids)} prompt tokens, {n[0]} new, {n[0] / (time.time() - t0):.1f} tokens/s]", file=sys.stderr)
    elif a.cmd == "chat":
        history = []
        print("Type a question (empty line to quit).", file=sys.stderr)
        while (q := input("you> ").strip()):
            ids = tok.encode(tok.chat_prompt(messages(q, history)))
            print("model> ", end="", flush=True)
            out = model.generate(ids, a.max_new, a.temperature, a.top_k, a.top_p,
                                 on_token=lambda t: t not in model.cfg.eos_ids and print(tok.decode([t]), end="", flush=True))
            print()
            history += [{"role": "user", "content": q}, {"role": "assistant", "content": tok.decode(out, skip_special=True)}]
    elif a.cmd == "trace":
        from .open_trace import export_trace
        out = Path(a.out) if a.out else ROOT / "docs" / "traces" / model.cfg.name
        export_trace(model, tok, a.question, out, max_new=a.max_new, system=a.system,
                     layers=list(range(model.cfg.n_layers)) if a.all_layers else None)


if __name__ == "__main__":
    main()
