"""
Packs the trained flagship (advanced 9) for the browser, in two sizes:
  docs/flagship.bin       8-bit weights, one scale per output column                      (about 4.8 MB)
  docs/flagship4.bin      4-bit weights, one scale per group of 32 weights                 (about 3.0 MB)
  docs/flagship_meta.js   the layout of both files, the novels' tokenizer, and reference numbers the browser must match
Also measures what fewer bits cost in held-out loss, including 4 bits WITHOUT groups, to show why groups matter
(written to artifacts/flagship_quant.json).
Run after:  python -m transparent_transformer.hybrid --flagship   (uses the longest-trained flagship it finds)
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from transparent_transformer import paths  # noqa: E402
from transparent_transformer.hybrid import HybridLM, trained_flagship_file  # noqa: E402
from transparent_transformer.scaling import full_loss, load_prose_data  # noqa: E402
from transparent_transformer.tokenizer import SPECIAL_TOKENS  # noqa: E402

DOCS = ROOT / "docs"
GROUP = 32


def quantize(W: np.ndarray, bits: int, along: int, group: int | None):
    """Symmetric quantization: q = round(W / s), a whole number from -(2^(bits-1) - 1) to 2^(bits-1) - 1, and W ~= q * s.
    One scale s = max |W| / qmax per output (group=None), or per run of `group` weights along axis `along`.
    For a weight matrix (inputs, outputs) the runs go down each column (along=0); for the token table (tokens, width)
    along each row (along=1), which also serves the tied output layer."""
    qmax = 2 ** (bits - 1) - 1
    Wg = np.moveaxis(W, along, -1)                                          # runs of weights now along the last axis
    n = Wg.shape[-1]
    g = group or n
    pad = (-n) % g                                                          # 683 rows: the last group is shorter
    Wp = np.pad(Wg, [(0, 0)] * (Wg.ndim - 1) + [(0, pad)])
    Wr = Wp.reshape(*Wg.shape[:-1], (n + pad) // g, g)
    s = np.abs(Wr).max(axis=-1, keepdims=True) / qmax
    s[s == 0] = 1.0
    q = np.clip(np.round(Wr / s), -qmax, qmax)
    deq = np.moveaxis((q * s).reshape(Wp.shape)[..., :n], -1, along).astype(np.float32)
    q = np.moveaxis(q.reshape(Wp.shape)[..., :n], -1, along).astype(np.int8)
    s = np.moveaxis(s[..., 0], -1, along).astype(np.float32)               # (groups, outputs) or (tokens, groups)
    return q, s, deq


def pack(model: HybridLM, bits: int, group: int | None):
    """(bytes, layout, dequantized parameters). Norm weights and biases stay 32-bit floats."""
    blob, layout, deq = bytearray(), [], {}

    def put(b: bytes) -> int:
        blob.extend(b"\0" * ((-len(blob)) % 4))                             # keep 32-bit floats aligned
        start = len(blob)
        blob.extend(b)
        return start

    for name, W in model.parameters().items():
        if W.ndim == 2:
            along = 1 if name == "embed.tok" else 0
            q, s, deq[name] = quantize(W, bits, along, group)
            if bits == 4:                                                   # two weights per byte: low half first
                u = (q.reshape(-1).astype(np.int16) + 8).astype(np.uint8)
                u = np.concatenate([u, np.zeros(len(u) % 2, np.uint8)])
                data = (u[0::2] | (u[1::2] << 4)).astype(np.uint8).tobytes()
            else:
                data = q.tobytes()
            layout.append({"name": name, "shape": list(W.shape), "q": put(data), "s": put(s.tobytes()),
                           "along": along, "group": group or W.shape[along], "bits": bits})
        else:
            layout.append({"name": name, "shape": list(W.shape), "f": put(W.astype(np.float32).tobytes())})
            deq[name] = W.astype(np.float32)
    return bytes(blob), layout, deq


def measure_only(model: HybridLM, bits: int, group: int):
    """Dequantized weights and the size they would take (bits per weight plus one 32-bit scale per group)."""
    deq, size = {}, 0
    for name, W in model.parameters().items():
        if W.ndim == 2:
            along = 1 if name == "embed.tok" else 0
            _, s, deq[name] = quantize(W, bits, along, group)
            size += -(-W.size * bits // 8) + 4 * s.size
        else:
            deq[name], size = W, size + 4 * W.size
    return size, deq


def draft_entry(ids, val):
    """The lesson-size hybrid (pattern "ra", 153 thousand parameters, same tokenizer), distilled from the flagship
    if python -m transparent_transformer.hybrid --distill has run, as an 8-bit draft for speculative decoding in the
    browser: docs/flagship_draft.bin."""
    f = paths.ARTIFACTS / "scaling" / "hybrid_ra_distilled.npz"            # the distilled draft if there is one
    if not f.exists():
        f = paths.ARTIFACTS / "scaling" / "hybrid_ra.npz"
    if not f.exists():
        return None
    m = HybridLM.load(f)
    blob, layout, deq = pack(m, 8, None)
    q = HybridLM(m.cfg)
    q.set_parameters(deq)
    (DOCS / "flagship_draft.bin").write_bytes(blob)
    logits = q.forward(np.array([ids]))[0]
    top = np.argsort(-logits[-1])[:5]
    print(f"       draft: {len(blob) / 1e6:.2f} MB, {m.num_parameters():,} parameters")
    return {"config": m.cfg.to_dict(), "params": m.num_parameters(), "source": f.name,
            "variants": {"8": {"file": "flagship_draft.bin", "bytes": len(blob), "layout": layout, "loss": full_loss(q, val),
                               "check": {"top": top.tolist(), "top_logits": [float(logits[-1, i]) for i in top],
                                         "first_logits": [float(v) for v in logits[0, :8]]}}}}


def main():
    tok, _, val = load_prose_data("books")
    src = trained_flagship_file()
    model = HybridLM.load(src)
    prompt = "It was a dark night, and"
    ids = tok.encode(prompt)
    results, variants = {"source": src.name, "params": model.num_parameters(),
                         "float32": {"loss": full_loss(model, val), "bytes": 4 * model.num_parameters()}}, {}
    ladder = [("8", 8, None, "flagship.bin"), ("4_no_groups", 4, None, None), ("4_groups_128", 4, 128, None),
              ("4", 4, GROUP, "flagship4.bin"), ("3", 3, GROUP, None), ("2", 2, GROUP, None)]
    for key, bits, group, fname in ladder:
        if bits in (4, 8):
            blob, layout, deq = pack(model, bits, group)
        else:                                                               # measured, not shipped
            size, deq = measure_only(model, bits, group)
            blob = b"\0" * size
        q = HybridLM(model.cfg)
        q.set_parameters(deq)
        results[key] = {"loss": full_loss(q, val), "bytes": len(blob)}
        print(f"{key:>12}: {len(blob) / 1e6:.2f} MB, held-out loss {results[key]['loss']:.4f}")
        if fname:
            (DOCS / fname).write_bytes(blob)
            logits = q.forward(np.array([ids]))[0]
            top = np.argsort(-logits[-1])[:5]
            variants[key] = {"file": fname, "bytes": len(blob), "layout": layout, "loss": results[key]["loss"],
                             "check": {"top": top.tolist(), "top_logits": [float(logits[-1, i]) for i in top],
                                       "first_logits": [float(v) for v in logits[0, :8]]}}
    print(f"     float32: {results['float32']['bytes'] / 1e6:.2f} MB, held-out loss {results['float32']['loss']:.4f}")
    draft = draft_entry(ids, val)
    meta = {"config": model.cfg.to_dict(), "params": model.num_parameters(), "source": src.name, "float32_loss": results["float32"]["loss"],
            "merges": [list(m) for m in tok.merges], "special": {s: 256 + len(tok.merges) + i for i, s in enumerate(SPECIAL_TOKENS)},
            "prompt": prompt, "ids": ids, "variants": variants, "draft": draft}
    (DOCS / "flagship_meta.js").write_text("// generated by tools/export_flagship.py\nwindow.FLAGSHIP_META = " + json.dumps(meta) + ";\n")
    (paths.ARTIFACTS / "flagship_quant.json").write_text(json.dumps(results, indent=1))
    (paths.ARTIFACTS / "flagship_int8.json").unlink(missing_ok=True)       # replaced by flagship_quant.json


if __name__ == "__main__":
    main()
