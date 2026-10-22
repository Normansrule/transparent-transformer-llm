"""
Packs the chat-tuned flagship (advanced 9, "who is speaking?") for the browser:
  docs/flagship_chat.bin       the fine-tuned weights: either a LoRA add-on (A and B for every matrix and the 3
                               chat-token rows, 16-bit floats) or a whole fine-tuned model in 4 bits
  docs/flagship_chat_meta.js   its layout, its scores, and reference numbers the browser must match

For a LoRA add-on the browser loads the ordinary 8-bit flagship, adds scale * A @ B to every matrix and rounds the
result to 8 bits again (one scale per column, as tools/export_flagship.py does). This script builds exactly the
model the browser builds, so the scores it writes are the scores of the model the browser runs.
Run after:  python -m transparent_transformer.flagship_chat
    python tools/export_chat.py [stem]          (default: flagship_chat_lora_mixed_copy_r32_4800, the LoRA add-on)
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from export_flagship import GROUP, pack, quantize  # noqa: E402
from transparent_transformer import flagship_chat as fc  # noqa: E402
from transparent_transformer import paths  # noqa: E402
from transparent_transformer.hybrid import HybridConfig, HybridLM, dequantize  # noqa: E402
from transparent_transformer.scaling import full_loss, load_prose_data  # noqa: E402

DOCS = ROOT / "docs"


def base_meta() -> dict:
    return json.loads((DOCS / "flagship_meta.js").read_text().split("=", 1)[1].rstrip().rstrip(";"))


def browser_model(meta: dict, lora: dict) -> HybridLM:
    """The model the browser builds: 8-bit base + scale * A @ B (16-bit A and B), rounded to 8 bits again."""
    base = dequantize(meta, "8")
    s = float(lora["__scale__"])
    for k in [k[:-2] for k in lora if k.endswith(".A")]:
        A, B = lora[k + ".A"].astype(np.float16).astype(np.float32), lora[k + ".B"].astype(np.float16).astype(np.float32)
        _, _, base[k] = quantize(base[k] + s * A @ B, 8, 0, None)
    rows = [int(r) for r in lora["__rows__"]]
    if rows:
        tok = base["embed.tok"].copy()
        tok[rows] = lora["embed.rows"].astype(np.float16).astype(np.float32)
        _, _, base["embed.tok"] = quantize(tok, 8, 1, None)
    m = HybridLM(HybridConfig(**meta["config"]))
    m.set_parameters(base)
    return m


def pack_lora(lora: dict):
    blob, layout = bytearray(), []
    for k in [k[:-2] for k in lora if k.endswith(".A")]:
        A, B = lora[k + ".A"].astype(np.float16), lora[k + ".B"].astype(np.float16)
        layout.append({"name": k, "in": A.shape[0], "out": B.shape[1], "A": len(blob), "B": len(blob) + A.nbytes})
        blob += A.tobytes() + B.tobytes()
    rows = {"ids": [int(r) for r in lora["__rows__"]], "at": len(blob)}
    blob += lora["embed.rows"].astype(np.float16).tobytes()
    return bytes(blob), {"kind": "lora", "rank": int(lora["__rank__"]), "scale": float(lora["__scale__"]), "layout": layout, "rows": rows}


def main(stem: str = "flagship_chat_lora_mixed_copy_r32_4800"):
    """A LoRA add-on (stem contains "lora") ships as 16-bit A and B; a fully fine-tuned model ships whole, in 4 bits
    with one scale per 32 weights, like docs/flagship4.bin."""
    meta = base_meta()
    f = paths.ARTIFACTS / "scaling" / f"{stem}.npz"
    if "lora" in stem:
        lora = dict(np.load(f))
        blob, info = pack_lora(lora)
        m = browser_model(meta, lora)
    else:
        blob, layout, deq = pack(HybridLM.load(f), 4, GROUP)
        info = {"kind": "full", "variants": {"4": {"file": "flagship_chat.bin", "bytes": len(blob), "layout": layout}}}
        m = HybridLM(HybridConfig(**meta["config"]))
        m.set_parameters(deq)
    (DOCS / "flagship_chat.bin").write_bytes(blob)

    tok, _, val = load_prose_data("library")
    tr_p, va_p = fc.split_paragraphs()
    tests = fc.test_sets(tok, tr_p, va_p, fc.real_words(tr_p + va_p))
    scores = {**fc.evaluate(m, tok, tests), "heldout_loss": full_loss(m, val)}
    check_passages = [tok.decode(p[1:-len(tok.encode(fc.QUESTION)) - 1]) for k in ("real", "madeup") for p, _, _ in tests[k][:3]] + list(fc.DEMO)
    checks = []
    for passage in check_passages:
        ids = fc.prompt_ids(tok, passage)
        logits = m.forward(np.array([ids]))[0, -1]
        top = np.argsort(-logits)[:5]
        checks.append({"passage": passage, "answer": fc.ask_model(m, tok, passage), "top": top.tolist(),
                       "top_logits": [float(logits[i]) for i in top]})
    examples = [{"passage": tok.decode(p[1:-len(tok.encode(fc.QUESTION)) - 1]), "name": n}
                for key in ("real", "swapped", "madeup") for p, _, n in tests[key][6:12]]
    out = {"file": "flagship_chat.bin", "bytes": len(blob), **info, "question": fc.QUESTION, "passage_tokens": fc.PASSAGE_TOKENS,
           "scores": scores, "checks": checks, "examples": examples, "source": stem}
    (DOCS / "flagship_chat_meta.js").write_text("// generated by tools/export_chat.py\nwindow.FLAGSHIP_CHAT = " + json.dumps(out) + ";\n")
    (paths.ARTIFACTS / "flagship_chat_browser.json").write_text(json.dumps({"bytes": len(blob), **scores}, indent=1))
    print(f"docs/flagship_chat.bin: {len(blob) / 1e6:.2f} MB | {scores}")


if __name__ == "__main__":
    main(*sys.argv[1:])
