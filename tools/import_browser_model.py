"""
OPEN A MODEL TRAINED IN THE BROWSER (OR THE APP) WITH THE PYTHON PACKAGE
=======================================================================
    python tools/import_browser_model.py my-model.json                    # writes my-model/base.npz + tokenizer.json
    python tools/import_browser_model.py my-model.json --prompt "The climate of"

The train page (docs/train.html) saves models as JSON: the config, the tokenizer's merges and every weight as
base64-encoded float32. Both engines (JavaScript in the browser, NumPy in `python app.py`) write the same format,
and the weights mean exactly the same thing here: tests/test_trainer_js.py checks that the logits agree.
"""
from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from transparent_transformer import GPT  # noqa: E402
from transparent_transformer.config import Config  # noqa: E402
from transparent_transformer.sampling import generate  # noqa: E402
from transparent_transformer.tokenizer import BPETokenizer  # noqa: E402


def load_json(path_or_dict) -> tuple[GPT, BPETokenizer]:
    j = path_or_dict if isinstance(path_or_dict, dict) else json.loads(Path(path_or_dict).read_text())
    assert j.get("format") == "transparent-transformer/v1", "not a transparent-transformer model file"
    cfg = Config(**{k: j["config"][k] for k in ("vocab_size", "context_length", "d_model", "n_heads", "n_layers", "d_ff", "seed")})
    model = GPT(cfg)
    params = {k: np.frombuffer(base64.b64decode(v["data"]), dtype="<f4").reshape(v["shape"]).copy() for k, v in j["params"].items()}
    model.set_parameters(params)
    tok = BPETokenizer()
    tok.merges = [tuple(m) for m in j["merges"]]
    for i, (a, b) in enumerate(tok.merges):
        tok.vocab[256 + i] = tok.vocab[a] + tok.vocab[b]
    tok._finish()
    assert tok.vocab_size == cfg.vocab_size, "tokenizer and model disagree about the vocabulary size"
    return model, tok


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("model", help="the .json file saved from the train page")
    ap.add_argument("--out", help="folder to write base.npz and tokenizer.json (default: next to the .json)")
    ap.add_argument("--prompt", help="also write a continuation of this text")
    args = ap.parse_args()
    model, tok = load_json(args.model)
    out = Path(args.out or Path(args.model).with_suffix(""))
    out.mkdir(parents=True, exist_ok=True)
    model.save(out / "base.npz")
    tok.save(out / "tokenizer.json")
    print(f"{model.num_parameters():,} parameters -> {out / 'base.npz'}, {out / 'tokenizer.json'}")
    if args.prompt:
        new = generate(model, tok.encode(args.prompt), max_new_tokens=40, temperature=0.7, seed=1)
        print(args.prompt + tok.decode(new))


if __name__ == "__main__":
    main()
