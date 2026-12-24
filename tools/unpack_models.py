"""Rewrite models in artifacts/ from the browser files that carry the same float32 weights: the lesson models
(base, sft, aligned, tools) from docs/model.js and the seed-0 models of the Track E lessons.

The zip stays under its size limit by shipping each of these models once, in docs/*.js (trainer.js's format), rather
than twice. This restores the .npz files bit for bit, so the Python lessons, tools and tests can load them again.

    python tools/unpack_models.py          # writes the files below, then loads each one back

It also restores web/public/ (the course's browser code, data and pictures): Astro copies that folder into docs/learn/
byte for byte, so the zip ships it once, there. docs/learn/public.json (written by web/scripts/postbuild.mjs) lists each
file with its SHA-256, and every copy is checked against it.
"""
import hashlib
import base64
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from transparent_transformer import paths  # noqa: E402
from transparent_transformer.mtp import MTPGPT  # noqa: E402
from transparent_transformer.transformer import GPT  # noqa: E402

# browser file -> {name in its "models": (artifacts path, class)}
SOURCES = {
    "reasoning_models.js": {"direct": ("reasoning/direct_0.npz", GPT), "working": ("reasoning/working_0.npz", GPT)},
    "think_models.js": {"before": ("grpo/before_0.npz", GPT), "after": ("grpo/after_0.npz", GPT)},
    "mtp_models.js": {"next": ("mtp/next_0.npz", GPT), "mtp": ("mtp/mtp_0.npz", MTPGPT)},
    "distill_models.js": {"answers": ("distill/answers_0.npz", GPT), "working": ("distill/working_0.npz", GPT)},
    "prm_models.js": {"own": ("prm/own_0.npz", GPT), "planted": ("prm/planted_0.npz", GPT)},
    "model.js": {k: (f"{k}.npz", GPT) for k in ("base", "sft", "aligned", "tools")},
}


def read(js_file: str) -> dict:
    js = (paths.ROOT / "docs" / js_file).read_text()
    data = json.loads(js[js.index("=") + 1:].strip().rstrip(";"))
    # docs/model.js keeps each model's tensors directly and one config for all four; the others keep params and config
    return {k: m if "params" in m else {"config": data["config"], "params": m} for k, m in data["models"].items()}


def params_of(m: dict) -> dict:
    return {k: np.frombuffer(base64.b64decode(v["data"]), dtype="<f4").reshape(v["shape"]) for k, v in m["params"].items()}


def restore_public() -> int:
    """Copy each file listed in docs/learn/public.json back to web/public/, checking its hash. Returns the count."""
    manifest = paths.ROOT / "docs" / "learn" / "public.json"
    if not manifest.exists():
        return 0
    files = json.loads(manifest.read_text())["files"]
    for rel, sha in files.items():
        src, dst = paths.ROOT / "docs" / "learn" / rel, paths.ROOT / "web" / "public" / rel
        data = src.read_bytes()
        if hashlib.sha256(data).hexdigest() != sha:
            raise SystemExit(f"docs/learn/{rel} is not the file web/public/{rel} was built from")
        if not dst.exists() or dst.read_bytes() != data:
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(data)
    return len(files)


def main() -> None:
    n = restore_public()
    if n:
        print(f"web/public: {n} files restored from docs/learn/")
    for js_file, models in SOURCES.items():
        found = read(js_file)
        for name, (rel, cls) in models.items():
            out = paths.ARTIFACTS / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out, __config__=json.dumps(found[name]["config"]), **params_of(found[name]))
            cls.load(out)
            print(f"wrote artifacts/{rel}")


if __name__ == "__main__":
    main()
