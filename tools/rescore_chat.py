"""
Scores every saved chat model (artifacts/scaling/flagship_chat_*.npz) on the SAME held-out tests, so runs made with
earlier versions of the tests can sit in one table: real names, swapped names, made-up names, and the copy probe.
Writes the scores into each run's artifacts/flagship_chat_*.json under "after" (and the base model's under "before").
    python tools/rescore_chat.py [stem ...]
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from transparent_transformer import flagship_chat as fc  # noqa: E402
from transparent_transformer import paths  # noqa: E402
from transparent_transformer.hybrid import HybridLM  # noqa: E402
from transparent_transformer.lora import LoRA  # noqa: E402
from transparent_transformer.scaling import full_loss, load_prose_data  # noqa: E402


def main(stems):
    tok, _, val = load_prose_data("library")
    tr_p, va_p = fc.split_paragraphs()
    tests = fc.test_sets(tok, tr_p, va_p, fc.real_words(tr_p + va_p))
    for stem in stems:
        f, js = paths.ARTIFACTS / "scaling" / f"{stem}.npz", paths.ARTIFACTS / f"{stem}.json"
        if "lora" in stem:
            m, _ = fc.base_model()
            LoRA.load_into(m, f)
        else:
            m = HybridLM.load(f)
        res = json.loads(js.read_text())
        res["after"] = {**fc.evaluate(m, tok, tests), "heldout_loss": full_loss(m, val)}
        res["demo"] = {q: fc.ask_model(m, tok, q) for q in fc.DEMO}
        if "before" not in res or "copy_probe" not in res["before"]:
            b, _ = fc.base_model()
            res["before"] = {**fc.evaluate(b, tok, tests), "heldout_loss": full_loss(b, val)}
        js.write_text(json.dumps(res, indent=1))
        print(stem, res["after"], flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or sorted(p.stem for p in (paths.ARTIFACTS / "scaling").glob("flagship_chat_*.npz")))
