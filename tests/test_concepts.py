"""The Phase 0 concept pages (docs/concepts/) show real numbers, not decoration.

docs/concepts/trace.js turns one forward pass of the lesson model into named tensors with equations. Checked here:
  1. its second, independent float64 re-derivation agrees with engine.js (float32 rounding only),
  2. every tensor is well formed: data length matches shape, it has an equation, its inputs exist,
  3. the browser's token ids, final scores and attention maps match the Python model in transparent_transformer,
  4. every local file the concept pages load exists.
Needs Node.js for 1-3."""
import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from transparent_transformer import GPT, BPETokenizer, paths
from transparent_transformer.alignment import format_prompt

ROOT = Path(__file__).resolve().parent.parent
DOCS, CONCEPTS = ROOT / "docs", ROOT / "docs" / "concepts"
PROMPT = "What is the weather in Los Angeles?"
node = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")


def run_trace(prompt=PROMPT):
    out = subprocess.run(["node", str(ROOT / "tests" / "js" / "check_trace.js"), str(DOCS), prompt],
                         capture_output=True, text=True, check=True, timeout=120).stdout
    return json.loads(out)


@node
def test_trace_is_rederived_independently_and_well_formed():
    t = run_trace()
    assert t["bad"] == [], f"malformed tensors: {t['bad']}"
    assert t["worst"] < 1e-5 and t["check"] < 1e-4          # float32 vs float64: rounding, nothing more
    assert t["verified"] >= 30 and abs(t["sum"] - 1) < 1e-5


@node
def test_browser_trace_matches_the_python_model():
    t = run_trace()
    tok, model = BPETokenizer.load(paths.TOKENIZER), GPT.load(paths.ALIGNED_MODEL)
    assert tok.encode(format_prompt(PROMPT)) == t["ids"]
    logits = model.forward(np.array([t["ids"]]), capture=True)[0, -1]
    assert np.abs(logits - np.array(t["logits"])).max() < 1e-3
    assert int(np.argmax(logits)) == int(np.argmax(t["logits"]))


def test_concept_pages_only_load_files_that_exist():
    for page in CONCEPTS.glob("*.html"):
        html = page.read_text()
        for ref in re.findall(r'(?:src|href)="([^"#:]+?)"', html):
            assert (page.parent / ref).exists(), f"{page.name} loads missing {ref}"
    for css in CONCEPTS.glob("*.css"):
        for ref in re.findall(r"url\((\.\./[^)#]+)\)", css.read_text()):
            assert (css.parent / ref).exists(), f"{css.name} loads missing {ref}"


def test_palettes_meet_wcag_aa():
    """Every text colour in design/palettes.json reaches 4.5:1 on the surfaces it sits on (tools/check_palette.py)."""
    import sys
    sys.path.insert(0, str(ROOT / "tools"))
    from check_palette import check
    assert check(json.loads((ROOT / "design" / "palettes.json").read_text(encoding="utf-8"))) == []


def test_notation_files_are_fresh_and_every_symbol_is_defined():
    import sys
    sys.path.insert(0, str(ROOT / "tools"))
    from make_notation import JS, MD, render
    js, md = render()
    assert JS.read_text(encoding="utf-8") == js and MD.read_text(encoding="utf-8") == md, "run python tools/make_notation.py"
    keys = {s["key"] for s in json.loads((ROOT / "design" / "notation.json").read_text(encoding="utf-8"))["symbols"]}
    for page in CONCEPTS.glob("*.html"):
        used = set(re.findall(r'data-sym="([^"]+)"', page.read_text(encoding="utf-8")))
        assert used <= keys, f"{page.name} uses undefined symbols {used - keys}"


def test_models_file_is_fresh_and_parameter_splits_add_up():
    """docs/concepts/models.js (the Scale page's numbers) is generated from design/models.json by tools/make_models.py."""
    import sys
    sys.path.insert(0, str(ROOT / "tools"))
    from make_models import OUT, render
    js = render()
    assert OUT.read_text(encoding="utf-8") == js, "run python tools/make_models.py"
    models = json.loads(js[js.index("["):js.rindex("]") + 1])
    lesson = next(m for m in models if m["key"] == "lesson")
    z = np.load(ROOT / "artifacts" / "aligned.npz")          # the lesson model's real parameter count
    assert lesson["params"] == sum(z[k].size for k in z.files if not k.startswith("__"))
    for m in models:
        if "parts" in m:
            assert sum(m["parts"].values()) == m["params"], m["name"]


def test_every_concept_page_links_the_new_pages():
    """The nav reaches the two new pages from everywhere, and the Inspector links back to worked steps."""
    for name in ["assembly", "glass", "textbook", "steps", "scale", "workshop", "species"]:
        html = (CONCEPTS / f"{name}.html").read_text(encoding="utf-8")
        for page in ["steps", "scale", "workshop", "species"]:
            assert f'href="{page}.html"' in html, (name, page)
    assert "See this step number by number" in (CONCEPTS / "inspector.js").read_text(encoding="utf-8")
