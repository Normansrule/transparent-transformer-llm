"""Track D in the living textbook's format (docs/learn/{input,tokens,embedding,heads,mlp,residual,sampling}.html,
built from web/src/pages, plus the original docs/concepts/textbook.html as the attention stage).

The lessons let the reader switch parts of the model off and run it again (web/public/js/tb.js, TB.forward). Each
of those experiments is repeated here in the Python package, by switching the same part off in GPT, and the scores
must agree. Also checked: the worked steps each lesson shows exist and match the model, and every lesson page keeps
the original textbook's format (its stylesheets, seven angles, quiz) with the real course in its sidebar."""
import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from transparent_transformer import GPT, paths

ROOT = Path(__file__).resolve().parent.parent
DOCS, LEARN = ROOT / "docs", ROOT / "docs" / "learn"
COURSE = json.loads((ROOT / "design" / "course.json").read_text(encoding="utf-8"))
TRACK_D = next(t for t in COURSE["tracks"] if t["key"] == "D")
NEW = ["input", "tokens", "embedding", "heads", "mlp", "residual", "transformer", "sampling", "pretrain", "backprop", "alignment", "output"]
node = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")


@pytest.fixture(scope="module")
def js():
    out = subprocess.run(["node", str(ROOT / "tests" / "js" / "check_track_d.js"), str(DOCS), str(ROOT / "web")],
                         capture_output=True, text=True, check=True, timeout=300).stdout
    return json.loads(out)


def python_logits(ids, case):
    """The same experiment in the Python package: patch the part that is switched off, run, read the last scores."""
    m = GPT.load(paths.ALIGNED_MODEL)
    for l, b in enumerate(m.blocks):
        H, hd = b.attn.n_heads, b.attn.d_head
        heads = [h for h in range(H) if f"{l}.{h}" in case.get("offHeads", [])]
        if heads:
            f = b.attn.proj.forward
            def proj(x, f=f, heads=heads):
                x = x.copy()
                for h in heads:
                    x[..., h * hd:(h + 1) * hd] = 0
                return f(x)
            b.attn.proj.forward = proj
        dead = sorted(case.get("offNeurons", {}).get(l, []))
        if dead:
            f = b.mlp.down.forward
            def down(x, f=f, dead=dead):
                x = x.copy(); x[..., dead] = 0
                return f(x)
            b.mlp.down.forward = down
        if case.get("act") == "relu":
            b.mlp.act.forward = lambda x: np.maximum(x, 0)
        if case.get("act") == "none":
            b.mlp.act.forward = lambda x: x
        if case.get("noNorm"):
            b.ln1.forward = b.ln2.forward = lambda x: x
        if case.get("noResidual"):
            def block(x, b=b):
                o = b.attn.forward(b.ln1.forward(x))
                return b.mlp.forward(b.ln2.forward(o))
            b.forward = block
    return m.forward(np.array([ids]))[0, -1]


CASES = {"real": {}, "head00": {"offHeads": ["0.0"]}, "heads1": {"offHeads": ["1.0", "1.1", "1.2", "1.3"]},
         "neurons": {"offNeurons": {1: [0, 66, 69, 211, 247]}}, "nomlp": {"offNeurons": {0: range(256), 1: range(256)}},
         "relu": {"act": "relu"}, "linear": {"act": "none"}, "nores": {"noResidual": True}, "nonorm": {"noNorm": True}}


@node
def test_switching_parts_off_matches_the_python_model(js):
    assert js["selfCheck"] < 1e-5                                   # TB.forward = engine.js when nothing is off
    for name, case in CASES.items():
        py = python_logits(js["ids"], case)
        b = np.array(js["cases"][name])
        assert np.abs(py - b).max() < 2e-3, name                    # float32 Python vs float64 browser
        assert int(np.argmax(py)) == int(np.argmax(b)), name
    real = np.array(js["cases"]["real"])
    assert not np.allclose(real, np.array(js["cases"]["nomlp"]))     # the switches really change something


@node
def test_each_lesson_shows_worked_steps_that_match_the_model(js):
    for lesson, s in js["steps"].items():
        assert s["found"] == s["want"], f"{lesson}: a worked step id is missing from concepts/steps.js"
        assert s["worst"] < 1e-3, lesson


def test_track_d_is_the_textbooks_thirteen_stages_and_keeps_its_format():
    stages = [l["title"] for l in TRACK_D["lessons"]]
    assert len(stages) == 13 and stages[0] == "Input text" and stages[4] == "Attention" and stages[-1] == "Final output"
    for lid in NEW:
        html = (LEARN / f"{lid}.html").read_text(encoding="utf-8")
        for css in ["../concepts/riso.css", "../concepts/textbook.css", "../concepts/concepts.css"]:
            assert css in html, f"{lid}: the original textbook look needs {css}"
        angles = re.findall(r'data-angle-section="(\w+)"', html)
        assert angles == ["intuition", "picture", "math", "hand", "code", "try", "check"], lid
        assert '<form class="quiz"' in html and 'class="refs"' in html and 'data-lesson="' + lid + '"' in html
        assert len(re.findall(r'data-map-id="', html)) == 13                     # the real course in the sidebar
        assert not re.search(r"(?<![\\t])exttt|(?<![\\a-z])rangle|[\x09\x0d\x0c]", html.split("<main", 1)[1]), f"{lid}: a TeX backslash was eaten"


def test_the_original_attention_page_joins_the_course_without_changes_to_its_script():
    html = (DOCS / "concepts" / "textbook.html").read_text(encoding="utf-8")
    me = next(l for l in TRACK_D["lessons"] if l["id"] == "attention")
    assert me["kind"] == "lesson" and me["href"] == "concepts/textbook.html"
    assert 'data-lesson="attention"' in html
    for ref in ["../learn/data/course.js", "../learn/js/progress.js", "../learn/js/tb-attach.js", "textbook.js"]:
        assert f'src="{ref}"' in html and (DOCS / "concepts" / ref).is_file(), ref
    course = (LEARN / "data" / "course.js").read_text(encoding="utf-8")
    assert json.loads(course[course.index("{"):course.rindex("}") + 1])["tracks"][3]["lessons"][4]["id"] == "attention"
