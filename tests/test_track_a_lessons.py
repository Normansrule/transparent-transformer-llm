"""Track A in the living textbook's format (docs/learn/{vectors,matrices,slopes,softmax}.html).

artifacts/foundations.json must be what tools/make_foundations.py writes, its numbers must agree with independent NumPy
routes, and the browser's own code (docs/engine.js, tb.js) must recompute them. Each page keeps the original
textbook format."""
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
LEARN = ROOT / "docs" / "learn"
COURSE = json.loads((ROOT / "design" / "course.json").read_text(encoding="utf-8"))
TRACK_A = next(t for t in COURSE["tracks"] if t["key"] == "A")
NEW = ["vectors", "matrices", "slopes", "softmax"]
A = json.loads((ROOT / "artifacts" / "foundations.json").read_text(encoding="utf-8"))
node = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")
sys.path.insert(0, str(ROOT / "tools"))
import make_foundations as mf  # noqa: E402
from transparent_transformer import GPT, paths  # noqa: E402
from transparent_transformer.tokenizer import BPETokenizer  # noqa: E402


def test_artifact_is_what_the_script_writes():
    assert json.loads(json.dumps(mf.build())) == A


def test_numbers_match_independent_numpy_routes():
    tok, m = BPETokenizer.load(paths.TOKENIZER), GPT.load(paths.ALIGNED_MODEL)
    E = m.parameters()["embed.tok"].astype(np.float64)
    s, c, t = (E[tok.encode(w)[0]] for w in (" sunny", " cloudy", " Tokyo"))
    assert A["vectors"]["dot"]["sunny.cloudy"] == pytest.approx(s @ c) and A["vectors"]["dot"]["sunny.Tokyo"] == pytest.approx(s @ t)
    assert A["vectors"]["cos"]["sunny.cloudy"] == pytest.approx(s @ c / np.linalg.norm(s) / np.linalg.norm(c))
    # the loops agree with NumPy on a random multiply, and the slope of GELU with its nudge
    rng = np.random.default_rng(0)
    X, W = rng.normal(size=(5, 7)), rng.normal(size=(7, 3))
    assert np.allclose(mf.matmul(X.tolist(), W.tolist()), X @ W)
    assert A["matrices"]["macs_qkv"] == A["matrices"]["T"] * 64 * 192 == 135168
    for r in A["gelu"]:
        assert r["slope"] == pytest.approx(r["nudge"], abs=1e-8)
    ch = A["chain"]
    assert ch["analytic"] == pytest.approx(ch["slope_gelu"] * ch["x_i"]) and ch["analytic"] == pytest.approx(ch["nudged"], rel=1e-7)
    # softmax: the model's own forward pass, then NumPy without the max trick (the scores are small enough)
    S = A["softmax"]
    z = m.forward(np.array([tok.encode(f"<|user|>{A['question']}<|assistant|>")]))[0, -1].astype(np.float64)
    p = np.exp(z) / np.exp(z).sum()
    assert p.sum() == pytest.approx(1) and [tok.decode([int(k)]) for k in np.argsort(-p)[:6]] == [r[0] for r in S["top"]]
    assert S["ce"] == pytest.approx(-np.log(p[tok.encode(S["answer"])[0]])) and S["uniform_ce"] == pytest.approx(np.log(768))
    for tt, rows in S["temps"].items():
        q = np.exp(z / float(tt)) / np.exp(z / float(tt)).sum()
        assert [r[1] for r in rows] == pytest.approx(np.sort(q)[::-1][:3].tolist())


@node
def test_browser_recomputes_every_number():
    js = json.loads(subprocess.run(["node", str(ROOT / "tests" / "js" / "check_foundations.js")], capture_output=True, text=True,
                                   check=True, timeout=300).stdout)
    near = dict(rel=2e-5, abs=1e-7)                              # float32 weights: Python float64 vs the browser
    V = A["vectors"]
    for k in ("dot", "cos"):
        for pair, v in V[k].items():
            assert js["vectors"][k][pair] == pytest.approx(v, **near)
    for w, nb in V["neighbours"].items():
        assert [n[0] for n in js["vectors"]["neighbours"][w]] == [n[0] for n in nb]
        assert [n[1] for n in js["vectors"]["neighbours"][w]] == pytest.approx([n[1] for n in nb], **near)
    assert js["matrices"]["T"] == A["matrices"]["T"] and js["matrices"]["y"] == pytest.approx(A["matrices"]["y"], **near)
    assert js["matrices"]["Y_first"] == pytest.approx(A["matrices"]["Y_first"], **near)
    for a, b in zip(js["gelu"], A["gelu"]):
        assert a == pytest.approx(b, rel=1e-9, abs=1e-12)
    ch = A["chain"]
    assert js["chain"]["neuron"] == ch["neuron"] and js["chain"]["input"] == ch["input"]
    for k in ("u", "analytic", "nudged"):
        assert js["chain"][k] == pytest.approx(ch[k], **near)
    S = A["softmax"]
    assert [r[0] for r in js["softmax"]["top"]] == [r[0] for r in S["top"]]
    for a, b in zip(js["softmax"]["top"], S["top"]):
        assert a[1:] == pytest.approx(b[1:], **near)
    for k in ("sum_exp", "p_answer", "ce", "entropy"):
        assert js["softmax"][k] == pytest.approx(S[k], **near)
    for tt, rows in S["temps"].items():
        assert [r[1] for r in js["softmax"]["temps"][tt]] == pytest.approx([r[1] for r in rows], **near)


def test_track_a_lessons_keep_the_textbook_format():
    assert [l["id"] for l in TRACK_A["lessons"]] == NEW and all(l["kind"] == "lesson" for l in TRACK_A["lessons"])
    for lid in NEW:
        html = (LEARN / f"{lid}.html").read_text(encoding="utf-8")
        for css in ["../concepts/riso.css", "../concepts/textbook.css", "../concepts/concepts.css"]:
            assert css in html, f"{lid}: the original textbook look needs {css}"
        assert re.findall(r'data-angle-section="(\w+)"', html) == ["intuition", "picture", "math", "hand", "code", "try", "check"], lid
        assert '<form class="quiz"' in html and 'class="refs"' in html and 'data-lesson="' + lid + '"' in html
        assert len(re.findall(r'data-map-id="', html)) == len(TRACK_A["lessons"])
        assert not re.search(r"(?<![\\t])exttt|(?<![\\a-z])rangle|[\x09\x0d\x0c]", html.split("<main", 1)[1]), f"{lid}: a TeX backslash was eaten"
