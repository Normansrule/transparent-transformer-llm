"""Track B in the living textbook's format (docs/learn/{linreg,perceptron-rule,descent,overfit}.html).

artifacts/classic_ml.json must be what tools/make_classic.py writes, its numbers must match independent NumPy routes
(lstsq, eigvalsh, math/verify.py's perceptron), and the browser's web/public/js/classic.js must recompute them. Each
page keeps the original textbook format."""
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
TRACK_B = next(t for t in COURSE["tracks"] if t["key"] == "B")
NEW = ["linreg", "perceptron-rule", "descent", "overfit"]
A = json.loads((ROOT / "artifacts" / "classic_ml.json").read_text(encoding="utf-8"))
node = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")
sys.path.insert(0, str(ROOT / "tools"))
import make_classic as mc  # noqa: E402


def test_artifact_is_what_the_script_writes():
    fresh = json.loads(json.dumps(mc.build(), default=float))
    assert fresh == A


def test_numbers_match_independent_numpy_routes():
    X, sp, test = mc.iris()
    x, y = X[~test, 2], X[~test, 3]
    w, b = np.linalg.lstsq(np.c_[x, np.ones_like(x)], y, rcond=None)[0]
    assert np.isclose(w, A["linreg"]["w"]) and np.isclose(b, A["linreg"]["b"])
    assert A["linreg"]["r2"] == pytest.approx(np.corrcoef(x, y)[0, 1] ** 2)
    H = 2 * np.c_[x, np.ones_like(x)].T @ np.c_[x, np.ones_like(x)] / len(x)
    assert np.allclose(np.linalg.eigvalsh(H), A["descent"]["raw"]["lam"])
    assert A["descent"]["raw"]["steps"] == 685 and A["descent"]["centred"]["steps"] == 21
    sys.path.insert(0, str(ROOT / "math"))
    import verify
    vw, vb, vm, _ = verify.perceptron(np.array([[0, 0], [0, 1], [1, 0], [1, 1]], float), np.array([0, 1, 1, 1]))
    assert vw.tolist() == A["or"]["w"] and vb == A["or"]["b"] and vm == len(A["or"]["log"]) == 5 and A["or"]["bound"] == pytest.approx(27)
    keep = ~test & (sp < 2)
    _, _, m, _ = verify.perceptron(X[keep][:, 2:4], sp[keep])
    assert m == A["iris_perceptron"]["mistakes"] <= A["iris_perceptron"]["bound"]
    assert A["xor"]["epochs"] is None and A["xor"]["mistakes"] == 398
    O = A["overfit"]
    assert O["best_degree"] == 1 and [r["fit"] for r in O["rows"]] == sorted((r["fit"] for r in O["rows"]), reverse=True)
    for r in O["rows"][:6]:                                    # QR agrees with NumPy's own least squares
        z = (X[O["fit_idx"], 0] - O["mu"]) / O["sd"]
        c = np.linalg.lstsq(np.vander(z, r["degree"] + 1, increasing=True), X[O["fit_idx"], 2], rcond=None)[0]
        assert np.allclose(c, r["coef"], rtol=1e-6, atol=1e-8)


@node
def test_browser_recomputes_every_number():
    js = json.loads(subprocess.run(["node", str(ROOT / "tests" / "js" / "check_classic.js")], capture_output=True, text=True,
                                   check=True, timeout=300).stdout)
    for k in ("w", "b", "mse_train", "mse_test"):
        assert js["linreg"][k] == pytest.approx(A["linreg"][k], rel=1e-12)
    for k in ("raw", "centred"):
        assert np.allclose(js["descent"][k]["lam"], A["descent"][k]["lam"], rtol=1e-12)
        assert js["descent"][k]["steps"] == A["descent"][k]["steps"] and js["descent"][k]["diverges_above"]
    assert js["or"]["w"] == A["or"]["w"] and js["or"]["mistakes"] == 5 and js["or"]["bound"] == pytest.approx(27)
    P = A["iris_perceptron"]
    assert js["iris_perceptron"]["mistakes"] == P["mistakes"] and js["iris_perceptron"]["epochs"] == P["epochs"]
    assert js["iris_perceptron"]["bound"] == pytest.approx(P["bound"], rel=1e-12)
    assert js["xor"] == {"epochs": None, "mistakes": 398}
    for a, r in zip(js["overfit"], A["overfit"]["rows"]):
        assert np.allclose(a["coef"], r["coef"], rtol=1e-9, atol=1e-9) and a["fit"] == pytest.approx(r["fit"], rel=1e-9)


def test_track_b_lessons_keep_the_textbook_format():
    assert [l["id"] for l in TRACK_B["lessons"]] == NEW and all(l["kind"] == "lesson" for l in TRACK_B["lessons"])
    for lid in NEW:
        html = (LEARN / f"{lid}.html").read_text(encoding="utf-8")
        for css in ["../concepts/riso.css", "../concepts/textbook.css", "../concepts/concepts.css"]:
            assert css in html, f"{lid}: the original textbook look needs {css}"
        assert re.findall(r'data-angle-section="(\w+)"', html) == ["intuition", "picture", "math", "hand", "code", "try", "check"], lid
        assert '<form class="quiz"' in html and 'class="refs"' in html and 'data-lesson="' + lid + '"' in html
        assert len(re.findall(r'data-map-id="', html)) == len(TRACK_B["lessons"])
        assert not re.search(r"(?<![\\t])exttt|(?<![\\a-z])rangle|[\x09\x0d\x0c]", html.split("<main", 1)[1]), f"{lid}: a TeX backslash was eaten"
