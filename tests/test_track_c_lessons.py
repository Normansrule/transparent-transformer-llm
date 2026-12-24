"""Track C in the living textbook's format (docs/learn/{digits,bp-hand,optimizers}.html, built from web/src/pages).

Stage C2 (digits): the network in docs/mlp.js, run here in NumPy, gets the same 298 of 300 test digits right as the
page says, misses the same two, and loses the same digits when a neuron is switched off. Stage C3 (bp-hand) is checked
by tests/test_backprop_by_hand.py. Stage C5 (optimizers): artifacts/optimizers.json is what tools/make_optimizers.py
produces, and the browser trainer (web/public/js/optim.js) re-runs every run to the same answers. Each page keeps the
original textbook format."""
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
TRACK_C = next(t for t in COURSE["tracks"] if t["key"] == "C")
NEW = ["digits", "bp-hand", "net-steps", "optimizers", "lm-steps"]
OPT = json.loads((ROOT / "artifacts" / "optimizers.json").read_text(encoding="utf-8"))
node = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")


def mlp():
    src = (ROOT / "docs" / "mlp.js").read_text(encoding="utf-8")
    return json.loads(src[src.index("{"):src.rindex("}") + 1])


def digits_right(M, off=(set(), set())):
    X = np.array([d[0] for d in M["demo"]]); y = np.array([d[1] for d in M["demo"]])
    a = X
    for l in range(3):
        z = a @ np.array(M["W"][l]) + np.array(M["b"][l])
        if l < 2:
            a = 1 / (1 + np.exp(-z)); a[:, sorted(off[l])] = 0
        else:
            a = z
    return a.argmax(1) == y


def test_digits_network_reads_the_same_digits_as_the_page():
    M = mlp()
    assert M["sizes"] == [784, 16, 16, 10]
    assert sum(np.array(w).size for w in M["W"]) + sum(len(b) for b in M["b"]) == 13002
    ok = digits_right(M)
    assert ok.sum() == 298 and np.flatnonzero(~ok).tolist() == [202, 243]
    worst1 = min(range(16), key=lambda j: digits_right(M, ({j}, set())).sum())
    assert worst1 == 0 and digits_right(M, ({0}, set())).sum() == 287
    assert min(digits_right(M, (set(), {j})).sum() for j in range(16)) == 297


def test_optimizer_artifact_is_what_the_script_writes():
    sys.path.insert(0, str(ROOT / "tools"))
    import make_optimizers as mo
    from transparent_transformer import logic_gates as lg
    T = OPT["tasks"]["xor"]
    X, Y = np.array(T["X"]), np.array(T["Y"])
    for s in (0, 7):
        assert [[W.tolist(), b.tolist()] for W, b in lg.init(T["sizes"], s)] == T["inits"][s]
    for opt in ("gd", "momentum", "adam"):
        r = next(r for r in T["grid"][opt] if r["lr"] == T["best"][opt])
        got = [mo.run(opt, lg.init(T["sizes"], s), X, Y, r["lr"])[0] for s in range(OPT["seeds"])]
        assert got == r["per_seed"], opt
        assert np.allclose(mo.run(opt, lg.init(T["sizes"], 0), X, Y, r["lr"], every=10)[2], T["curves"][opt], atol=1e-6)


@node
def test_browser_trainer_reruns_every_optimizer_run():
    out = json.loads(subprocess.run(["node", str(ROOT / "tests" / "js" / "check_c5.js")], capture_output=True, text=True,
                                    check=True, timeout=600).stdout)
    exact = total = 0
    for key, T in OPT["tasks"].items():
        for opt, rows in T["grid"].items():
            assert np.allclose(out[key]["curves"][opt], T["curves"][opt], atol=2e-6), (key, opt)
            for r, js in zip(rows, out[key]["grid"][opt]):
                total += 1; exact += js == r["per_seed"]
                assert abs(sum(v is not None for v in js) - r["solved"]) <= 1, (key, opt, r["lr"])
                if key == "xor":
                    assert js == r["per_seed"], (key, opt, r["lr"])
    # at the largest rates, NumPy's and JavaScript's different order of additions (last-decimal differences) can send a
    # run somewhere else: the page says so when it happens. All but a few settings must match start for start.
    assert total == 30 and exact >= 27


def test_track_c_lessons_keep_the_textbook_format():
    ids = [l["id"] for l in TRACK_C["lessons"]]
    assert ids == ["gates", "digits", "bp-hand", "net-steps", "c4", "optimizers", "lm-steps", "codec", "harness-steps", "agent"]
    for lid in NEW:
        html = (LEARN / f"{lid}.html").read_text(encoding="utf-8")
        for css in ["../concepts/riso.css", "../concepts/textbook.css", "../concepts/concepts.css"]:
            assert css in html, f"{lid}: the original textbook look needs {css}"
        assert re.findall(r'data-angle-section="(\w+)"', html) == ["intuition", "picture", "math", "hand", "code", "try", "check"], lid
        assert '<form class="quiz"' in html and 'class="refs"' in html and 'data-lesson="' + lid + '"' in html
        assert len(re.findall(r'data-map-id="', html)) == len(TRACK_C["lessons"])
        assert not re.search(r"(?<![\\t])exttt|(?<![\\a-z])rangle|[\x09\x0d\x0c]", html.split("<main", 1)[1]), f"{lid}: a TeX backslash was eaten"
