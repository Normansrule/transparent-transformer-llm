"""The Process reward model lesson. prm.py's step labels mean what the page says; the browser's twin in reason.js gives
the same labels, the same step scores (from docs/prm_models.js) and the same picks as Python's PRM."""
import json
import shutil
import subprocess

import pytest

from transparent_transformer import paths, prm as P

NODE = shutil.which("node")
REC = paths.ARTIFACTS / "prm.json"


def test_labels():
    p = [1, 0, 1, 1]                                    # lamp 1,1,0,1, ends on
    assert P.labels(p, "1,1,0,1=1.") == [(0, 1), (2, 1), (4, 1), (6, 1), (8, 1)]
    assert P.labels(p, "1,0,1,0=0.") == [(0, 1), (2, 0), (4, 1), (6, 1), (8, 1)]   # one slip, then consistent: only the slip is bad
    assert P.labels(p, "1,1,0,1=0.") == [(0, 1), (2, 1), (4, 1), (6, 1), (8, 0)]   # right working, wrong answer
    assert P.labels(p, "1,1,0=0.") == [(0, 1), (2, 1), (4, 1), (6, 0)]             # a state is missing
    assert P.labels(p, "=1.") == [(1, 0)] and P.labels(p, "1,1,") == []           # no working: the answer is not trusted


@pytest.mark.skipif(not REC.exists(), reason="run python -m transparent_transformer.prm first")
def test_record_shape_and_claims():
    rec = json.loads(REC.read_text())
    s, trained = rec["stats"], [str(k) for k in range(rec["train_k"][0], rec["train_k"][1] + 1)]
    mean = lambda f: sum(f(s[k]) for k in trained) / len(trained)
    assert rec["kinds"] == ["own", "planted"] and rec["logs"]["planted"]["rows"] == 2 * rec["logs"]["own"]["rows"]
    assert mean(lambda v: v["planted"]["16"]) > mean(lambda v: v["one"])
    assert mean(lambda v: v["planted"]["16"]) > mean(lambda v: v["own"]["16"])


@pytest.mark.skipif(NODE is None or not REC.exists() or not (paths.ROOT / "docs" / "prm_models.js").exists(), reason="needs Node.js and docs/prm_models.js")
def test_browser_scores_like_python():
    from transparent_transformer.transformer import GPT
    rec, model = json.loads(REC.read_text()), GPT.load(P.DIR / "planted_0.npz")
    cases = [(p, rec["record"][k][i][:8]) for k in ("3", "7", "10") for i, p in enumerate(rec["tests"][k][:4])]
    js = f"""
const fs = require("fs"), w = {{}}; w.Trainer = require("./docs/trainer.js");
new Function("window", fs.readFileSync("docs/prm_models.js", "utf8"))(w);
new Function("window", fs.readFileSync("web/public/js/reason.js", "utf8"))(w);
const R = w.REASON, M = w.Trainer.importJSON(w.PRM.models.planted).model, cases = {json.dumps(cases)};
console.log(JSON.stringify(cases.map(([p, ws]) => [ws.map(x => R.labels(p, x)), ws.map(x => R.prmScores(M, p, x).map(s => s.p)), R.prmPick(M, p, ws)])));"""
    got = json.loads(subprocess.run([NODE, "-e", js], capture_output=True, text=True, check=True, cwd=paths.ROOT).stdout)
    for (p, ws), (lab, sc, pick) in zip(cases, got):
        q = [int(c) for c in p]
        assert lab == [[list(x) for x in P.labels(q, w)] for w in ws]
        for w, s in zip(ws, sc):
            assert s == pytest.approx([v for _, v in P.step_scores(model, q, w)], abs=2e-4)
        assert pick == P.prm_pick(model, q, ws)
