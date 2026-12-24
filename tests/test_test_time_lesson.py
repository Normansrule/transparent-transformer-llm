"""The Test-time compute lesson. test_time.py's checker, vote and best of N behave as the page says; the recorded scores
follow from the recorded tries; and the browser's versions in reason.js pick the same answers as Python's."""
import json
import shutil
import subprocess

import pytest

from transparent_transformer import paths, test_time as TT

NODE = shutil.which("node")
REC = paths.ARTIFACTS / "test_time.json"


def test_checker_vote_and_best_of():
    p = [1, 0, 1, 1]
    assert TT.checks(p, "1,1,0,1=1.") and not TT.checks(p, "1,1,0,1=0.") and not TT.checks(p, "=1.")
    assert not TT.checks(p, "1,1,0=0.") and not TT.checks(p, "1,0,0,1=1.")
    assert TT.vote(p, ["=0.", "=1.", "=1.", "1,"]) == "1" and TT.vote([1, 0], ["=0.", "=1."]) == "0" and TT.vote(p, ["1,1"]) is None
    assert TT.best_of(p, ["=0.", "=0.", "1,1,0,1=1."]) == "1" and TT.best_of(p, ["=0.", "=0.", "=1."]) == "0"


@pytest.mark.skipif(not REC.exists(), reason="run python -m transparent_transformer.test_time first")
def test_recorded_scores_follow_from_the_tries():
    rec = json.loads(REC.read_text())
    tests = {int(k): [[int(c) for c in p] for p in v] for k, v in rec["tests"].items()}
    assert TT.scores(tests, rec["record"]) == rec["scores"]
    s = rec["scores"]
    trained = [str(k) for k in range(rec["train_k"][0], rec["train_k"][1] + 1)]
    mean = lambda f: sum(f(s[k]) for k in trained) / len(trained)
    assert mean(lambda v: v["vote"]["31"]) > mean(lambda v: v["one"]) + 0.1 and mean(lambda v: v["best"]["7"]) > mean(lambda v: v["one"]) + 0.1


@pytest.mark.skipif(NODE is None or not REC.exists(), reason="needs Node.js and the recorded tries")
def test_browser_picks_the_same_answers():
    rec = json.loads(REC.read_text())
    cases = [(p, rec["record"][k][i][:n]) for k in ("3", "8", "12") for i, p in enumerate(rec["tests"][k][:10]) for n in (1, 7, 31)]
    js = f"""
const fs = require("fs"), w = {{}}; new Function("window", fs.readFileSync("web/public/js/reason.js", "utf8"))(w);
const R = w.REASON, cases = {json.dumps(cases)};
console.log(JSON.stringify(cases.map(([p, ws]) => [R.vote(p, ws), R.bestOf(p, ws), ws.map(x => R.checks(p, x))])));"""
    got = json.loads(subprocess.run([NODE, "-e", js], capture_output=True, text=True, check=True, cwd=paths.ROOT).stdout)
    for (p, ws), (v, b, c) in zip(cases, got):
        q = [int(ch) for ch in p]
        assert v == TT.vote(q, ws) and b == TT.best_of(q, ws) and c == [TT.checks(q, x) for x in ws]
