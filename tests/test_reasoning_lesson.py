"""The Reasoning models lesson. reasoning.py's texts follow the lamp rule; the recorded test answers are what the shipped
seed-0 models write in Python; and the browser's code (trainer.js + web/public/js/reason.js) writes the same text as
the Python greedy loop. The page build reruns every recorded answer with the browser's code too."""
import json
import shutil
import subprocess

import pytest

from transparent_transformer import paths, reasoning as R
from transparent_transformer.transformer import GPT

NODE = shutil.which("node")
REC = paths.ARTIFACTS / "reasoning.json"


def test_texts_follow_the_lamp_rule():
    assert R.target([1, 0, 1, 1], "direct") == "1." and R.target([1, 0, 1, 1], "working") == "1,1,0,1=1."
    assert R.prompt([1, 0], "working") == "10:" and R.answer_of("10:1,1=1.") == "1" and R.answer_of("10=") is None
    for p in ([0, 0], [1, 1, 1], [0, 1, 1, 0, 1]):
        run, ans = R.solve(p)
        assert ans == sum(p) % 2 and run[-1] == ans


@pytest.mark.skipif(not REC.exists(), reason="run python -m transparent_transformer.reasoning first")
def test_recorded_answers_are_what_the_models_write():
    rec = json.loads(REC.read_text())
    for run in (r for r in rec["runs"] if r["seed"] == 0):
        model = GPT.load(paths.ARTIFACTS / "reasoning" / f"{run['style']}_0.npz")
        for k in ("2", "7", "12"):
            lists = rec["tests"][k][:20]
            assert [R.greedy(model, R.prompt([int(c) for c in p], run["style"])) for p in lists] == run["results"][k]["wrote"][:20]


@pytest.mark.skipif(NODE is None or not REC.exists(), reason="needs Node.js and the recorded models")
def test_browser_code_writes_the_same_text():
    rec = json.loads(REC.read_text())
    lists = rec["tests"]["9"][:15]
    js = f"""
const fs = require("fs"), w = {{}}; new Function("window", fs.readFileSync("docs/reasoning_models.js", "utf8"))(w);
new Function("window", fs.readFileSync("web/public/js/reason.js", "utf8"))(w);
const T = require("./docs/trainer.js"), out = {{}};
for (const s of ["direct", "working"]) {{ const m = T.importJSON(w.REASONING.models[s]).model; out[s] = {json.dumps(lists)}.map(p => w.REASON.wrote(w.REASON.think(m, p, s))); }}
console.log(JSON.stringify(out));"""
    got = json.loads(subprocess.run([NODE, "-e", js], capture_output=True, text=True, check=True, cwd=paths.ROOT).stdout)
    for s in ("direct", "working"):
        model = GPT.load(paths.ARTIFACTS / "reasoning" / f"{s}_0.npz")
        assert got[s] == [R.greedy(model, R.prompt([int(c) for c in p], s)) for p in lists]
