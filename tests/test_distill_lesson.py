"""The Distillation lesson. distill.py builds each student's text from the teacher's answer as the page says; the
recorded test answers are what the shipped models write in Python; and the browser's code writes the same."""
import json
import shutil
import subprocess

import pytest

from transparent_transformer import distill as DS, grpo, paths, reasoning as R
from transparent_transformer.transformer import GPT

NODE = shutil.which("node")
REC = paths.ARTIFACTS / "distill.json"


def test_student_texts():
    assert DS.text_for("working", "1011", "1,1,0,1=1.") == ("1011:", "1,1,0,1=1.")
    assert DS.text_for("answers", "1011", "1,1,0,1=1.") == ("1011=", "1.")


@pytest.mark.skipif(not REC.exists(), reason="run python -m transparent_transformer.distill first")
def test_recorded_answers_are_what_the_models_write():
    rec = json.loads(REC.read_text())
    models = {"working": GPT.load(DS.DIR / "working_0.npz"), "answers": GPT.load(DS.DIR / "answers_0.npz"), "teacher": GPT.load(grpo.DIR / "after_0.npz")}
    style = {"working": "working", "answers": "direct", "teacher": "working"}
    for who, m in models.items():
        res = rec["teacher"] if who == "teacher" else next(r for r in rec["runs"] if r["kind"] == who and r["seed"] == 0)["results"]
        for k in ("3", "9", "12"):
            lists = rec["tests"][k][:15]
            assert [R.greedy(m, R.prompt([int(c) for c in p], style[who])) for p in lists] == res[k]["wrote"][:15]


@pytest.mark.skipif(NODE is None or not REC.exists(), reason="needs Node.js and the recorded models")
def test_browser_code_writes_the_same_text():
    lists = json.loads(REC.read_text())["tests"]["7"][:12]
    js = f"""
const fs = require("fs"), w = {{}}; new Function("window", fs.readFileSync("docs/distill_models.js", "utf8"))(w);
new Function("window", fs.readFileSync("web/public/js/reason.js", "utf8"))(w);
const T = require("./docs/trainer.js"), out = {{}};
for (const [k, s] of [["working", "working"], ["answers", "direct"]]) {{ const m = T.importJSON(w.DISTILL.models[k]).model; out[k] = {json.dumps(lists)}.map(p => w.REASON.wrote(w.REASON.think(m, p, s))); }}
console.log(JSON.stringify(out));"""
    got = json.loads(subprocess.run([NODE, "-e", js], capture_output=True, text=True, check=True, cwd=paths.ROOT).stdout)
    for k, s in (("working", "working"), ("answers", "direct")):
        m = GPT.load(DS.DIR / f"{k}_0.npz")
        assert got[k] == [R.greedy(m, R.prompt([int(c) for c in p], s)) for p in lists]
