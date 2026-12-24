"""The Learning to think lesson. grpo.py's reward looks only at the answer; a group's advantages follow the GRPO formula;
the recorded runs moved towards thinking; and the browser's code (trainer.js + reason.js) gives the shipped models the
same next-token chances as Python and scores a group the way grpo_step does."""
import json
import shutil
import subprocess

import numpy as np
import pytest

from transparent_transformer import grpo, paths, reasoning as R
from transparent_transformer.transformer import GPT

NODE = shutil.which("node")
REC = paths.ARTIFACTS / "grpo.json"


def test_reward_checks_only_the_answer():
    p = [1, 0, 1, 1]
    assert grpo.reward(p, R.encode("1,1,0,1=1.")) == 1.0 and grpo.reward(p, R.encode("=1.")) == 1.0
    assert grpo.reward(p, R.encode("0,0,0,0=1.")) == 1.0          # wrong working, right answer: still 1
    assert grpo.reward(p, R.encode("=0.")) == 0.0 and grpo.reward(p, R.encode("1,1,0")) == 0.0
    assert grpo.thinks("1,1=0.") and not grpo.thinks("=0.")


@pytest.mark.skipif(not REC.exists(), reason="run python -m transparent_transformer.grpo first")
def test_recorded_runs_learned_to_think():
    rec = json.loads(REC.read_text())
    for run in rec["runs"]:
        ks = [str(k) for k in range(rec["rl_k"][0], rec["rl_k"][1] + 1)]
        mean = lambda when, f: sum(run[when][k][f] for k in ks) / len(ks)
        assert 0.3 < mean("before", "think") < 0.7
        assert mean("after", "think") > 0.95 and mean("after", "right") > mean("before", "right")
        assert run["rl_log"][-1]["length"] > run["rl_log"][0]["length"]


@pytest.mark.skipif(NODE is None or not REC.exists(), reason="needs Node.js and the recorded models")
def test_browser_code_matches_python():
    prompts = ["1011:", "110:1,0,", "0110101101:"]
    js = f"""
const fs = require("fs"), w = {{}}; new Function("window", fs.readFileSync("docs/think_models.js", "utf8"))(w);
w.Trainer = require("./docs/trainer.js"); new Function("window", fs.readFileSync("web/public/js/reason.js", "utf8"))(w);
const out = {{}};
for (const k of ["before", "after"]) {{ const m = w.Trainer.importJSON(w.THINK.models[k]).model; out[k] = {json.dumps(prompts)}.map(p => Array.from(m.lastLogits(w.REASON.enc(p)))); }}
out.group = w.REASON.group(w.Trainer.importJSON(w.THINK.models.before).model, "1101101", 8, 1, w.Trainer.rng(3));
console.log(JSON.stringify(out));"""
    got = json.loads(subprocess.run([NODE, "-e", js], capture_output=True, text=True, check=True, cwd=paths.ROOT).stdout)
    for k in ("before", "after"):
        model = GPT.load(grpo.DIR / f"{k}_0.npz")
        for p, lg in zip(prompts, got[k]):
            want = model.forward(np.array([R.encode(p)]))[0, -1]
            assert np.allclose(want, lg, atol=2e-4)
    g, presses = got["group"], [1, 1, 0, 1, 1, 0, 1]
    r = np.array([grpo.reward(presses, R.encode(row["w"])) for row in g["rows"]])
    adv = (r - r.mean()) / (r.std() + 1e-6) if r.std() > 0 else np.zeros_like(r)
    assert [row["r"] for row in g["rows"]] == r.tolist() and np.allclose([row["adv"] for row in g["rows"]], adv)
