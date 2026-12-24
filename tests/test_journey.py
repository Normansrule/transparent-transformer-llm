"""The journey (docs/learn/journey.html) and the journey bar on Track D's stage pages. The page's station code
(web/public/js/journey-core.js) must give the same answers as the Python package: base, SFT and aligned greedy
answers, the tool-use model inside the harness, and the gradient-descent teaching run; the built page must carry
the answers the build computed; every Track D stage must carry the bar with its own stage number."""
import json
import re
import shutil
import subprocess

import pytest

from transparent_transformer import paths
from transparent_transformer.agent_harness import PARTS, Session
from transparent_transformer.sampling import generate
from transparent_transformer.tokenizer import BPETokenizer
from transparent_transformer.tool_use import LocalClient
from transparent_transformer.transformer import GPT

NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="needs Node.js")
Q = "What is the weather in Los Angeles?"
PAGE = paths.ROOT / "docs" / "learn" / "journey.html"
RUN = """
const vm = require("vm"), fs = require("fs");
const ctx = { console, TextEncoder, TextDecoder, Float32Array, Float64Array, Uint8Array, Math, JSON, Array, Map, Set, Object, Number, String, Infinity, isFinite,
              atob: s => Buffer.from(s, "base64").toString("binary"), document: { querySelector: () => null } };
ctx.window = ctx; ctx.globalThis = ctx; vm.createContext(ctx);
for (const f of ["docs/model.js", "docs/engine.js", "docs/concepts/trace.js", "web/public/js/tb.js", "docs/agent.js", "docs/agent_harness.js", "docs/trainer.js", "web/public/js/journey-core.js"])
  vm.runInContext(fs.readFileSync(f, "utf8"), ctx, { filename: f });
const J = ctx.JOURNEY, Q = %s;
const t = J.teach(Q);
console.log(JSON.stringify({ tokens: J.tokens(Q), versions: J.versions(Q), turn: J.turn(Q), teach: t.log.map(x => ({ step: x.step, loss: x.loss, said: x.said })), hit: t.hit,
  swapped: J.machine(Q, { blocks: [1, 0] }).answer, bytes: J.input(Q).bytes.length }));
"""


@pytest.fixture(scope="module")
def js():
    out = subprocess.run([NODE, "-e", RUN % json.dumps(Q)], capture_output=True, text=True, check=True, cwd=paths.ROOT, timeout=300).stdout
    return json.loads(out)


def built():
    html = PAGE.read_text(encoding="utf-8")
    m = re.search(r'<script type="application/json" id="jr-data">(.*?)</script>', html, re.S)
    return html, json.loads(m.group(1))


def test_three_versions_match_python(js):
    tok = BPETokenizer.load(paths.TOKENIZER)
    end, ids = tok.special["<|end|>"], tok.encode(f"<|user|>{Q}<|assistant|>")
    assert [t["id"] for t in js["tokens"]] == ids and len(ids) == 11 and js["bytes"] == len(Q.encode()) == 35
    for name, path, n in (("base", paths.BASE_MODEL, 40), ("sft", paths.SFT_MODEL, 24), ("aligned", paths.ALIGNED_MODEL, 24)):
        out = generate(GPT.load(path), ids, max_new_tokens=n, stop_id=end, temperature=0.0)
        assert tok.decode(out).strip() == js["versions"][name]["text"], name
    assert js["versions"]["aligned"]["text"] == "I cannot see live weather data, but Los Angeles is usually sunny and warm."
    assert js["versions"]["sft"]["text"] == "Right now it is 75 degrees and sunny in Los Angeles."


def test_swapped_blocks_match_python(js):
    tok, model = BPETokenizer.load(paths.TOKENIZER), GPT.load(paths.ALIGNED_MODEL)
    model.blocks = [model.blocks[1], model.blocks[0]]
    out = generate(model, tok.encode(f"<|user|>{Q}<|assistant|>"), max_new_tokens=24, stop_id=tok.special["<|end|>"], temperature=0.0)
    assert tok.decode(out).strip() == js["swapped"]


def test_harness_turn_matches_python(js):
    t = Session(LocalClient(), list(PARTS)).ask(Q)
    assert t["answer"] == js["turn"]["answer"] == "It is 57 degrees and foggy in Los Angeles."
    assert [s["reply"] for s in t["steps"]] == [s["reply"] for s in js["turn"]["steps"]]
    assert js["turn"]["steps"][0]["reply"] == "<tool>weather Los Angeles</tool>"


def test_teaching_run_reaches_the_answer(js):
    log = js["teach"]
    assert js["hit"] == 4 and log[4]["said"] == js["versions"]["aligned"]["text"]
    assert all(a["loss"] > b["loss"] for a, b in zip(log[2:], log[3:]))       # falls every step once past the first wobble
    assert abs(log[0]["loss"] - 4.910) < 5e-4 and log[-1]["loss"] < 0.06


def test_built_page_carries_the_same_numbers(js):
    html, d = built()
    assert d["Q"] == Q and d["build"]["greedy"] == js["versions"]["aligned"]["text"] and d["build"]["turn"] == js["turn"]["answer"]
    assert d["build"]["hit"] == js["hit"]
    for a, b in zip(d["build"]["teach"], js["teach"]):
        assert a["said"] == b["said"] and abs(a["loss"] - b["loss"]) < 1e-9
    assert len(d["stations"]) == 10 and html.count('class="jr-st"') == 10
    log = json.loads((paths.ROOT / "artifacts" / "pretrain_log.json").read_text())
    assert d["log"]["val"] == log["val_loss"] and d["log"]["steps"][-1] == log["steps"][-1]


def test_every_track_d_stage_has_the_bar():
    course = json.loads((paths.ROOT / "design" / "course.json").read_text())
    D = next(t for t in course["tracks"] if t["key"] == "D")["lessons"]
    for n, l in enumerate(D, 1):
        if not l["href"].startswith("learn/"):
            continue                                                   # the attention stage gets it from tb-attach.js
        html = (paths.ROOT / "docs" / l["href"]).read_text(encoding="utf-8")
        assert 'class="jbar"' in html and f"Stage {n} of {len(D)}" in html, l["id"]
        assert "journey.html#station-" in html, l["id"]
    data = (paths.ROOT / "docs" / "learn" / "data" / "course.js").read_text()
    assert '"journey"' in data and '"attention"' in data
