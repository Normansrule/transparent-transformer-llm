"""The Gated DeltaNet lesson. grad.js's deltaRule (checked against finite differences in tests/js/check_grad.js) and
web/public/js/hybrid.js, which runs it one token at a time, must agree; the recorded models (docs/delta_record.js, from
tools/delta_race.js) must give their recorded accuracies when rerun; the add-against-overwrite toy and Qwen3-Next's
memory sizes must hold."""
import json
import shutil
import subprocess

import pytest

from transparent_transformer import paths

NODE = shutil.which("node")
REC = paths.ROOT / "docs" / "delta_record.js"
pytestmark = pytest.mark.skipif(NODE is None, reason="needs Node.js")

LOAD = """
const fs = require("fs"), G = require("./docs/concepts/grad.js"), H = {};
const { STACKS, CFG } = require("./tools/delta_race.js");
new Function("window", fs.readFileSync("web/public/js/hybrid.js", "utf8"))(H);
new Function("window", fs.readFileSync("web/public/js/delta-toy.js", "utf8"))(H);
"""


def node(js: str):
    return json.loads(subprocess.run([NODE, "-e", LOAD + js], capture_output=True, text=True, check=True, cwd=paths.ROOT).stdout)


def test_token_by_token_equals_the_parallel_pass():
    got = node("""
const out = {};
for (const k of Object.keys(STACKS)) {
  if (STACKS[k].blocks.includes("linear")) continue;      // the runner covers the shipped kinds
  const net = new G.Net(k, Object.assign({ seed: 5 }, CFG)), b = G.recallBatch(G.rng(11), 1, 32, 16);
  const lg = net.forward(b.keys, b.vals, 1, b.T).data, run = H.HYBRID.runner(net, G); let md = 0;
  for (let t = 0; t < b.T; t++) run.feed(b.keys[t], b.vals[t]).forEach((v, j) => (md = Math.max(md, Math.abs(v - lg[t * CFG.V + j]))));
  out[k] = [md, run.size(), net.state(b.T)];
}
console.log(JSON.stringify(out));""")
    assert set(got) == {"delta4", "gdn4", "gdn_last"}
    for k, (md, size, state) in got.items():
        assert md < 1e-4, k
        assert size == state, k
        assert size[0] == 512                                # a delta-rule block holds as many numbers as a state-space block


def test_one_key_written_twice():
    got = node("console.log(JSON.stringify(H.DELTA_TOY.twice()))")
    assert got == {"add": [8, 3], "delta": [5, 2]}


def test_qwen3_next_memory():
    # configuration_qwen3_next.py: 48 layers, full attention every 4th; 32 value heads, key and value heads of 128
    linear_layers, att_layers = 48 - 48 // 4, 48 // 4
    state = linear_layers * 32 * 128 * 128
    per_token = node(f"console.log(JSON.stringify(H.HYBRID.kvPerToken({att_layers}, 2, 256)))")
    assert state == 18_874_368 and state * 2 == 36 * 2**20
    assert per_token * 2 == 24 * 2**10 and state / per_token == 1536


@pytest.mark.skipif(not REC.exists(), reason="run node tools/delta_race.js first")
def test_recorded_models_rerun_exactly():
    got = node("""
const s = fs.readFileSync("docs/delta_record.js", "utf8"), R = JSON.parse(s.slice(s.indexOf("{"), s.lastIndexOf("}") + 1));
Object.assign(G.SPECIES, R.stacks);
const out = [];
for (const r of R.runs) {
  if (!r.weights) continue;
  const net = new G.Net(r.kind, Object.assign({ seed: 1 }, R.cfg));
  r.weights.forEach((w, i) => { const u = Buffer.from(w, "base64"); net.params[i].data.set(new Float32Array(u.buffer, u.byteOffset, u.length / 4)); });
  out.push([r.kind, R.test_pairs.map(p => G.accuracy(net, G.rng(99 + p), 256, p, R.queries)), r.final, net.state(64), r.state]);
}
console.log(JSON.stringify(out));""")
    assert len(got) == 3
    for kind, now, rec, state, rec_state in got:
        assert now == rec, kind
        assert state == rec_state, kind
