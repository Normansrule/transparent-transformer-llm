"""The State-space hybrids lesson. web/public/js/hybrid.js runs a grad.js model one token at a time and must give the
same logits as grad.js's parallel pass; the recorded models (docs/hybrid_record.js, from tools/hybrid_race.js) must
give their recorded accuracies when rerun; and the cache sizes quoted for real models follow from their configs."""
import json
import shutil
import subprocess

import pytest

from transparent_transformer import paths

NODE = shutil.which("node")
REC = paths.ROOT / "docs" / "hybrid_record.js"
pytestmark = pytest.mark.skipif(NODE is None, reason="needs Node.js")

LOAD = """
const fs = require("fs"), G = require("./docs/concepts/grad.js"), H = {};
const { STACKS, CFG } = require("./tools/hybrid_race.js");
new Function("window", fs.readFileSync("web/public/js/hybrid.js", "utf8"))(H);
"""


def node(js: str):
    return json.loads(subprocess.run([NODE, "-e", LOAD + js], capture_output=True, text=True, check=True, cwd=paths.ROOT).stdout)


def test_token_by_token_equals_the_parallel_pass():
    got = node("""
const out = {};
for (const k of Object.keys(STACKS)) {
  const net = new G.Net(k, Object.assign({ seed: 5 }, CFG)), b = G.recallBatch(G.rng(11), 1, 32, 16);
  const lg = net.forward(b.keys, b.vals, 1, b.T).data, run = H.HYBRID.runner(net, G); let md = 0;
  for (let t = 0; t < b.T; t++) run.feed(b.keys[t], b.vals[t]).forEach((v, j) => (md = Math.max(md, Math.abs(v - lg[t * CFG.V + j]))));
  out[k] = [md, run.size(), net.state(b.T)];
}
console.log(JSON.stringify(out));""")
    for k, (md, size, state) in got.items():
        assert md < 1e-4, k
        assert size == state, k


def test_real_model_caches():
    got = node("console.log(JSON.stringify([H.HYBRID.kvPerToken(32, 8, 128), H.HYBRID.kvPerToken(12, 2, 256), H.HYBRID.kvPerToken(32, 32, 128)]))")
    mixtral, qwen3_next, llama2 = got
    assert mixtral * 2 * 262144 == 32 * 2**30           # Jamba's table: Mixtral 32GB at 256K tokens, 16-bit
    assert llama2 * 2 * 262144 == 128 * 2**30           # and Llama 2 7B 128GB
    assert qwen3_next * 2 == 24 * 2**10                 # 24 KiB per token in bf16


@pytest.mark.skipif(not REC.exists(), reason="run node tools/hybrid_race.js first")
def test_recorded_models_rerun_exactly():
    got = node("""
const s = fs.readFileSync("docs/hybrid_record.js", "utf8"), R = JSON.parse(s.slice(s.indexOf("{"), s.lastIndexOf("}") + 1));
Object.assign(G.SPECIES, R.stacks);
const out = [];
for (const r of R.runs) {
  if (!r.weights) continue;
  const net = new G.Net(r.kind, Object.assign({ seed: 1 }, R.cfg));
  r.weights.forEach((w, i) => { const u = Buffer.from(w, "base64"); net.params[i].data.set(new Float32Array(u.buffer, u.byteOffset, u.length / 4)); });
  out.push([r.kind, R.test_pairs.map(p => G.accuracy(net, G.rng(99 + p), 256, p, R.queries)), r.final, net.state(64), r.state]);
}
console.log(JSON.stringify(out));""")
    assert got
    for kind, acc, final, state, rec_state in got:
        assert acc == final, kind
        assert state == rec_state, kind
