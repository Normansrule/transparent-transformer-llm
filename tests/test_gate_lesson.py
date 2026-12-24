"""The gated attention lesson. tools/gate_race.js trains attention with a sigmoid gate on each head's output (Qiu et
al., 2025) on the update task, with the same setup as tools/update_race.js. Plain attention retrained there must match
the update race exactly, web/public/js/hybrid.js must run the gated block token by token like grad.js's parallel pass,
the gate must cost d x d weights per block, and the recorded models (docs/gate_record.js) must give their recorded
shares when rerun."""
import json
import shutil
import subprocess

import pytest

from transparent_transformer import paths

NODE = shutil.which("node")
REC = paths.ROOT / "docs" / "gate_record.js"
UREC = paths.ROOT / "docs" / "update_record.js"
pytestmark = pytest.mark.skipif(NODE is None, reason="needs Node.js")

LOAD = """
const fs = require("fs"), G = require("./docs/concepts/grad.js"), H = {};
const UR = require("./tools/update_race.js"), GR = require("./tools/gate_race.js");
Object.assign(G.SPECIES, UR.STACKS, GR.STACKS);
new Function("window", fs.readFileSync("web/public/js/hybrid.js", "utf8"))(H);
const rec = f => { const s = fs.readFileSync(f, "utf8"); return JSON.parse(s.slice(s.indexOf("{"), s.lastIndexOf("}") + 1)); };
"""


def node(js: str):
    return json.loads(subprocess.run([NODE, "-e", LOAD + js], capture_output=True, text=True, check=True, cwd=paths.ROOT).stdout)


def test_gate_costs_d_by_d_and_runs_token_by_token():
    got = node("""
const out = {};
for (const k of ["gatt4", "gdn_gatt", "att4"]) {
  const net = new G.Net(k, Object.assign({ seed: 5 }, UR.CFG)), b = UR.updateBatch(G.rng(11), 1, 48, 8, 16);
  const lg = net.forward(b.keys, b.vals, 1, b.T).data, run = H.HYBRID.runner(net, G); let md = 0, gates = 0;
  for (let t = 0; t < b.T; t++) {
    run.feed(b.keys[t], b.vals[t]).forEach((v, j) => (md = Math.max(md, Math.abs(v - lg[t * UR.CFG.V + j]))));
    gates += run.mem.filter(m => m.gate && m.gate.every(g => g > 0 && g < 1)).length;
  }
  out[k] = [md, net.params.reduce((a, p) => a + p.data.length, 0), gates, b.T];
}
console.log(JSON.stringify([out, UR.CFG.d]));""")
    out, d = got
    for k, (md, *_rest) in out.items():
        assert md < 1e-4, k
    assert out["gatt4"][1] - out["att4"][1] == 4 * d * d       # one d x d gate map per attention block
    assert out["gatt4"][2] == 4 * out["gatt4"][3]              # every block, every token, gates strictly inside (0, 1)
    assert out["gdn_gatt"][2] == out["gdn_gatt"][3] and out["att4"][2] == 0


@pytest.mark.skipif(not (REC.exists() and UREC.exists()), reason="run node tools/gate_race.js first")
def test_record_matches_the_update_race_and_reruns_exactly():
    got = node("""
const R = rec("docs/gate_record.js"), U = rec("docs/update_record.js");
Object.assign(G.SPECIES, R.stacks);
const same = ["cfg", "steps", "lr", "batch", "tests", "queries", "seeds"].every(k => JSON.stringify(R[k]) === JSON.stringify(U[k]));
const att = R.seeds.map(s => { const a = R.runs.find(r => r.kind === "att4" && r.seed === s), b = U.runs.find(r => r.kind === "att4" && r.seed === s);
  return JSON.stringify([a.latest, a.stale, a.curve]) === JSON.stringify([b.latest, b.stale, b.curve]); });
const out = [];
for (const r of R.runs) {
  if (!r.weights) continue;
  const net = new G.Net(r.kind, Object.assign({ seed: 1 }, R.cfg));
  r.weights.forEach((w, i) => { const u = Buffer.from(w, "base64"); net.params[i].data.set(new Float32Array(u.buffer, u.byteOffset, u.length / 4)); });
  const now = R.tests.map(([w, k]) => UR.score(net, G.rng(99 + w * 100 + k), 256, w, k, R.queries));
  out.push([r.kind, now.map(x => x.latest), r.latest, now.map(x => x.stale), r.stale]);
}
console.log(JSON.stringify([same, att, out, R.runs.length, R.seeds]));""")
    same, att, out, n_runs, seeds = got
    assert same and all(att)
    assert seeds == [0, 1] and n_runs == 6
    assert sorted(k for k, *_ in out) == ["att4", "gatt4", "gdn_gatt"]
    for kind, latest, rec_latest, stale, rec_stale in out:
        assert latest == rec_latest and stale == rec_stale, kind
