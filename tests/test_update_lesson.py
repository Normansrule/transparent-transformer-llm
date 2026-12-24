"""The keys-that-change lesson. web/public/js/updates.js makes the lists for both training (tools/update_race.js) and
the page; its lists must follow their rules, web/public/js/hybrid.js must run every shipped stack (linear attention too)
token by token like grad.js's parallel pass, and the recorded models (docs/update_record.js) must give their recorded
latest and stale shares when rerun."""
import json
import shutil
import subprocess

import pytest

from transparent_transformer import paths

NODE = shutil.which("node")
REC = paths.ROOT / "docs" / "update_record.js"
pytestmark = pytest.mark.skipif(NODE is None, reason="needs Node.js")

LOAD = """
const fs = require("fs"), G = require("./docs/concepts/grad.js"), H = {};
const { STACKS, CFG, RUN, updateBatch, score } = require("./tools/update_race.js");
Object.assign(G.SPECIES, STACKS);
new Function("window", fs.readFileSync("web/public/js/hybrid.js", "utf8"))(H);
"""


def node(js: str):
    return json.loads(subprocess.run([NODE, "-e", LOAD + js], capture_output=True, text=True, check=True, cwd=paths.ROOT).stdout)


def test_lists_follow_their_rules():
    got = node("""
const out = [];
for (const [w, k] of [[24, 24], [24, 8], [48, 8], [48, 2]]) {
  const b = updateBatch(G.rng(3 + w + k), 4, w, k, 16);
  for (let i = 0; i < 4; i++) {
    const o = i * b.T, last = new Map(), hist = new Map(); let rewrites = 0, same = 0;
    for (let t = 0; t < w; t++) {
      const key = b.keys[o + t], v = b.vals[o + t];
      if (last.has(key)) { rewrites++; if (last.get(key) === v) same++; hist.set(key, (hist.get(key) || []).concat(last.get(key) - 1)); }
      last.set(key, v);
    }
    let bad = 0;
    for (let t = w; t < b.T; t++) {
      const key = b.keys[o + t];
      if (b.vals[o + t] !== 0 || !b.mask[o + t] || b.tgt[o + t] !== last.get(key) - 1 || JSON.stringify(b.old[o + t]) !== JSON.stringify(hist.get(key) || [])) bad++;
    }
    out.push([w, k, last.size, rewrites, same, bad]);
  }
}
console.log(JSON.stringify(out));""")
    for w, k, keys, rewrites, same, bad in got:
        assert keys == k and rewrites == w - k
        assert same == 0 and bad == 0


def test_token_by_token_equals_the_parallel_pass():
    got = node("""
const out = {};
for (const k of RUN.ship) {
  const net = new G.Net(k, Object.assign({ seed: 5 }, CFG)), b = updateBatch(G.rng(11), 1, 48, 8, 16);
  const lg = net.forward(b.keys, b.vals, 1, b.T).data, run = H.HYBRID.runner(net, G); let md = 0;
  for (let t = 0; t < b.T; t++) run.feed(b.keys[t], b.vals[t]).forEach((v, j) => (md = Math.max(md, Math.abs(v - lg[t * CFG.V + j]))));
  out[k] = [md, run.size(), net.state(b.T)];
}
console.log(JSON.stringify(out));""")
    assert set(got) == {"lin4", "delta4", "gdn4", "gdn_last"}
    for k, (md, size, state) in got.items():
        assert md < 1e-4, k
        assert size == state, k
    assert got["lin4"][1][0] == 544                           # 2 heads of 16 x 16 plus a normaliser of 16 each


@pytest.mark.skipif(not REC.exists(), reason="run node tools/update_race.js first")
def test_recorded_models_rerun_exactly():
    got = node("""
const s = fs.readFileSync("docs/update_record.js", "utf8"), R = JSON.parse(s.slice(s.indexOf("{"), s.lastIndexOf("}") + 1));
Object.assign(G.SPECIES, R.stacks);
const out = [];
for (const r of R.runs) {
  if (!r.weights) continue;
  const net = new G.Net(r.kind, Object.assign({ seed: 1 }, R.cfg));
  r.weights.forEach((w, i) => { const u = Buffer.from(w, "base64"); net.params[i].data.set(new Float32Array(u.buffer, u.byteOffset, u.length / 4)); });
  const now = R.tests.map(([w, k]) => score(net, G.rng(99 + w * 100 + k), 256, w, k, R.queries));
  out.push([r.kind, now.map(x => x.latest), r.latest, now.map(x => x.stale), r.stale]);
}
console.log(JSON.stringify([out, R.runs.length, R.steps, R.cfg]));""")
    out, n_runs, steps, cfg = got
    assert n_runs == 12 and steps == 1500 and cfg["d"] == 32
    assert sorted(k for k, *_ in out) == ["delta4", "gdn4", "gdn_last", "lin4"]
    for kind, latest, rec_latest, stale, rec_stale in out:
        assert latest == rec_latest and stale == rec_stale, kind
