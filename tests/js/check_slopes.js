/* v82: the backward pass in the "Every unit" view. For the 100-layer twin reading the question, the slope of
   -ln P(next character) at one position: checks the unit-by-unit slopes of web/public/js/units.js (slopes) against
   grad.js's tape, the chain rule identities around every norm, finite differences on the loss, and one step of
   gradient descent. Prints JSON; tests/test_units.py reads it. */
const fs = require("fs"), path = require("path"), ROOT = path.resolve(__dirname, "../..");
const C = require(path.join(ROOT, "tools/cent_load.js"))(), w = {};
new Function("window", fs.readFileSync(path.join(ROOT, "docs/centurion_record.js"), "utf8"))(w);
new Function("window", fs.readFileSync(path.join(ROOT, "web/public/js/units.js"), "utf8"))(w);
const U = w.UNITS, REC = w.CENT_RECORD, m = C.unpack(REC.weights.c100_0), D = C.data(fs.readFileSync(path.join(ROOT, "data/pretrain.txt"), "utf8"));
const text = REC.question, ids = Array.from(D.enc(text)), d = m.cfg.d, V = m.cfg.V;
const lossAt = (t, target, passes) => { const tr = m.trace(ids, { passes }), lg = Array.from(tr.logits.data.slice(t * V, t * V + V)), mx = Math.max(...lg), z = lg.reduce((a, v) => a + Math.exp(v - mx), 0); return -(lg[target] - mx - Math.log(z)); };
const rel = (a, b) => Math.abs(a - b) / Math.max(1e-9, Math.abs(a) + Math.abs(b));
const res = [];
for (const [t, passes] of [[ids.length - 2, 1], [ids.length - 2, 2], [10, 1]]) {
  const target = ids[t + 1], tg = m.traceGrad(ids, t, target, { passes }), S = U.stages(m, tg, ids, t, { chars: i => D.chars[i], pass2: passes === 2 }), info = U.slopes(m, tg, S);
  const rowS = tg.R + t, row = (a, n) => Array.from(a.slice(rowS * n, rowS * n + n)), by = new Map(S.map(s => [s.id, s]));
  let worst = { headShare: 0, denseA: 0, router: 0, norm1: 0, norm2: 0, fnorm: 0, edgeShare: 0 };
  // the head is used at row t only for this loss: its full slope equals the unit view's per-edge slopes
  const out = S[S.length - 1], fn = by.get("fnorm"), gH = tg.pgrad.get(m.named.find(p => p.name === "head"));
  for (let j = 0; j < d; j++) for (let v = 0; v < V; v++) worst.headShare = Math.max(worst.headShare, Math.abs(gH[j * V + v] - fn.out[j] * out.gz[v]));
  const inc = U.incoming(S, out.idx, ids[t + 1]); inc.forEach(e => { worst.edgeShare = Math.max(worst.edgeShare, Math.abs(e.s - gH[e.i * V + ids[t + 1]])); });
  for (const s of S) {
    const r = s.r, key = s.id.slice(s.id.indexOf(".") + 1);
    if (key === "a" && r.T.a) worst.denseA = Math.max(worst.denseA, ...row(r.T.a.grad, s.n).map((g, j) => Math.abs(g - s.gz[j])));
    if (key === "r" && r.T.router) worst.router = Math.max(worst.router, ...row(r.T.router.grad, s.n).map((g, j) => Math.abs(g - s.gz[j])));
    // dL/dh_in = (through the norm) + (straight along the residual): the identities hold for every layer
    if (key === "n1") { const add1 = by.get(s.id.replace("n1", "add1")), hin = row(r.T.hin.grad, d); worst.norm1 = Math.max(worst.norm1, ...hin.map((g, j) => Math.abs(g - s.gz[j] - add1.gout[j]))); }
    if (key === "n2") { const add2 = by.get(s.id.replace("n2", "add2")), hm = row(r.T.hmid.grad, d); worst.norm2 = Math.max(worst.norm2, ...hm.map((g, j) => Math.abs(g - s.gz[j] - add2.gout[j]))); }
  }
  // the final norm: dL/dh from the tape against the norm's chain rule worked here
  const hf = row(tg.hidden.data, d), gf = m.named.find(p => p.name === "final.norm").data, rr = 1 / Math.sqrt(hf.reduce((a, v) => a + v * v, 0) / d + 1e-5);
  let dot = 0; for (let j = 0; j < d; j++) dot += fn.gout[j] * gf[j] * hf[j];
  hf.forEach((x, j) => { worst.fnorm = Math.max(worst.fnorm, Math.abs(fn.gz[j] - (fn.gout[j] * gf[j] * rr - x * rr ** 3 * dot / d))); });
  // finite differences on the loss for the three largest slopes of a few matrices
  const fd = [];
  for (const name of ["head", "L100.ffn.W2", "L100.mix.out", "L60.router", "L4.att.in", "embed"].filter(n => m.named.some(p => p.name === n))) {
    const p = m.named.find(q => q.name === name), g = tg.pgrad.get(p), top = Array.from(g.keys()).sort((a, b) => Math.abs(g[b]) - Math.abs(g[a])).slice(0, 2);
    // three step sizes: float32 rounding swamps a small step on a tiny slope, and a large one can flip an expert choice (top-k routing
    // is not smooth), so the closer of the two is kept
    for (const i of top) { const one = h => { const old = p.data[i]; p.data[i] = old + h; const lp = lossAt(t, target, passes); p.data[i] = old - h; const lm = lossAt(t, target, passes); p.data[i] = old; return (lp - lm) / (2 * h); };
      const f = [1e-2, 1e-3, 3e-4].map(one).sort((a, b) => rel(g[i], a) - rel(g[i], b))[0]; fd.push({ name, i, grad: g[i], fd: f, rel: rel(g[i], f) }); }
  }
  // one step of plain gradient descent on every weight lowers this character's loss
  const steps = [0.01, 0.1, 0.3].map(eta => { const save = m.named.map(p => Float32Array.from(p.data)); m.named.forEach(p => { const g = tg.pgrad.get(p); for (let i = 0; i < p.size; i++) p.data[i] -= eta * g[i]; });
    const after = lossAt(t, target, passes); m.named.forEach((p, k) => p.data.set(save[k])); return { eta, before: tg.loss, after }; });
  const zero = S.filter(s => s.gout && s.gout.every(v => v === 0)).map(s => s.id), units = S.reduce((a, s) => a + s.n, 0), withSlope = S.filter(s => s.gout).reduce((a, s) => a + s.n, 0);
  res.push({ t, passes, target: D.chars[target], loss: tg.loss, p: info.p, worst, fd, steps, zero, units, withSlope, gnorm: Math.sqrt(Array.from(tg.pgrad.values()).reduce((a, g) => a + g.reduce((b, v) => b + v * v, 0), 0)) });
}
// the starter: one flower's backward pass, unit by unit, for each answer
const rows = fs.readFileSync(path.join(ROOT, "data/iris.csv"), "utf8").trim().split("\n").slice(1).map(l => { const a = l.split(","); return { x: [+a[2], +a[3]], y: +a[4], split: a[5].trim() }; });
const DS = U.dataset(rows), P = U.init(U.STARTER.seed); U.train(P, DS);
const flower = DS.sc.apply([4.5, 1.5]), starter = [0, 1, 2].map(y => { const B = U.backprop(P, flower, y), P2 = U.clone(P); U.step(P2, { gW: B.gW, gb: B.gb }, U.STARTER.lr); return { y, loss: B.loss, after: U.backprop(P2, flower, y).loss, dz: B.dz, da: B.da, gW: B.gW, gb: B.gb }; });
console.log(JSON.stringify({ twin: res, starter: { P, x: flower, runs: starter } }));
