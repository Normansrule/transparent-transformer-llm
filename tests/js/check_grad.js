// Finite-difference check of every backward pass in docs/concepts/grad.js. Prints JSON: worst relative error per op.
// Runs in float64 (Float32Array swapped for Float64Array) so rounding does not hide a wrong derivative.
global.Float32Array = Float64Array;
const G = require("../../docs/concepts/grad.js");
const r = G.rng(42);
const rand = (shape, s = 1, pos = false) => G.param(shape, () => (pos ? 0.2 + Math.abs(r.normal()) * s : r.normal() * s));
function check(name, inputs, build, eps = 1e-5) {
  const W = []; let worst = 0;
  const lossOf = () => { const out = build(); if (!W.length) for (let i = 0; i < out.size; i++) W.push(r.normal()); let s = 0; for (let i = 0; i < out.size; i++) s += W[i] * out.data[i]; return { out, s }; };
  // analytic
  const loss = G.record(() => { const { out } = lossOf(); const l = G.param([1]); const t = new G.Tensor(Float32Array.of(out.data.reduce((a, v, i) => a + W[i] * v, 0)), [1], d => { const g = out.g(); for (let i = 0; i < out.size; i++) g[i] += d[0] * W[i]; }); return t; });
  inputs.forEach(x => (x.grad = null));
  G.backward(loss);
  for (const x of inputs) {
    const ga = x.grad ? Float64Array.from(x.grad) : new Float64Array(x.size);
    const idx = Array.from({ length: Math.min(12, x.size) }, () => r.int(x.size));
    for (const i of idx) {
      const o = x.data[i]; x.data[i] = o + eps; const a = lossOf().s; x.data[i] = o - eps; const b = lossOf().s; x.data[i] = o;
      const num = (a - b) / (2 * eps), err = Math.abs(num - ga[i]) / Math.max(1e-6, Math.abs(num) + Math.abs(ga[i]));
      worst = Math.max(worst, err);
    }
  }
  return [name, worst];
}
const B = 2, T = 5, H = 2, d = 4, N = 3, out = [];
{ const x = rand([3, 4]), W = rand([4, 5]); out.push(check("matmul", [x, W], () => G.matmul(x, W))); }
{ const x = rand([3, 4]), y = rand([3, 4]); out.push(check("add, mul", [x, y], () => G.mul(G.add(x, y), y))); }
{ const x = rand([3, 4]); out.push(check("silu", [x], () => G.silu(x))); }
{ const x = rand([3, 4]), b = rand([4]); out.push(check("softplus", [x, b], () => G.softplus(x, b))); }
{ const x = rand([3, 6]), g = rand([6]); out.push(check("rmsnorm", [x, g], () => G.rmsnorm(x, g))); }
{ const E = rand([7, 4]), Ev = rand([5, 4]), P = rand([T, 4]), ks = Int32Array.from({ length: B * T }, () => r.int(7)), vs = Int32Array.from({ length: B * T }, () => r.int(5)); out.push(check("embedding", [E, Ev, P], () => G.embed(ks, vs, B, T, E, Ev, P))); }
{ const x = rand([3, 6]); out.push(check("columns", [x], () => G.cols(x, 2, 3))); }
{ const q = rand([B * T, d]), k = rand([B * T, d]), v = rand([B * T, d]); out.push(check("softmax attention", [q, k, v], () => G.mix(q, k, v, B, T, H, "softmax"))); }
{ const q = rand([B * T, d]), k = rand([B * T, d]), v = rand([B * T, d]); out.push(check("sliding-window attention", [q, k, v], () => G.mix(q, k, v, B, T, H, "softmax", 3))); }
{ const q = rand([B * T, d]), k = rand([B * T, d]), v = rand([B * T, d]); out.push(check("linear attention", [q, k, v], () => G.mix(q, k, v, B, T, H, "linear"))); }
{ const u = rand([B * T, d]), dt = rand([B * T, d], 0.3, true), Bm = rand([B * T, N]), Cm = rand([B * T, N]), Al = rand([d, N], 0.3), D = rand([d]);
  out.push(check("selective scan", [u, dt, Bm, Cm, Al, D], () => G.scan(u, dt, Bm, Cm, Al, D, B, T))); }
{ const x = rand([3, 6]); out.push(check("length-one heads", [x], () => G.l2norm(x, 2))); }
{ const q = G.l2norm(rand([B * T, d]), H), k = G.l2norm(rand([B * T, d]), H), v = rand([B * T, d]), sp = rand([B * T, H], 0.3, true), Al = rand([H], 0.5), be = rand([B * T, H]);
  [q, k].forEach(t => (t.back = null));
  out.push(check("gated delta rule", [q, k, v, sp, Al, be], () => G.deltaRule(q, k, v, sp, Al, be, B, T, H)));
  out.push(check("delta rule", [q, k, v, be], () => G.deltaRule(q, k, v, null, null, be, B, T, H))); }
{ const lg = rand([6, 5]), tg = Int32Array.from({ length: 6 }, () => r.int(5)), m = Uint8Array.from([1, 0, 1, 1, 0, 1]); out.push(check("cross-entropy", [lg], () => G.crossEntropy(lg, tg, m))); }
G.SPECIES.gdn = { name: "Gated DeltaNet", blocks: ["gdn", "gdn"] }; G.SPECIES.delta = { name: "DeltaNet", blocks: ["delta", "attention"] };
G.SPECIES.gattn = { name: "Gated attention", blocks: ["gattn", "gdn"] };
for (const kind of Object.keys(G.SPECIES)) {
  const net = new G.Net(kind, { K: 6, V: 6, T: 8, d: 8, H: 2, N: 4, ff: 12, seed: 3 }), b = G.recallBatch(G.rng(1), 2, 3, 3, 6, 6);
  out.push(check("whole model: " + kind, net.params.filter((_, i) => i % 3 === 0), () => net.forward(b.keys, b.vals, 2, b.T)));
}
{ const x = rand([3, 4]); out.push(check("sigmoid", [x], () => G.sigmoid(x))); }
console.log(JSON.stringify(Object.fromEntries(out)));
