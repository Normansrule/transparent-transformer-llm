// Finite-difference checks for every operation centurion.js adds to grad.js, then for whole Centurion models (every
// feature on, and the loop's two passes). Run: node tests/js/check_centurion.js. Prints the worst relative errors.
const C = require("../../tools/cent_load.js")(), G = C.G, O = C.ops;
const r = G.rng(5), rand = (shape, s = 1) => G.param(shape, () => r.normal() * s);
let worst = 0, fails = [];
function check(name, build, inputs, eps = 1e-2, tol = 3e-2) {
  // loss = sum(out * w) for a fixed random w; compare each input's gradient with central differences
  let w = null;
  const f = () => { const o = build(); if (!w) w = Float32Array.from(o.data, () => r.normal()); let s = 0; for (let i = 0; i < o.size; i++) s += o.data[i] * w[i]; return [o, s]; };
  G.record(() => null); const loss = G.record(() => { const [o] = f(); const t = new G.Tensor(Float32Array.of(0), [1], d => { const g = o.g(); for (let i = 0; i < o.size; i++) g[i] += d[0] * w[i]; }); return t; });
  inputs.forEach(x => (x.grad = null)); G.backward(loss);
  let e = 0;
  for (const x of inputs) for (let k = 0; k < Math.min(12, x.size); k++) {
    const i = Math.floor(r() * x.size), v = x.data[i], an = x.grad ? x.grad[i] : 0;
    x.data[i] = v + eps; G.record(() => null); const a = f()[1]; x.data[i] = v - eps; const b = f()[1]; x.data[i] = v;
    const num = (a - b) / (2 * eps), err = Math.abs(num - an) / Math.max(1e-2, Math.abs(num) + Math.abs(an));
    e = Math.max(e, err);
  }
  G.record(() => null);
  worst = Math.max(worst, e); if (e > tol) fails.push(`${name}: ${e.toFixed(4)}`);
  console.log(name.padEnd(24), e.toExponential(2));
}
const B = 2, T = 5, R = 2, S = R + T;
{ const x = rand([B * T, 8]), g = rand([R, 8]); check("withRegisters", () => O.withRegisters(x, g, B, T), [x, g]); }
{ const x = rand([B * S, 8]); check("dropRegisters", () => O.dropRegisters(x, B, T, R), [x]); }
{ const x = rand([B * S, 8]); check("rope", () => O.rope(x, 2, S, 10000), [x]); }
{ const q = rand([B * S, 8]), k = rand([B * S, 4]), v = rand([B * S, 4]); check("attend GQA window", () => O.attend(q, k, v, B, S, 4, 2, 3, R), [q, k, v]); check("attend global", () => O.attend(q, k, v, B, S, 4, 2, Infinity, 0), [q, k, v]); }
{ const x = rand([6, 4]), y = rand([6, 3]); check("concat", () => O.concat(x, y), [x, y]); }
{ const x = rand([6, 4]), b = rand([4]); check("addRow", () => O.addRow(x, b), [x, b]); }
{ const x = rand([6, 4]), s = rand([1]); check("scaleBy", () => O.scaleBy(x, s), [x, s]); }
{ const x = rand([6, 5]); check("zloss", () => O.zloss(x, 0.7, null), [x]); }
{ const x = rand([6, 1]); const t = Float32Array.of(1, 0, 1, 1, 0, 0); check("bce", () => O.bce(x, t, null), [x]); }
{ const x = rand([4, 5]), P = new Float32Array(20).map(() => r()); for (let i = 0; i < 4; i++) { let s = 0; for (let j = 0; j < 5; j++) s += P[i * 5 + j]; for (let j = 0; j < 5; j++) P[i * 5 + j] /= s; } check("softCE tau 2", () => O.softCE(x, P, 2, null), [x]); }
{ const a = rand([B * S, 4]), b = rand([B * S, 4]); const sel = Uint8Array.of(1, 0, 1, 0, 0, 1, 1, 0, 1, 0); check("rowSelect", () => O.rowSelect(a, b, sel, B, T, R), [a, b]); }
{ const d = 6, h = 4, E = 4, N = 7, ex = k => ({ W1: rand([d, h], 0.5), W3: rand([d, h], 0.5), W2: rand([h, d], 0.5) });
  const x = rand([N, d]), Wr = rand([d, E]), es = [0, 1, 2, 3].map(ex), sh = ex(9), bias = Float32Array.of(0, 0.1, -0.05, 0.02);
  check("moe top-2 + shared", () => O.moe(x, G.matmul(x, Wr), es, sh, bias, 2, false), [x, Wr, ...es.flatMap(e => [e.W1, e.W2, e.W3]), sh.W1]); }
// whole models: the loss of one batch with every feature on, one pass and two
const D = { train: Int32Array.from({ length: 400 }, () => Math.floor(r() * 64)) };
// (draft-and-correct is left off here: its draft is a constant by design, so finite differences would see a path the
// backward pass deliberately ignores; its own weights are checked below with the draft held fixed)
for (const passes of [1, 2]) {
  const m = new C.Model({ L: 8, T: 6, d: 8, Hq: 2, Hkv: 1, R: 2, win: 3, E: 4, topk: 2, eh: 4, ff: 8, f: { correct: false } }, 3), win = C.batch(D.train, G.rng(9), 2, 6 + 3);
  const lossOf = () => { G.record(() => null); const L = m.loss(win, 2, { passes }); G.record(() => null); return L.data[0]; };
  G.record(() => null); const L = G.record(() => m.loss(win, 2, { passes })); G.backward(L);
  let e = 0; const picks = m.params.filter(p => p.grad);
  for (const p of picks) { const i = Math.floor(r() * p.size), v = p.data[i], an = p.grad[i], eps = 5e-3;
    p.data[i] = v + eps; const a = lossOf(); p.data[i] = v - eps; const b = lossOf(); p.data[i] = v;
    const num = (a - b) / (2 * eps), err = Math.abs(num - an) / Math.max(2e-2, Math.abs(num) + Math.abs(an)); if (err > e) e = err; if (err > 0.1) fails.push(`model ${passes} pass ${p.name}: num ${num.toFixed(5)} vs ${an.toFixed(5)}`); }
  m.params.forEach(p => (p.grad = null));
  console.log(`whole model, ${passes} pass`.padEnd(24), e.toExponential(2), `(${picks.length} of ${m.params.length} tensors)`);
}
// draft-and-correct on: parameters that cannot change any draft (the correction weights and gates, and layer 8 after
// the last tap) must match finite differences exactly as before
{
  const m = new C.Model({ L: 8, T: 6, d: 8, Hq: 2, Hkv: 1, R: 2, win: 3, E: 4, topk: 2, eh: 4, ff: 8 }, 4), win = C.batch(D.train, G.rng(10), 2, 9);
  const lossOf = () => { G.record(() => null); const L = m.loss(win, 2, { passes: 2 }); G.record(() => null); return L.data[0]; };
  G.record(() => null); const L = G.record(() => m.loss(win, 2, { passes: 2 })); G.backward(L);
  let e = 0; const picks = m.params.filter(p => /correct|^L8\./.test(p.name));
  for (const p of picks) for (let k = 0; k < 3; k++) { const i = Math.floor(r() * p.size), v = p.data[i], an = p.grad[i], eps = 5e-3;
    p.data[i] = v + eps; const a = lossOf(); p.data[i] = v - eps; const b = lossOf(); p.data[i] = v;
    const num = (a - b) / (2 * eps), err = Math.abs(num - an) / Math.max(2e-2, Math.abs(num) + Math.abs(an)); if (err > e) e = err; if (err > 0.1) fails.push(`correct ${p.name}: ${num} vs ${an}`); }
  m.params.forEach(p => (p.grad = null));
  console.log("draft-and-correct".padEnd(24), e.toExponential(2), `(${picks.length} tensors)`);
}
// the number formats
const back = C.decodeFP8(...Object.values(C.encodeFP8(Float32Array.of(448, -1, 0.3, 1e-9), 1)));
if (back[0] !== 448 || back[1] !== -1 || C.e4m3(0.3) !== 0.3125 || C.bf16(1 + 2 ** -9) !== 1) fails.push("number formats");
if (fails.length) { console.log("FAIL\n" + fails.join("\n")); process.exit(1); }
console.log("ok, worst op error", worst.toExponential(2));
