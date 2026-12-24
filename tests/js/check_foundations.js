// Run by tests/test_track_a_lessons.py: the numbers of the four Track A lessons recomputed with the browser's own code
// (docs/model.js, engine.js, concepts/trace.js and the built learn/js/tb.js), for Python to compare with
// artifacts/foundations.json.
const fs = require("fs"), path = require("path"), vm = require("vm");
const root = path.join(__dirname, "..", "..");
const ctx = { console, TextEncoder, TextDecoder, atob: s => Buffer.from(s, "base64").toString("binary"), document: { querySelector: () => null } };
ctx.window = ctx; ctx.globalThis = ctx; vm.createContext(ctx);
for (const f of ["docs/model.js", "docs/engine.js", "docs/concepts/trace.js", "docs/learn/js/tb.js"]) vm.runInContext(fs.readFileSync(path.join(root, f), "utf8"), ctx, { filename: f });
const E = ctx.Engine, TB = ctx.TB, W = E.weights("aligned"), D = E.config.d_model, FF = E.config.d_ff;
const F = JSON.parse(fs.readFileSync(path.join(root, "artifacts", "foundations.json"), "utf8"));
const row = (name, i, n = D) => Array.from(W[name].subarray(i * n, i * n + n)), id = s => E.encode(s)[0];
const dot = (u, v) => u.reduce((s, a, i) => s + a * v[i], 0), cos = (u, v) => dot(u, v) / Math.sqrt(dot(u, u) * dot(v, v));
const ln = (x, g, b) => { const mu = x.reduce((s, v) => s + v, 0) / x.length, va = x.reduce((s, v) => s + (v - mu) ** 2, 0) / x.length; return x.map((v, i) => (v - mu) / Math.sqrt(va + 1e-5) * g[i] + b[i]); };
const A = Math.sqrt(2 / Math.PI), gelu = x => 0.5 * x * (1 + Math.tanh(A * (x + 0.044715 * x ** 3)));
const slope = x => { const t = Math.tanh(A * (x + 0.044715 * x ** 3)); return 0.5 * (1 + t) + 0.5 * x * (1 - t * t) * A * (1 + 3 * 0.044715 * x * x); };
const out = {};
const s = row("embed.tok", id(" sunny")), c = row("embed.tok", id(" cloudy")), t = row("embed.tok", id(" Tokyo"));
out.vectors = { dot: { "sunny.cloudy": dot(s, c), "sunny.Tokyo": dot(s, t) }, cos: { "sunny.cloudy": cos(s, c), "sunny.Tokyo": cos(s, t) },
  neighbours: Object.fromEntries(Object.keys(F.vectors.neighbours).map(w => [w, E.neighbours(w, 5).list.map(n => [n.piece, n.sim])])) };
const ids = E.encode(E.formatPrompt(F.question)), T = ids.length, C = 3 * D, r = F.matrices.row;
const X = ids.map((k, p) => ln(row("embed.tok", k).map((v, i) => v + W["embed.pos"][p * D + i]), W["block0.ln1.g"], W["block0.ln1.b"]));
const Wq = W["block0.attn.qkv.W"], bq = W["block0.attn.qkv.b"];
out.matrices = { T, y: dot(X[r], X[r].map((_, k) => Wq[k * C])) + bq[0], Y_first: Array.from({ length: 6 }, (_, j) => dot(X[r], X[r].map((_, k) => Wq[k * C + j])) + bq[j]) };
const h = 1e-4;
out.gelu = F.gelu.map(q => ({ x: q.x, g: gelu(q.x), slope: slope(q.x), nudge: (gelu(q.x + h) - gelu(q.x - h)) / (2 * h) }));
const fw = TB.forward(ids), xa = Array.from(fw.streams[1].x.subarray((T - 1) * D, T * D)), xh = ln(xa, W["block0.ln2.g"], W["block0.ln2.b"]);
const Up = W["block0.mlp.up.W"], bu = W["block0.mlp.up.b"], pre = (j, i, wij) => xh.reduce((a, v, k) => a + v * (k === i ? wij : Up[k * FF + j]), 0) + bu[j];
let j = 0; for (let q = 1; q < FF; q++) if (pre(q, -1) > pre(j, -1)) j = q;
let i = 0; for (let k = 1; k < D; k++) if (Math.abs(xh[k]) > Math.abs(xh[i])) i = k;
const u = pre(j, -1), w0 = Up[i * FF + j];
out.chain = { neuron: j, input: i, u, analytic: slope(u) * xh[i], nudged: (gelu(pre(j, i, w0 + h)) - gelu(pre(j, i, w0 - h))) / (2 * h) };
const z = Array.from(fw.logits), m = Math.max(...z), soft = tau => { const e = z.map(v => Math.exp((v - m) / tau)), S = e.reduce((a, v) => a + v, 0); return e.map(v => v / S); };
const p = soft(1), order = z.map((_, k) => k).sort((a, b) => z[b] - z[a]);
out.softmax = { top: order.slice(0, 6).map(k => [E.piece(k), z[k], p[k]]), sum_exp: z.reduce((a, v) => a + Math.exp(v - m), 0), p_answer: p[id(F.softmax.answer)],
  ce: -Math.log(p[id(F.softmax.answer)]), entropy: -p.reduce((a, v) => a + (v > 0 ? v * Math.log(v) : 0), 0),
  temps: Object.fromEntries(Object.keys(F.softmax.temps).map(k => [k, order.slice(0, 3).map(q => [E.piece(q), soft(+k)[q]])])) };
process.stdout.write(JSON.stringify(out));
