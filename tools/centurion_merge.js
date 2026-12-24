// Merge the Centurion training runs into docs/centurion_record.js (window.CENT_RECORD) and measure the shipped models:
// every number below is computed on the FP8 weights the page ships, so the browser can recompute any of it.
//   node tools/centurion_train.js --merge     (about 5 minutes)
const fs = require("fs"), path = require("path"), C = require("./cent_load.js")(), G = C.G;
const ROOT = path.join(__dirname, ".."), DIR = process.env.CENT_DIR || path.join(ROOT, "artifacts", "centurion");
const QUESTION = "What is the weather in Los Angeles?";
const SHIP = ["c100_0", "full_0", "plain_0"];

// Per token of fixed held-out windows (seed 4242, as evaluate uses): final and tap predictions, confidences, verifier
// risk and halting probability, with one pass and two.
function perToken(m, D, n = 64) {
  const { T, V } = m.cfg, r = G.rng(4242), B = 4, rows = [];
  const sg = v => 1 / (1 + Math.exp(-v)), lse = (L, o) => { let mx = -Infinity; for (let v = 0; v < V; v++) mx = Math.max(mx, L[o + v]); let z = 0; for (let v = 0; v < V; v++) z += Math.exp(L[o + v] - mx); return mx + Math.log(z); };
  for (let i = 0; i < n / B; i++) {
    const win = C.batch(D.val, r, B, T + 1), ids = new Int32Array(B * T), tgt = new Int32Array(B * T);
    for (let b = 0; b < B; b++) for (let t = 0; t < T; t++) { ids[b * T + t] = win[b * (T + 1) + t]; tgt[b * T + t] = win[b * (T + 1) + t + 1]; }
    G.record(() => null); const o1 = m.forward(ids, B, T, { passes: 1 });
    const halt = o1.halts ? Float32Array.from(o1.halts[0].data, sg) : null;
    const o2 = m.cfg.f.loop ? m.forward(ids, B, T, { passes: 2 }) : null;
    const sel = halt ? Uint8Array.from(halt, p => +(p < 0.5)) : null;
    const oa = sel ? m.forward(ids, B, T, { passes: 2, select: sel }) : null;
    const risk = oa && oa.ver ? Float32Array.from(oa.ver.data, sg) : null;
    const sel2 = sel ? Uint8Array.from(sel, (s, k) => +(s || risk[k] > 0.5)) : null;
    const ov = sel2 ? m.forward(ids, B, T, { passes: 2, select: sel2 }) : null;
    G.record(() => null);
    for (let k = 0; k < B * T; k++) {
      const o = k * V, row = { y: tgt[k], f1: C.argmax(o1.logits.data, o, V), l1: lse(o1.logits.data, o) - o1.logits.data[o + tgt[k]] };
      row.taps = o1.taps.map(tl => ({ top: C.argmax(tl.data, o, V), loss: lse(tl.data, o) - tl.data[o + tgt[k]] }));
      row.conf = o1.conf.map(c => sg(c.data[k]));
      if (o2) { row.f2 = C.argmax(o2.logits.data, o, V); row.l2 = lse(o2.logits.data, o) - o2.logits.data[o + tgt[k]]; row.halt = halt[k]; row.fa = C.argmax(oa.logits.data, o, V); row.la = lse(oa.logits.data, o) - oa.logits.data[o + tgt[k]];
        row.risk = risk[k]; row.fv = C.argmax(ov.logits.data, o, V); row.lv = lse(ov.logits.data, o) - ov.logits.data[o + tgt[k]]; row.sel = sel[k]; row.sel2 = sel2[k]; }
      rows.push(row);
    }
  }
  return rows;
}
const mean = a => a.reduce((s, v) => s + v, 0) / a.length;
function adaptive(rows) {
  const acc = k => mean(rows.map(r => +(r[k] === r.y)));
  return { one: { loss: mean(rows.map(r => r.l1)), acc: acc("f1"), passes: 1 }, two: { loss: mean(rows.map(r => r.l2)), acc: acc("f2"), passes: 2 },
    halt: { loss: mean(rows.map(r => r.la)), acc: acc("fa"), passes: 1 + mean(rows.map(r => r.sel)) }, verifier: { loss: mean(rows.map(r => r.lv)), acc: acc("fv"), passes: 1 + mean(rows.map(r => r.sel2)) },
    haltRight: mean(rows.map(r => +((r.halt >= 0.5) === (r.f1 === r.y)))), tokens: rows.length };
}
// early exit: each token stops at the first tap whose confidence passes its threshold (null: that tap never exits)
function earlyExit(rows, th, L) {
  const depth = [L / 4, L / 2, 3 * L / 4], n = rows.length; let right = 0, layers = 0; const at = [0, 0, 0, 0];
  for (const r of rows) {
    let k = th.findIndex((t, i) => t != null && r.conf[i] > t);
    if (k < 0) { at[3]++; right += r.f1 === r.y; layers += L; } else { at[k]++; right += r.taps[k].top === r.y; layers += depth[k]; }
  }
  return { th, acc: right / n, layers: layers / n, exits: at.map(a => a / n) };
}
// greedy writing, plain and with TAP-2 drafting k tokens that the full model then checks in one pass
function greedy(m, ids, n) {
  const T = m.cfg.T, V = m.cfg.V, out = Array.from(ids);
  for (let i = 0; i < n; i++) { const x = Int32Array.from(out.slice(-T)); G.record(() => null); const lg = m.forward(x, 1, x.length, {}).logits.data; out.push(C.argmax(lg, (x.length - 1) * V, V)); }
  G.record(() => null); return out.slice(ids.length);
}
function speculative(m, ids, n, k) {
  const T = m.cfg.T, V = m.cfg.V, out = Array.from(ids); let full = 0, drafted = 0, kept = 0;
  while (out.length - ids.length < n) {
    const d = [];
    for (let j = 0; j < k; j++) { const x = Int32Array.from(out.concat(d).slice(-T)); G.record(() => null); const tl = m.forward(x, 1, x.length, {}).taps[1].data; d.push(C.argmax(tl, (x.length - 1) * V, V)); }
    const x = Int32Array.from(out.concat(d).slice(-T)); G.record(() => null); const lg = m.forward(x, 1, x.length, {}).logits.data; full++;
    const base = x.length - d.length - 1; let a = 0;
    while (a < d.length && C.argmax(lg, (base + a) * V, V) === d[a]) a++;
    drafted += d.length; kept += a;
    out.push(...d.slice(0, a)); out.push(C.argmax(lg, (base + a) * V, V));
  }
  G.record(() => null);
  return { text: out.slice(ids.length, ids.length + n), full, drafted, kept };
}
function entropy(rec, S, R, Hq) {                                // mean attention entropy (nats) of token rows, per head
  return Array.from({ length: Hq }, (_, h) => { let e = 0, c = 0; for (let i = R; i < S; i++) { let s = 0; for (let j = 0; j <= i; j++) { const a = rec.att[(h * S + i) * S + j]; if (a > 0) s -= a * Math.log(a); } e += s; c++; } return e / c; });
}
module.exports = function merge() {
  const { KINDS, RUN } = require("./centurion_train.js"), { MODES, DRUN, STUDENT } = require("./centurion_distill.js");
  const D = C.data(fs.readFileSync(path.join(ROOT, "data/pretrain.txt"), "utf8"));
  const read = f => JSON.parse(fs.readFileSync(path.join(DIR, f), "utf8"));
  const runs = [], weights = {};
  for (const k of Object.keys(KINDS)) for (const s of k === "c100" ? [0] : RUN.seeds) {
    const f = `${k}_${s}.json`; if (!fs.existsSync(path.join(DIR, f))) { console.log("missing", f); continue; }
    const j = read(f); if (SHIP.includes(`${k}_${s}`)) weights[`${k}_${s}`] = j.weights; delete j.weights; runs.push(j);
  }
  const distill = [];
  for (const mode of Object.keys(MODES)) for (const s of DRUN.seeds) { const f = `distill_${mode}_${s}.json`; if (!fs.existsSync(path.join(DIR, f))) { console.log("missing", f); continue; } const j = read(f); if (s === 0) weights[`distill_${mode}_0`] = j.weights; delete j.weights; distill.push(j); }
  // measurements on the shipped 100-layer twin
  const m = C.unpack(weights.c100_0), L = m.cfg.L, t0 = Date.now();
  const ev = m.evaluate(D, { n: 64 }), rows = perToken(m, D, 64), ad = adaptive(rows);
  const exits = [[null, 0.95, 0.9], [0.99, 0.99, 0.99], [0.95, 0.95, 0.95], [0.9, 0.9, 0.9], [0.8, 0.8, 0.8], [0.7, 0.7, 0.7], [0.5, 0.5, 0.5]].map(th => earlyExit(rows, th, L));
  console.log("adaptive", JSON.stringify(ad), (Date.now() - t0) / 1000 + "s");
  const base16 = m.evaluate(D, { n: 16 }).loss, ablate = [];
  for (let l = 1; l <= L; l++) { const b = m.layers[l - 1]; if (b.m.tap || b.halt || b.ver || b.Wc || b.passE) { ablate.push(null); continue; } ablate.push(+(m.evaluate(D, { n: 16, skip: new Set([l]) }).loss - base16).toFixed(5)); }
  console.log("ablation done", (Date.now() - t0) / 1000 + "s");
  const q = D.enc(QUESTION), tr = m.trace(Array.from(q), { passes: 1 }), V = m.cfg.V, d = m.cfg.d, R = tr.R, S = tr.S;
  const lens = tr.rec.filter(x => x.hout).map(x => {               // logit lens: the final norm and head on each layer's output
    const top = [], pTrue = [], pTop = [];
    for (let t = 0; t < q.length; t++) {
      const row = x.hout.subarray((R + t) * d, (R + t + 1) * d); let s2 = 0; for (const v of row) s2 += v * v; const inv = 1 / Math.sqrt(s2 / d + 1e-5);
      const lg = new Float64Array(V); for (let v = 0; v < V; v++) { let s = 0; for (let j = 0; j < d; j++) s += m.gf.data[j] * row[j] * inv * m.out.data[j * V + v]; lg[v] = s; }
      let mx = -Infinity; for (const v of lg) mx = Math.max(mx, v); let z = 0; for (const v of lg) z += Math.exp(v - mx);
      const k = C.argmax(lg, 0, V); top.push(k); pTop.push(+(Math.exp(lg[k] - mx) / z).toFixed(4)); pTrue.push(t + 1 < q.length ? +(Math.exp(lg[q[t + 1]] - mx) / z).toFixed(4) : null);
    }
    return { l: x.l, pass: x.pass, top, pTop, pTrue };
  });
  const ent = tr.rec.filter(x => x.att).map(x => ({ l: x.l, mixer: x.mixer, h: entropy(x, S, R, m.cfg.Hq).map(v => +v.toFixed(4)) }));
  const usage = tr.rec.filter(x => x.route).map(x => { const c = new Array(x.route.E).fill(0); for (let t = 0; t < q.length; t++) for (let k = 0; k < x.route.topk; k++) c[x.route.sel[(R + t) * x.route.topk + k]]++; return { l: x.l, c }; });
  const gates = tr.rec.filter(x => x.correct).map(x => ({ tap: x.correct, l: x.l, gate: +x.gate.toFixed(5) }));
  const prompts = ["The weather in Rome is", "Snow forms when", "London is usually", QUESTION + " It is"], spec = [];
  for (const p of prompts) { const ids = D.enc(p), g = greedy(m, ids, 40), sp = speculative(m, ids, 40, 4); if (sp.text.join() !== g.join()) throw new Error("speculative writing differs from greedy"); spec.push({ prompt: p, text: D.dec(g), full: sp.full, drafted: sp.drafted, kept: sp.kept }); }
  console.log("speculative", JSON.stringify(spec.map(s => [s.full, s.kept, s.drafted])), (Date.now() - t0) / 1000 + "s");
  const rec = { recorded: new Date().toISOString().slice(0, 10), question: QUESTION, chars: D.chars, kinds: KINDS, run: RUN, distillRun: Object.assign({ modes: MODES, student: STUDENT }, DRUN), runs, distill,
    c100: { eval: ev, adaptive: ad, exits, ablate, ablateBase: base16, lens, entropy: ent, usage, gates, spec, verifierAUC: ev.verifierAUC }, weights };
  fs.writeFileSync(process.env.CENT_OUT || path.join(ROOT, "docs", "centurion_record.js"), "// generated by tools/centurion_merge.js; do not edit\nwindow.CENT_RECORD = " + JSON.stringify(rec) + ";\n");
  console.log(runs.map(r => `${r.kind} ${r.seed}: val ${r.eval.loss.toFixed(4)} fp8 ${r.evalFP8.loss.toFixed(4)} acc ${r.eval.acc.toFixed(3)} (${Math.round(r.seconds)} s)`).join("\n"));
  console.log("record", (fs.statSync(process.env.CENT_OUT || path.join(ROOT, "docs", "centurion_record.js")).size / 1024).toFixed(0) + " KiB");
};
