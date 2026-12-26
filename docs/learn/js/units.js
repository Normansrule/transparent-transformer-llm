/* units.js - every unit of a network, as numbers you can click (window.UNITS). Loads in the browser and in Node.

   Two networks, one drawing grammar (a score z, an activation box, an output):
   1. STARTER: the smallest network worth drawing, 2 inputs -> 4 -> 5 -> 3, sigmoid hidden units and a softmax output,
      trained by full-batch gradient descent on two measurements of the iris flowers (petal length and width, the
      course's own data/iris.csv) to name the species. Every weight and bias is real and comes from train().
   2. The Centurion-100 twin, unit by unit: stages(m, tr, ids, t, o) turns one real forward trace (CENT's
      m.trace) into a list of stages for the character at position t. Each stage is a column of units with its
      incoming weights (dense, one-to-one, or a mixing step that is not a weight), its bias if it has one, its
      activation, and every unit's z and output. Values the trace keeps are used as they are; the few it does not
      keep (the feed-forward units for one character) are recomputed here from the weights, and check() compares the
      recomputed sums with the trace (the build stops if they differ by more than 1e-4).
   The twin's linear maps have no bias (as in LLaMA, Touvron et al. 2023); its only learned offsets are the RMSNorm
   gains (a scale, not a bias), the delta rule's time-step bias, the loop's pass embedding, the router's balancing
   bias (used to choose experts, not to weight them; Wang et al. 2024), and the biases of the confidence, halting
   and verifier heads. Each stage says which it has. */
(function (root) {
  "use strict";

  // ------------------------------------------------------------------------------------------------ 1. the starter
  const STARTER = { sizes: [2, 4, 5, 3], acts: ["sigmoid", "sigmoid", "softmax"], lr: 0.5, epochs: 3000, seed: 7, features: ["petal length", "petal width"], classes: ["setosa", "versicolor", "virginica"] };
  function mulberry32(a) { return function () { a |= 0; a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }
  const sig = z => 1 / (1 + Math.exp(-z)), GK = Math.sqrt(2 / Math.PI);
  /* v83: the hidden activations you can pick for the starter, each with its slope. d(z, a) is da/dz, written with the
     output a where that is how it is usually taught (sigmoid a(1 - a), tanh 1 - a^2). The output layer is always softmax. */
  const HIDDEN = {
    sigmoid: { name: "sigmoid", tex: "a = 1 / (1 + e^(−z))", slope: "a(1 − a)", f: sig, d: (z, a) => a * (1 - a), lo: 0, hi: 1 },
    tanh: { name: "tanh", tex: "a = (e^z − e^(−z)) / (e^z + e^(−z))", slope: "1 − a²", f: Math.tanh, d: (z, a) => 1 - a * a, lo: -1, hi: 1 },
    relu: { name: "ReLU", tex: "a = max(0, z)", slope: "1 if z > 0, else 0", f: z => (z > 0 ? z : 0), d: z => (z > 0 ? 1 : 0), lo: 0, hi: 6 },
    leaky: { name: "leaky ReLU", tex: "a = z if z > 0, else 0.01 z", slope: "1 if z > 0, else 0.01", f: z => (z > 0 ? z : 0.01 * z), d: z => (z > 0 ? 1 : 0.01), lo: -0.06, hi: 6 },
    // v85: GELU (Hendrycks and Gimpel 2016, their tanh form; JavaScript has no erf) and SiLU (Elfwing, Uchibe and Doya
    // 2018; Ramachandran, Zoph and Le 2017 call it swish), the twin's own activation inside SwiGLU
    gelu: { name: "GELU", tex: "a = ½ z (1 + tanh(√(2/π) (z + 0.044715 z³)))", slope: "½ (1 + tanh u) + ½ z (1 − tanh² u) √(2/π) (1 + 0.134145 z²)",
      f: z => 0.5 * z * (1 + Math.tanh(GK * (z + 0.044715 * z * z * z))),
      d: z => { const t = Math.tanh(GK * (z + 0.044715 * z * z * z)); return 0.5 * (1 + t) + 0.5 * z * (1 - t * t) * GK * (1 + 3 * 0.044715 * z * z); }, lo: -0.2, hi: 6 },
    silu: { name: "SiLU", tex: "a = z σ(z) = z / (1 + e^(−z))", slope: "σ(z) (1 + z (1 − σ(z)))", f: z => z * sig(z), d: z => { const s = sig(z); return s * (1 + z * (1 - s)); }, lo: -0.3, hi: 6 },
  };
  const actOf = (P, l) => HIDDEN[(P.acts && P.acts[l]) || "sigmoid"];          // layer l's activation (l = 0 is the first hidden layer)
  // rows: [{x: [petal length, petal width] raw, y, split}] -> mean and population sd of the training rows
  function scaler(rows) {
    const tr = rows.filter(r => r.split === "train"), n = tr.length, mu = [0, 1].map(j => tr.reduce((s, r) => s + r.x[j], 0) / n);
    const sd = [0, 1].map(j => Math.sqrt(tr.reduce((s, r) => s + (r.x[j] - mu[j]) ** 2, 0) / n));
    return { mu, sd, apply: x => x.map((v, j) => (v - mu[j]) / sd[j]) };
  }
  // Glorot uniform weights (Glorot and Bengio 2010), zero biases. W[l][i][j]: from unit i of layer l to unit j of layer l+1.
  // v85: how = "he" draws uniform weights of the same variance as He et al. 2015, sqrt(6 / fan-in), made for ReLU layers
  function init(seed = STARTER.seed, sizes = STARTER.sizes, acts = null, how = "glorot") {
    const r = mulberry32(seed), W = [], b = [];
    for (let l = 0; l + 1 < sizes.length; l++) { const a = how === "he" ? Math.sqrt(6 / sizes[l]) : Math.sqrt(6 / (sizes[l] + sizes[l + 1]));
      W.push(Array.from({ length: sizes[l] }, () => Array.from({ length: sizes[l + 1] }, () => (2 * r() - 1) * a))); b.push(new Array(sizes[l + 1]).fill(0)); }
    return { W, b, sizes: sizes.slice(), acts: (acts || sizes.slice(1, -1).map(() => "sigmoid")).slice(), init: how };
  }
  // one row: z[l] = a[l-1] W + b, a[l] = sigmoid(z[l]) in hidden layers, softmax at the end
  function forward(P, x) {
    const a = [x.slice()], z = [null];
    for (let l = 0; l < P.W.length; l++) {
      const zl = P.b[l].slice(); for (let i = 0; i < a[l].length; i++) for (let j = 0; j < zl.length; j++) zl[j] += a[l][i] * P.W[l][i][j];
      z.push(zl);
      if (l + 1 < P.W.length) a.push(zl.map(actOf(P, l).f));
      else { const m = Math.max(...zl), e = zl.map(v => Math.exp(v - m)), s = e.reduce((p, q) => p + q, 0); a.push(e.map(v => v / s)); }
    }
    return { z, a, p: a[a.length - 1] };
  }
  // mean cross-entropy over rows and its gradient (backpropagation, Rumelhart, Hinton and Williams 1986)
  function grads(P, X, Y) {
    const gW = P.W.map(M => M.map(r => r.map(() => 0))), gb = P.b.map(v => v.map(() => 0)), n = X.length; let loss = 0;
    for (let k = 0; k < n; k++) {
      const F = forward(P, X[k]); loss -= Math.log(F.p[Y[k]]);
      let d = F.p.map((p, j) => (p - (j === Y[k] ? 1 : 0)) / n);                  // dL/dz at the softmax
      for (let l = P.W.length - 1; l >= 0; l--) {
        for (let j = 0; j < d.length; j++) { gb[l][j] += d[j]; for (let i = 0; i < F.a[l].length; i++) gW[l][i][j] += F.a[l][i] * d[j]; }
        if (l > 0) { const A = actOf(P, l - 1); d = F.a[l].map((a, i) => { let s = 0; for (let j = 0; j < d.length; j++) s += P.W[l][i][j] * d[j]; return s * A.d(F.z[l][i], a); }); }
      }
    }
    return { gW, gb, loss: loss / n };
  }
  // one flower's backward pass, unit by unit: dz[l][j] = dL/dz and da[l][j] = dL/da for L = -ln p_y, plus every
  // weight's slope a[l-1][i] dz[l][j] and every bias's slope dz[l][j] (the same numbers grads() adds up over a batch)
  function backprop(P, x, y) {
    const F = forward(P, x), nL = P.W.length, dz = new Array(nL + 1).fill(null), da = new Array(nL + 1).fill(null);
    da[nL] = F.p.map((p, j) => (j === y ? -1 / p : 0));
    dz[nL] = F.p.map((p, j) => p - (j === y ? 1 : 0));
    for (let l = nL - 1; l >= 0; l--) {
      da[l] = F.a[l].map((_, i) => { let s = 0; for (let j = 0; j < dz[l + 1].length; j++) s += P.W[l][i][j] * dz[l + 1][j]; return s; });
      if (l > 0) { const A = actOf(P, l - 1); dz[l] = da[l].map((g, i) => g * A.d(F.z[l][i], F.a[l][i])); }
    }
    const gW = P.W.map((M, l) => M.map((r, i) => r.map((_, j) => F.a[l][i] * dz[l + 1][j]))), gb = P.b.map((v, l) => v.map((_, j) => dz[l + 1][j]));
    return { F, dz, da, gW, gb, loss: -Math.log(F.p[y]) };
  }
  function step(P, G, lr) { P.W.forEach((M, l) => M.forEach((r, i) => r.forEach((_, j) => { r[j] -= lr * G.gW[l][i][j]; }))); P.b.forEach((v, l) => v.forEach((_, j) => { v[j] -= lr * G.gb[l][j]; })); }
  const accuracy = (P, X, Y) => X.reduce((s, x, k) => { const p = forward(P, x).p; return s + (p.indexOf(Math.max(...p)) === Y[k] ? 1 : 0); }, 0) / X.length;
  // rows from data/iris.csv -> standardised training and test sets
  function dataset(rows) {
    const sc = scaler(rows), pick = s => rows.filter(r => r.split === s);
    return { sc, train: { X: pick("train").map(r => sc.apply(r.x)), Y: pick("train").map(r => r.y) }, test: { X: pick("test").map(r => sc.apply(r.x)), Y: pick("test").map(r => r.y) } };
  }
  // full-batch gradient descent; onEpoch(epoch, loss) may return false to stop. Returns the log at the epochs in `at`.
  function train(P, DS, o = {}) {
    const lr = o.lr ?? STARTER.lr, epochs = o.epochs ?? STARTER.epochs, at = new Set(o.at || [1, 10, 30, 100, 300, 1000, epochs]), log = [];
    for (let e = 1; e <= epochs; e++) {
      const G = grads(P, DS.train.X, DS.train.Y); step(P, G, lr);
      if (at.has(e)) log.push({ e, loss: G.loss, train: accuracy(P, DS.train.X, DS.train.Y), test: accuracy(P, DS.test.X, DS.test.Y) });
      if (o.onEpoch && o.onEpoch(e, G.loss) === false) break;
    }
    return log;
  }
  const clone = P => ({ W: P.W.map(M => M.map(r => r.slice())), b: P.b.map(v => v.slice()), sizes: P.sizes.slice(), acts: (P.acts || []).slice(), init: P.init });
  // the share of rows on which each hidden unit's z is above 0 (a ReLU unit at 0 on every row is "dead": no slope reaches it)
  function activeShare(P, X) { const sh = P.sizes.slice(1, -1).map(n => new Array(n).fill(0)); for (const x of X) { const F = forward(P, x); sh.forEach((v, l) => F.z[l + 1].forEach((z, j) => { if (z > 0) v[j] += 1 / X.length; })); } return sh; }
  /* Race the activations: the same sizes, seed, learning rate and steps, every hidden layer one activation, trained
     by train() above. Returns per activation its log (loss and both accuracies at the epochs in `at`). */
  function race(DS, sizes, o = {}) {
    const names = o.names || Object.keys(HIDDEN), res = {};
    for (const a of names) { const P = init(o.seed ?? STARTER.seed, sizes, sizes.slice(1, -1).map(() => a), o.init || "glorot"); res[a] = { log: train(P, DS, o), P }; }
    return res;
  }

  // ------------------------------------------------------------------------------------------------ 2. the twin
  const ACT = {
    none: { name: "no activation", tex: "a = z" }, sigmoid: { name: "sigmoid", tex: "\\sigma(z) = 1/(1+e^{-z})" }, silu: { name: "SiLU", tex: "z\\,\\sigma(z)" },
    softplus: { name: "softplus", tex: "\\ln(1+e^{z+b})" }, softmax: { name: "softmax", tex: "e^{z_k}/\\sum_j e^{z_j}" }, rope: { name: "QK-norm, then RoPE", tex: "\\text{rotate pairs by position}" },
    l2: { name: "L2 norm per head", tex: "z/\\lVert z_{head}\\rVert" }, rms: { name: "RMSNorm", tex: "g_j\\,x_j/\\text{rms}(x)" }, mix: { name: "mixing over positions", tex: "" },
  };
  const NO_BIAS = "No bias: like LLaMA, the twin's linear maps have none.";
  function weights(m) { const W = {}; for (const p of m.named) W[p.name] = p; return W; }
  const row = (a, r, d) => Array.from(a.subarray ? a.subarray(r * d, r * d + d) : a.slice(r * d, r * d + d));
  const dense = (x, W, cols, off = 0, n = cols) => { const o = new Array(n).fill(0); for (let i = 0; i < x.length; i++) { const xi = x[i]; if (!xi) continue; for (let k = 0; k < n; k++) o[k] += xi * W[i * cols + off + k]; } return o; };
  const rmsN = (x, g) => { const r = 1 / Math.sqrt(x.reduce((s, v) => s + v * v, 0) / x.length + 1e-5); return x.map((v, j) => g[j] * v * r); };

  /* m: a CENT model, tr: m.trace(ids, {passes}), ids: the characters, t: the position to show (0-based, in ids),
     o.chars: id -> character. Returns stages in flow order. A stage:
       { id, l, group, title, n, labels, act, z (or null), out, bias (array or null), biasNote, ins: [{from, kind, W, cols, off, note}], info } */
  function stages(m, tr, ids, t, o = {}) {
    const c = m.cfg, d = c.d, V = c.V, Hq = c.Hq, dh = d / Hq, Rr = tr.R, rowS = Rr + t, W = weights(m), chars = o.chars || (i => String(i)), out = [];
    let curR = null; const push = s => { s.idx = out.length; if (curR) s.r = curR; out.push(s); return s.idx; };
    const lab = (p, n, from = 1) => Array.from({ length: n }, (_, i) => p + (i + from));
    // input: the character, one of V
    const one = new Array(V).fill(0); one[ids[t]] = 1;
    let prev = push({ id: "tok", l: 0, group: "input", title: "Input character", n: V, labels: Array.from({ length: V }, (_, i) => chars(i)), act: null, z: null, out: one, bias: null, biasNote: "", ins: [],
      info: `One unit per character the twin knows (${V}). Only “${chars(ids[t])}” is on.` });
    const E = W.embed.data, emb = row(E, ids[t], d).map(v => v * Math.sqrt(d));
    prev = push({ id: "emb", l: 0, group: "input", title: "Embedding", n: d, labels: lab("e", d), act: null, z: emb, out: emb, bias: null, biasNote: NO_BIAS,
      ins: [{ from: prev, kind: "dense", W: E, cols: d, scale: Math.sqrt(d) }], info: `The character's row of the embedding table, times √d = ${Math.sqrt(d)}. ${c.R} register rows join the stream here; they are not shown.` });
    let ri = 0;
    for (const r of tr.rec) {
      curR = r;
      if (r.correct) {                                                     // draft-and-correct
        const L = r.l, dr = row(r.draft, t, d + 1), add = row(r.added, t, d), gate = r.gate, before = out[prev].out;
        const sDraft = push({ id: `L${L}.draft`, l: L, group: "correct", title: `Layer ${L}: tap ${r.correct}'s draft`, n: d + 1, labels: lab("draft ", d).concat(["confidence"]), act: null, z: null, out: dr, bias: null, biasNote: "",
          ins: [], info: `The tap at layer ${[25, 50, 75][r.correct - 1]} guesses the next character. Its top ${c.topDraft} guesses, renormalised, mix their embeddings into this draft; the last unit is the tap's confidence.` });
        const Wc = m.layers.find(b => b.m.l === L).Wc.data, z = dense(dr, Wc, d);
        prev = push({ id: `L${L}.corr`, l: L, group: "correct", title: `Layer ${L}: correction added`, n: d, labels: lab("h", d), act: null, z: z.map(v => v * gate), out: before.map((v, j) => v + add[j]), bias: null, biasNote: `No bias. The whole correction is scaled by one learned gate, σ(gate) = ${gate.toFixed(4)}.`,
          ins: [{ from: sDraft, kind: "dense", W: Wc, cols: d, scale: gate }, { from: prev, kind: "one", note: "residual" }], info: "out = h + σ(gate) · [draft ; confidence] W_c" });
        continue;
      }
      if (o.pass2 && c.f.loop && r.pass === 0 && tr.rec.some(q => q.l === r.l && q.pass === 1)) continue;   // second pass shown instead
      const L = r.l, b = m.layers.find(x => x.m.l === L), P = `L${L}.`, pre = r.pass ? `Layer ${L}, pass 2: ` : `Layer ${L}: `, hin = row(r.hin, rowS, d), mixer = r.mixer;
      if (b.m.loopStart && c.f.loop) {                                     // the loop's pass embedding: a learned offset
        const pe = row(b.passE.data, r.pass, d);
        prev = push({ id: P + "pass" + r.pass, l: L, group: "loop", title: pre + "pass embedding", n: d, labels: lab("h", d), act: null, z: null, out: hin, bias: pe, biasNote: `A learned offset for pass ${r.pass + 1} of the loop (layers 56 to 65): the only bias on the stream itself.`,
          ins: [{ from: prev, kind: "one", note: "plus the pass offset" }], info: r.pass ? "h ← h + pass embedding. On the second pass the stream arriving here is layer 65's first-pass output; the drawing keeps the loop in place and shows the second pass's numbers." : "h ← h + pass embedding" });
      }
      const hn = row(r.hn, rowS, d);
      const sN1 = push({ id: P + "n1", l: L, group: "norm", title: pre + "RMSNorm before the mixer", n: d, labels: lab("x", d), act: ACT.rms, z: hin, out: hn, bias: null, gain: Array.from(b.g1.data), biasNote: "No bias. RMSNorm (Zhang and Sennrich 2019) has a gain per unit, a scale, not an offset.",
        ins: [{ from: prev, kind: "one" }], info: `Each unit is divided by the root mean square of all ${d} (so it depends on the whole row), then times its own gain.` });
      const inW = (mixer === "linear" ? W[P + "gdn.in"] : W[P + "att.in"]), nz = inW.shape[1], zz = row(r.z, rowS, nz);
      let labels, acts, outs, bias = null, biasNote = NO_BIAS;
      if (mixer === "linear") {
        const q = zz.slice(0, d), k = zz.slice(d, 2 * d), l2 = v => { const o2 = []; for (let h = 0; h < Hq; h++) { const s = v.slice(h * dh, h * dh + dh), n = Math.sqrt(s.reduce((a, x) => a + x * x, 0) + 1e-6); s.forEach(x => o2.push(x / n)); } return o2; };
        const dtb = Array.from(b.dtb.data), sp = x => Math.log1p(Math.exp(-Math.abs(x))) + Math.max(x, 0);
        labels = lab("q", d).concat(lab("k", d), lab("v", d), lab("gate ", d), lab("step ", Hq), lab("β ", Hq));
        acts = [].concat(Array(2 * d).fill("l2"), Array(d).fill("none"), Array(d).fill("silu"), Array(Hq).fill("softplus"), Array(Hq).fill("sigmoid"));
        outs = [].concat(l2(q), l2(k), zz.slice(2 * d, 3 * d), zz.slice(3 * d, 4 * d).map(x => x * sig(x)), zz.slice(4 * d, 4 * d + Hq).map((x, h) => sp(x + dtb[h])), zz.slice(4 * d + Hq).map(sig));
        bias = new Array(nz).fill(0); dtb.forEach((v, h) => { bias[4 * d + h] = v; });
        biasNote = `No bias, except the ${Hq} time-step units: softplus(z + b) with a learned b per head (Gated DeltaNet, Yang et al. 2024).`;
      } else {
        const Dq = Hq * dh, Dk = c.Hkv * dh;
        labels = lab("q", Dq).concat(lab("k", Dk), lab("v", Dk), lab("gate ", Dq));
        acts = [].concat(Array(Dq + Dk).fill("rope"), Array(Dk).fill("none"), Array(Dq).fill("sigmoid"));
        outs = [].concat(row(r.q, rowS, Dq), row(r.k, rowS, Dk), zz.slice(Dq + Dk, Dq + 2 * Dk), zz.slice(Dq + 2 * Dk).map(sig));
      }
      const sZ = push({ id: P + "z", l: L, group: mixer, title: pre + (mixer === "linear" ? "delta-rule inputs" : `${mixer} attention inputs`), n: nz, labels, acts, act: null, z: zz, out: outs, bias, biasNote,
        ins: [{ from: sN1, kind: "dense", W: inW.data, cols: nz }], info: mixer === "linear" ? "z = x W_in. Queries and keys are normalised per head, the gate goes through SiLU, the step through softplus, the write strength β through σ." : `z = x W_in. Queries and keys get QK-norm and rotary positions (RoPE, Su et al. 2021); the gate goes through σ.${mixer === "sliding" ? ` A sliding window: each character sees the last ${c.win} and the registers.` : " Global: every earlier character and the registers."}` });
      const y = row(r.y, rowS, d);
      const sY = push({ id: P + "y", l: L, group: mixer, title: pre + (mixer === "linear" ? "read from the memory" : "attention output"), n: d, labels: lab("y", d), act: ACT.mix, z: null, out: y, bias: null, biasNote: "Not a weighted sum of these units: " + (mixer === "linear" ? "the delta rule reads its memory, written by every earlier character." : "a weighted average of the values of earlier characters."),
        ins: [{ from: sZ, kind: "mix", off: mixer === "linear" ? 2 * d : 2 * d - (Hq - c.Hkv) * dh * 0 }], att: r.att ? { A: r.att, S: tr.S, row: rowS } : null, info: mixer === "linear" ? "S_t = S_{t-1} a_t (I − β_t k_t k_tᵀ) + β_t v_t k_tᵀ, y_t = S_t q_t" : "y = softmax(q·k / √d_h) v, head by head" });
      const gy = r.gate ? row(r.gate, rowS, d) : y;
      const gIdx = mixer === "linear" ? 3 * d : (Hq * dh + 2 * c.Hkv * dh);
      const sG = push({ id: P + "g", l: L, group: mixer, title: pre + "gated", n: d, labels: lab("y", d), act: null, z: null, out: mixer === "linear" ? y.map((v, j) => v * outs[3 * d + j]) : gy, bias: null, biasNote: NO_BIAS,
        ins: [{ from: sY, kind: "one" }, { from: sZ, kind: "one", off: gIdx, note: "times the gate" }], info: mixer === "linear" ? "y × SiLU(gate)" : "y × σ(gate) (gated attention, Qiu et al. 2025)" });
      const Wo = W[P + "mix.out"].data, o2 = dense(out[sG].out, Wo, d), hmid = row(r.hmid, rowS, d);
      const sO = push({ id: P + "o", l: L, group: mixer, title: pre + "output projection", n: d, labels: lab("o", d), act: null, z: o2, out: o2, bias: null, biasNote: NO_BIAS, ins: [{ from: sG, kind: "dense", W: Wo, cols: d }], info: "o = y W_o" });
      prev = push({ id: P + "add1", l: L, group: "add", title: pre + "residual add", n: d, labels: lab("h", d), act: null, z: null, out: hmid, bias: null, biasNote: "", ins: [{ from: prev, kind: "one", note: "the stream" }, { from: sO, kind: "one", note: "plus the mixer" }], info: "h_mid = h + o" });
      const hn2 = row(r.hn2, rowS, d), hout = row(r.hout, rowS, d);
      const sN2 = push({ id: P + "n2", l: L, group: "norm", title: pre + "RMSNorm before the feed-forward", n: d, labels: lab("x", d), act: ACT.rms, z: hmid, out: hn2, bias: null, gain: Array.from(b.g2.data), biasNote: "No bias. RMSNorm has a gain per unit, a scale, not an offset.", ins: [{ from: prev, kind: "one" }], info: "Divided by the row's root mean square, times the gain." });
      let fOut, sF;
      if (b.ffn) {
        const W1 = W[P + "ffn.W1"].data, W3 = W[P + "ffn.W3"].data, W2 = W[P + "ffn.W2"].data, h = W[P + "ffn.W1"].shape[1];
        const a = dense(hn2, W1, h), bb = dense(hn2, W3, h), u = a.map((x, j) => x * sig(x) * bb[j]);
        const sA = push({ id: P + "a", l: L, group: "dense", title: pre + "feed-forward gate units", n: h, labels: lab("a", h), act: ACT.silu, z: a, out: a.map(x => x * sig(x)), bias: null, biasNote: NO_BIAS, ins: [{ from: sN2, kind: "dense", W: W1, cols: h }], info: "a = x W_1, then SiLU (SwiGLU, Shazeer 2020)" });
        const sB = push({ id: P + "b", l: L, group: "dense", title: pre + "feed-forward up units", n: h, labels: lab("b", h), act: null, z: bb, out: bb, bias: null, biasNote: NO_BIAS, ins: [{ from: sN2, kind: "dense", W: W3, cols: h }], info: "b = x W_3, no activation" });
        const sU = push({ id: P + "u", l: L, group: "dense", title: pre + "hidden units", n: h, labels: lab("u", h), act: null, z: null, out: u, bias: null, biasNote: "", ins: [{ from: sA, kind: "one" }, { from: sB, kind: "one", note: "times" }], info: "u = SiLU(a) × b" });
        fOut = dense(u, W2, d); sF = push({ id: P + "f", l: L, group: "dense", title: pre + "feed-forward output", n: d, labels: lab("f", d), act: null, z: fOut, out: fOut, bias: null, biasNote: NO_BIAS, ins: [{ from: sU, kind: "dense", W: W2, cols: d }], info: "f = u W_2" });
      } else {
        const Rw = W[P + "router"].data, E2 = c.E, rz = dense(hn2, Rw, E2), s = rz.map(sig), bias2 = Array.from(b.bias);
        const order = s.map((v, e) => e).sort((x, y2) => (s[y2] + bias2[y2]) - (s[x] + bias2[x]) || x - y2), pick = order.slice(0, c.topk), zs = pick.reduce((p, e) => p + s[e], 0), wgt = new Array(E2).fill(0);
        pick.forEach(e => { wgt[e] = s[e] / zs; });
        const sR = push({ id: P + "r", l: L, group: "moe", title: pre + "router", n: E2, labels: lab("expert ", E2, 0), act: ACT.sigmoid, z: rz, out: s, bias: bias2, chosen: pick, weight: wgt, biasNote: `A balancing bias per expert (no auxiliary loss, Wang et al. 2024): it is added to σ(z) only to choose the top ${c.topk}; the chosen experts are weighted by σ(z) alone, renormalised.`,
          ins: [{ from: sN2, kind: "dense", W: Rw, cols: E2 }], info: `Chosen for “${chars(ids[t])}”: experts ${pick.join(" and ")}, weights ${pick.map(e => wgt[e].toFixed(3)).join(" and ")}.` });
        const ex = ["s"].concat(Array.from({ length: E2 }, (_, e) => e)), h = W[P + "es.W1"].shape[1], A = [], Bv = [], U = [], on = [], gw = [];
        fOut = new Array(d).fill(0);
        for (const e of ex) { const k = `${P}e${e}.`, a = dense(hn2, W[k + "W1"].data, h), bb = dense(hn2, W[k + "W3"].data, h), u = a.map((x, j) => x * sig(x) * bb[j]), wE = e === "s" ? 1 : wgt[e];
          A.push(...a); Bv.push(...bb); U.push(...u); for (let j = 0; j < h; j++) { on.push(wE > 0); gw.push(wE); }
          if (wE > 0) { const fo = dense(u, W[k + "W2"].data, d); fo.forEach((v, j2) => { fOut[j2] += wE * v; }); } }
        const exLab = ex.flatMap(e => lab(e === "s" ? "shared " : `e${e}.`, h));
        const sA = push({ id: P + "ea", l: L, group: "moe", title: pre + "expert gate units", n: A.length, labels: exLab, act: ACT.silu, z: A, out: A.map(x => x * sig(x)), on, bias: null, biasNote: NO_BIAS, ins: [{ from: sN2, kind: "dense-ex", Ws: ex.map(e => W[`${P}e${e}.W1`].data), h }], info: `One shared expert (always on) and ${E2} routed experts of ${h} units each; only the chosen ones run for this character.` });
        const sB = push({ id: P + "eb", l: L, group: "moe", title: pre + "expert up units", n: Bv.length, labels: exLab, act: null, z: Bv, out: Bv, on, bias: null, biasNote: NO_BIAS, ins: [{ from: sN2, kind: "dense-ex", Ws: ex.map(e => W[`${P}e${e}.W3`].data), h }], info: "b = x W_3 per expert" });
        const sU = push({ id: P + "eu", l: L, group: "moe", title: pre + "expert hidden units", n: U.length, labels: exLab, act: null, z: null, out: U, on, gw, bias: null, biasNote: "", ins: [{ from: sA, kind: "one" }, { from: sB, kind: "one", note: "times" }], info: "u = SiLU(a) × b; each expert's output is then weighted by its router weight" });
        sF = push({ id: P + "f", l: L, group: "moe", title: pre + "experts' output", n: d, labels: lab("f", d), act: null, z: fOut, out: fOut, bias: null, biasNote: NO_BIAS, ins: [{ from: sU, kind: "dense-exout", Ws: ex.map(e => W[`${P}e${e}.W2`].data), h, gw: ex.map(e => (e === "s" ? 1 : wgt[e])) }], info: "f = Σ over the running experts of weight × u W_2" });
      }
      prev = push({ id: P + "add2", l: L, group: "add", title: pre + "residual add", n: d, labels: lab("h", d), act: null, z: null, out: hout, bias: null, biasNote: "", check: { a: out[prev].out, f: fOut }, ins: [{ from: prev, kind: "one", note: "the stream" }, { from: sF, kind: "one", note: "plus the feed-forward" }], info: "h_out = h_mid + f" });
      // side heads with their biases
      const tapI = [25, 50, 75].indexOf(L);
      if (tapI >= 0 && b.conf) { const xn = rmsN(hout, b.tapNorm.data), zc = dense(xn, b.conf.data, 1)[0] + b.confb.data[0];
        push({ id: P + "conf", l: L, group: "head", side: true, title: `Layer ${L}: tap ${tapI + 1} confidence`, n: 1, labels: ["confidence"], act: ACT.sigmoid, z: [zc], out: [sig(zc)], bias: [b.confb.data[0]], biasNote: `Has a bias: ${b.confb.data[0].toFixed(4)}.`, ins: [{ from: prev, kind: "dense-norm", W: b.conf.data, cols: 1, g: b.tapNorm.data }], info: "How sure the tap is of its guess: σ(RMSNorm(h) w + b)" }); }
      if (b.halt && (!o.pass2 || r.pass === 1 || !c.f.loop)) { const xn = rmsN(hout, b.g2.data), zc = dense(xn, b.halt.data, 1)[0] + b.haltb.data[0];
        push({ id: P + "halt" + r.pass, l: L, group: "head", side: true, title: `Layer ${L}: halting head`, n: 1, labels: ["stop?"], act: ACT.sigmoid, z: [zc], out: [sig(zc)], bias: [b.haltb.data[0]], biasNote: `Has a bias: ${b.haltb.data[0].toFixed(4)}.`, ins: [{ from: prev, kind: "dense-norm", W: b.halt.data, cols: 1, g: b.g2.data }], info: "Should this character take a second pass through the loop?" }); }
      if (b.ver) { const xn = rmsN(hout, b.verNorm.data), zc = dense(xn, b.ver.data, 1)[0] + b.verb.data[0];
        push({ id: P + "ver", l: L, group: "head", side: true, title: `Layer ${L}: verifier`, n: 1, labels: ["looks right?"], act: ACT.sigmoid, z: [zc], out: [sig(zc)], bias: [b.verb.data[0]], biasNote: `Has a bias: ${b.verb.data[0].toFixed(4)}.`, ins: [{ from: prev, kind: "dense-norm", W: b.ver.data, cols: 1, g: b.verNorm.data }], info: "Does the text so far look like real text?" }); }
      ri++;
    }
    curR = null;
    const hf = row(tr.hidden.data, rowS, d), xn = rmsN(hf, W["final.norm"].data);
    const sFN = push({ id: "fnorm", l: 101, group: "norm", title: "Final RMSNorm", n: d, labels: lab("x", d), act: ACT.rms, z: hf, out: xn, gain: Array.from(W["final.norm"].data), bias: null, biasNote: "No bias.", ins: [{ from: prev, kind: "one" }], info: "The last norm before the output." });
    const Hd = W.head.data, lg = row(tr.logits.data, t, V), mx = Math.max(...lg), ex2 = lg.map(v => Math.exp(v - mx)), zs = ex2.reduce((a, b) => a + b, 0);
    push({ id: "out", l: 101, group: "output", title: "Next character", n: V, labels: Array.from({ length: V }, (_, i) => chars(i)), act: ACT.softmax, z: lg, out: ex2.map(v => v / zs), bias: null, biasNote: NO_BIAS, ins: [{ from: sFN, kind: "dense", W: Hd, cols: V }], info: "logits = x W_head, then softmax: the chance of each next character." });
    return out;
  }

  /* The backward pass, unit by unit: tg = m.traceGrad(ids, t, target, {passes}) and S = stages(m, tg, ids, t, ...).
     Fills each stage's gout (dL/d its outputs) and gz (dL/d its scores z, where it has them) for the loss
     -ln P(target) at position t. Values the tape keeps are read from it; the rest are worked out here from the
     tape's values by the chain rule, row t only (feed-forward units, experts and norms act on one row at a time).
     A unit's slope can come from later characters too: attention and the delta rule carry it back across positions,
     and the tape's numbers already include that. Returns { loss, p, target }. */
  function slopes(m, tg, S) {
    const c = m.cfg, d = c.d, V = c.V, t = tg.t, rowS = tg.R + t, W = weights(m), dsig = x => { const q = sig(x); return q * (1 - q); };
    const G = (T, n) => (T && T.grad ? row(T.grad, rowS, n) : new Array(n).fill(0));
    const rmsBack = (x, g, gy) => { const n = x.length, r = 1 / Math.sqrt(x.reduce((a, v) => a + v * v, 0) / n + 1e-5); let dot = 0; for (let j = 0; j < n; j++) dot += gy[j] * g[j] * x[j]; return x.map((v, j) => gy[j] * g[j] * r - v * r * r * r * dot / n); };
    const byId = new Map(S.map(s => [s.id, s]));
    const firstHin = tg.rec.find(r => !r.correct && r.T);
    const lg = row(tg.logits.data, t, V), mx = Math.max(...lg), ex = lg.map(v => Math.exp(v - mx)), zs = ex.reduce((a, b) => a + b, 0), p = ex.map(v => v / zs);
    for (const s of S) {
      const key = s.id.includes(".") ? s.id.slice(s.id.indexOf(".") + 1) : s.id, r = s.r, T = r && r.T, P = s.id.slice(0, s.id.indexOf(".") + 1);
      s.gz = null; s.gout = null; s.gNote = "";
      if (key === "tok") { s.gNote = "The input is fixed: nothing upstream to change."; continue; }
      if (key === "emb") { s.gout = G(firstHin.T.hin, d); s.gz = s.gout; continue; }
      if (key === "draft") { const nx = byId.get(P + "corr"), Wc = nx.ins[0].W, gc = G(T.out, d), gate = r.gate;
        s.gout = Array.from({ length: d + 1 }, (_, i) => { let a = 0; for (let k = 0; k < d; k++) a += Wc[i * d + k] * gc[k]; return gate * a; });
        s.gNote = "Training holds the draft constant: this slope stops here and does not reach the tap's own weights."; continue; }
      if (key === "corr") { s.gout = G(T.out, d); s.gz = s.gout; continue; }
      if (key.startsWith("pass")) { s.gout = G(T.hin, d); s.gNote = "The pass offset's slope is this unit's slope: it is added straight to the stream."; continue; }
      if (key === "n1") { s.gout = G(T.hn, d); s.gz = rmsBack(row(r.hin, rowS, d), s.gain, s.gout); continue; }
      if (key === "z") {
        const nz = s.n; s.gz = G(T.z, nz);
        if (r.mixer === "linear") { const q = G(T.q, d), k = G(T.k, d), g = G(T.gate, d), sp = G(T.sp, c.Hq), zz = s.z;
          s.gout = [].concat(q, k, s.gz.slice(2 * d, 3 * d), g, sp, s.gz.slice(4 * d + c.Hq).map((v, h) => v / dsig(zz[4 * d + c.Hq + h]))); }
        else { const Dq = c.Hq * (d / c.Hq), Dk = c.Hkv * (d / c.Hq), yv = row(r.y, rowS, Dq), gg = G(T.gated, Dq);
          s.gout = [].concat(G(T.q, Dq), G(T.k, Dk), s.gz.slice(Dq + Dk, Dq + 2 * Dk), gg.map((v, j) => v * yv[j])); }
        continue; }
      if (key === "y") { s.gout = G(T.y, d); s.gNote = "The slope also flows on to the earlier characters this one read from, and to their values."; continue; }
      if (key === "g") { s.gout = G(T.gated, d); continue; }
      if (key === "o") { s.gout = G(T.o, d); s.gz = s.gout; continue; }
      if (key === "add1") { s.gout = G(T.hmid, d); continue; }
      if (key === "n2") { s.gout = G(T.hn2, d); s.gz = rmsBack(row(r.hmid, rowS, d), s.gain, s.gout); continue; }
      if (key === "add2") { s.gout = G(T.hout, d); continue; }
      if (key === "f") { s.gout = G(T.hout, d); s.gz = s.gout; continue; }
      if (key === "conf" || key.startsWith("halt") || key === "ver") { s.gout = [0]; s.gz = [0]; s.gNote = "Not on the path to the next character, so its slope for this loss is 0 (training gives it a small loss of its own)."; continue; }
      if (key === "fnorm") { const gl = row(tg.logits.grad, t, V), Hd = W.head.data; s.gout = Array.from({ length: d }, (_, j) => { let a = 0; for (let v = 0; v < V; v++) a += Hd[j * V + v] * gl[v]; return a; }); s.gz = G(tg.hidden, d); continue; }
      if (key === "out") { s.gz = row(tg.logits.grad, t, V); s.gout = p.map((q, v) => (v === tg.target ? -1 / q : 0)); continue; }
    }
    // the feed-forward and expert units, worked back from dL/df on row t
    for (const s of S) {
      const key = s.id.slice(s.id.indexOf(".") + 1), P = s.id.slice(0, s.id.indexOf(".") + 1);
      if (key === "u" || key === "eu") {
        const sf = byId.get(P + "f"), gf = sf.gout, sa = byId.get(P + (key === "u" ? "a" : "ea")), sb = byId.get(P + (key === "u" ? "b" : "eb")), e = sf.ins[0], h = s.n;
        const gu = new Array(h).fill(0);
        if (key === "u") { for (let j = 0; j < h; j++) { let a = 0; for (let k = 0; k < d; k++) a += e.W[j * d + k] * gf[k]; gu[j] = a; } }
        else { for (let j = 0; j < h; j++) { const x = Math.floor(j / e.h), jj = j % e.h, w = e.gw[x]; if (!w) continue; let a = 0; for (let k = 0; k < d; k++) a += e.Ws[x][jj * d + k] * gf[k]; gu[j] = w * a; } }
        s.gout = gu;
        sa.gout = gu.map((g, j) => g * sb.z[j]);
        sa.gz = sa.gout.map((g, j) => { const q = sig(sa.z[j]); return g * q * (1 + sa.z[j] * (1 - q)); });
        sb.gout = gu.map((g, j) => g * sa.out[j]); sb.gz = sb.gout;
        if (key === "eu") { const sr = byId.get(P + "r"), E2 = sr.n, gf2 = gf, dg = new Array(E2).fill(0);
          for (let x = 1; x < e.Ws.length; x++) { const ee = x - 1; if (!e.gw[x]) continue; const uo = s.out.slice(x * e.h, x * e.h + e.h), fo = dense(uo, e.Ws[x], d); dg[ee] = fo.reduce((a, v, k) => a + v * gf2[k], 0); }
          const zsum = sr.chosen.reduce((a, q) => a + sr.out[q], 0), dot = sr.chosen.reduce((a, q) => a + sr.weight[q] * dg[q], 0);
          sr.gout = sr.out.map((_, q) => (sr.chosen.includes(q) ? (dg[q] - dot) / zsum : 0)); sr.gz = sr.gout.map((g, q) => g * dsig(sr.z[q])); }
      }
    }
    return { loss: tg.loss, p: p[tg.target], target: tg.target };
  }

  /* The chain rule checked on the tape: around every norm, dL/dh = (the slope through the norm, worked here) + (the
     slope straight along the residual); the feed-forward gate units and the router against the tape's own slopes; the
     final norm against the tape. Returns the largest difference. */
  function checkSlopes(m, tg, S) {
    const d = m.cfg.d, rowS = tg.R + tg.t, row2 = (a, n) => Array.from(a.slice(rowS * n, rowS * n + n)), by = new Map(S.map(s => [s.id, s]));
    let worst = 0; const cmp = (a, b) => a.forEach((v, j) => { worst = Math.max(worst, Math.abs(v - b[j])); });
    for (const s of S) { const r = s.r, key = s.id.slice(s.id.indexOf(".") + 1);
      if (key === "n1") cmp(row2(r.T.hin.grad, d), s.gz.map((v, j) => v + by.get(s.id.replace("n1", "add1")).gout[j]));
      if (key === "n2") cmp(row2(r.T.hmid.grad, d), s.gz.map((v, j) => v + by.get(s.id.replace("n2", "add2")).gout[j]));
      if (key === "a" && r.T.a) cmp(row2(r.T.a.grad, s.n), s.gz);
      if (key === "r" && r.T.router) cmp(row2(r.T.router.grad, s.n), s.gz); }
    const fn = by.get("fnorm"), x = fn.z, g = fn.gain, n = x.length, rr = 1 / Math.sqrt(x.reduce((a, v) => a + v * v, 0) / n + 1e-5); let dot = 0; for (let j = 0; j < n; j++) dot += fn.gout[j] * g[j] * x[j];
    cmp(fn.gz, x.map((v, j) => fn.gout[j] * g[j] * rr - v * rr ** 3 * dot / n));
    return worst;
  }

  // the incoming edges of unit k of stage s: [{from stage, unit, w (or null), x, contrib}]
  function incoming(S, s, k) {
    const st = S[s], res = [], gz = st.gz ? st.gz[k] : null;
    for (const e of st.ins) {
      const F = S[e.from], x = F.out;
      if (e.kind === "dense") for (let i = 0; i < F.n; i++) { const w = e.W[i * e.cols + (e.off || 0) + k] * (e.scale || 1); res.push({ from: e.from, i, w, x: x[i], c: w * x[i], s: gz ? x[i] * (e.scale || 1) * gz : null }); }
      else if (e.kind === "dense-norm") for (let i = 0; i < F.n; i++) { const w = e.W[i * e.cols + k]; res.push({ from: e.from, i, w, x: x[i], c: null, note: "after RMSNorm" }); }
      else if (e.kind === "dense-ex") { const ex = Math.floor(k / e.h), j = k % e.h, Wm = e.Ws[ex]; for (let i = 0; i < F.n; i++) { const w = Wm[i * e.h + j]; res.push({ from: e.from, i, w, x: x[i], c: w * x[i], s: gz != null && st.on && st.on[k] ? x[i] * gz : gz != null ? 0 : null }); } }
      else if (e.kind === "dense-exout") for (let i = 0; i < F.n; i++) { const ex = Math.floor(i / e.h), j = i % e.h, gw = e.gw[ex]; if (!gw) continue; const w = e.Ws[ex][j * st.n + k] * gw; res.push({ from: e.from, i, w, x: x[i], c: w * x[i], s: gz != null ? x[i] * gw * gz : null }); }
      else if (e.kind === "one") { const i = k + (e.off || 0); res.push({ from: e.from, i, w: null, x: x[i], c: null, note: e.note }); }
      else if (e.kind === "mix") { res.push({ from: e.from, i: (e.off || 0) + k, w: null, x: x[(e.off || 0) + k], c: null, note: "this character's value, mixed with earlier characters' values" }); }
    }
    return res;
  }
  // the units unit k of stage s feeds: [{to stage, unit, w}]
  function outgoing(S, s, k) {
    const res = [];
    for (let j = s + 1; j < S.length && j <= s + 14; j++) for (const e of S[j].ins) {
      if (e.from !== s) continue; const T2 = S[j];
      if (e.kind === "dense" || e.kind === "dense-norm") for (let q = 0; q < T2.n; q++) res.push({ to: j, i: q, w: e.W[k * e.cols + (e.off || 0) + q] * (e.scale || 1) });
      else if (e.kind === "dense-ex") { for (let ex = 0; ex < e.Ws.length; ex++) for (let q = 0; q < e.h; q++) res.push({ to: j, i: ex * e.h + q, w: e.Ws[ex][k * e.h + q] }); }
      else if (e.kind === "dense-exout") { const ex = Math.floor(k / e.h), jj = k % e.h; if (e.gw[ex]) for (let q = 0; q < T2.n; q++) res.push({ to: j, i: q, w: e.Ws[ex][jj * T2.n + q] * e.gw[ex] }); }
      else if (e.kind === "one" || e.kind === "mix") { const q = k - (e.off || 0); if (q >= 0 && q < T2.n) res.push({ to: j, i: q, w: null }); }
    }
    return res;
  }
  // recomputed sums against the trace: the largest difference over every residual add
  function check(S) {
    let worst = 0;
    for (const s of S) {
      if (s.check) s.out.forEach((v, j) => { worst = Math.max(worst, Math.abs(s.check.a[j] + s.check.f[j] - v)); });
      if (s.id.endsWith(".add1")) { const a = S[s.ins[0].from].out, o = S[s.ins[1].from].out; s.out.forEach((v, j) => { worst = Math.max(worst, Math.abs(a[j] + o[j] - v)); }); }
    }
    return worst;
  }

  root.UNITS = { STARTER, HIDDEN, mulberry32, init, forward, grads, backprop, step, train, race, activeShare, accuracy, dataset, scaler, clone, ACT, stages, slopes, checkSlopes, incoming, outgoing, check };
})(typeof window !== "undefined" ? window : globalThis);
