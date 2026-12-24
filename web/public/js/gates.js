/*
 * gates.js - the logic-gate networks in JavaScript: the same arithmetic as transparent_transformer/logic_gates.py
 * (forward, binary cross-entropy, the hand-written backward pass, plain gradient descent), in float64 like NumPy.
 *
 *   Gates.forward(params, X)              -> [h0, h1, ..., yhat]   every layer's activations, one row per example
 *   Gates.grads(params, X, Y)             -> { loss, g }           g[l] = [dW, db]
 *   Gates.train(params, X, Y, steps, lr)  -> { params, losses }    from the same start, lands on Python's numbers
 *   Gates.init(sizes, seed)               -> params                Glorot uniform from a seeded generator (mulberry32;
 *                                                                  not NumPy's, so browser seeds differ from Python's)
 *   Gates.trace(net, params)              -> a trace for the Tensor Inspector (inputs, W, b, u, h per layer, loss)
 *
 * params is a list of [W, b] per layer, with W as rows of numbers (fan_in rows, fan_out columns): h W + b.
 */
(function (root) {
  "use strict";
  const sigmoid = z => 1 / (1 + Math.exp(-z));
  const EPS = 1e-12;

  function layer(H, W, b) {                                 // sigma(H W + b), row by row
    const n = H.length, k = W.length, m = b.length, out = new Array(n);
    for (let i = 0; i < n; i++) {
      const row = new Array(m);
      for (let j = 0; j < m; j++) { let s = 0; for (let t = 0; t < k; t++) s += H[i][t] * W[t][j]; row[j] = s + b[j]; }
      out[i] = row;
    }
    return out;
  }
  function forward(params, X) {
    const hs = [X];
    for (const [W, b] of params) hs.push(layer(hs[hs.length - 1], W, b).map(r => r.map(sigmoid)));
    return hs;
  }
  /** the weighted sums u = h W + b of every layer (before the sigmoid), for the Inspector */
  function sums(params, X) {
    const us = [], hs = [X];
    for (const [W, b] of params) { const u = layer(hs[hs.length - 1], W, b); us.push(u); hs.push(u.map(r => r.map(sigmoid))); }
    return us;
  }
  function loss(yhat, Y) {
    let s = 0, c = 0;
    for (let i = 0; i < Y.length; i++) for (let j = 0; j < Y[i].length; j++) {
      const p = yhat[i][j], y = Y[i][j];
      s += y * Math.log(p + EPS) + (1 - y) * Math.log(1 - p + EPS); c++;
    }
    return -s / c;
  }
  function grads(params, X, Y) {
    const hs = forward(params, X), n = Y.length, m = Y[0].length, L = params.length, g = new Array(L);
    let delta = hs[L].map((r, i) => r.map((v, j) => (v - Y[i][j]) / (n * m)));
    for (let l = L - 1; l >= 0; l--) {
      const H = hs[l], W = params[l][0], k = W.length, w = W[0].length;
      const dW = Array.from({ length: k }, (_, a) => Array.from({ length: w }, (_, c) => { let s = 0; for (let i = 0; i < n; i++) s += H[i][a] * delta[i][c]; return s; }));
      const db = Array.from({ length: w }, (_, c) => { let s = 0; for (let i = 0; i < n; i++) s += delta[i][c]; return s; });
      g[l] = [dW, db];
      if (l) delta = H.map((hr, i) => hr.map((h, a) => { let s = 0; for (let c = 0; c < w; c++) s += delta[i][c] * W[a][c]; return s * h * (1 - h); }));
    }
    return { loss: loss(hs[L], Y), g };
  }
  const copy = params => params.map(([W, b]) => [W.map(r => r.slice()), b.slice()]);
  function step(params, g, lr) {
    return params.map(([W, b], l) => [W.map((r, a) => r.map((v, c) => v - lr * g[l][0][a][c])), b.map((v, c) => v - lr * g[l][1][c])]);
  }
  function train(params, X, Y, steps, lr, every = 10) {
    let p = copy(params); const losses = [];
    for (let s = 0; s <= steps; s++) {
      const { loss: l, g } = grads(p, X, Y);
      if (s % every === 0 || s === steps) losses.push([s, l]);
      if (s === steps) break;
      p = step(p, g, lr);
    }
    return { params: p, losses };
  }
  function mulberry32(a) {
    return function () { a |= 0; a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  }
  function init(sizes, seed) {
    const r = mulberry32(seed), params = [];
    for (let l = 0; l + 1 < sizes.length; l++) {
      const a = Math.sqrt(6 / (sizes[l] + sizes[l + 1]));
      params.push([Array.from({ length: sizes[l] }, () => Array.from({ length: sizes[l + 1] }, () => (r() * 2 - 1) * a)), new Array(sizes[l + 1]).fill(0)]);
    }
    return params;
  }
  function boundary(params, res = 33) {                    // row r: b = r / (res - 1); column c: a = c / (res - 1)
    const X = [];
    for (let r = 0; r < res; r++) for (let c = 0; c < res; c++) X.push([c / (res - 1), r / (res - 1)]);
    const out = forward(params, X).at(-1);
    return Array.from({ length: res }, (_, r) => Array.from({ length: res }, (_, c) => out[r * res + c][0]));
  }
  const correct = (yhat, Y) => yhat.filter((r, i) => r.every((v, j) => (v > 0.5) === (Y[i][j] > 0.5))).length;
  const rowName = (net, i) => net.inputs.map((n, k) => `${n}=${net.X[i][k]}`).join(" ");

  /** a trace in the Tensor Inspector's format: every tensor of this network on its whole truth table */
  function trace(net, params, ref) {
    const hs = forward(params, net.X), us = sums(params, net.X), L = params.length, ops = [], byId = {};
    const rows = net.X.map((_, i) => rowName(net, i));
    const unit = (l, j) => (l === 0 ? net.inputs[j] : l === L ? net.outputs[j] : `hidden ${l}.${j + 1}`);
    const flat = a => Float64Array.from(a.flat(2));
    const gap = (a, b) => { let g = 0; a.flat().forEach((v, k) => { g = Math.max(g, Math.abs(v - b.flat()[k])); }); return g; };
    const add = op => { op.dtype = "float64"; ops.push(op); byId[op.id] = op; };
    add({ id: "h0", stage: "attention", label: "Inputs h(0): the truth table", shape: [net.X.length, net.inputs.length], data: flat(net.X), rows,
      eq: "h^{(0)} = x \\in \\{0, 1\\}^{n \\times " + net.inputs.length + "}", from: [], note: "Every combination of input bits, one row each. All rows go through the network at once.",
      cell: (r, c) => `row ${rows[r]}, input ${net.inputs[c]}` });
    for (let l = 1; l <= L; l++) {
      const [W, b] = params[l - 1], last = l === L, h = last ? "\\hat{y}" : `h^{(${l})}`;
      add({ id: `W${l}`, stage: "weights", label: `Weights W(${l})`, shape: [W.length, W[0].length], data: flat(W), rows: W.map((_, a) => unit(l - 1, a)),
        eq: `W^{(${l})} \\in \\mathbb{R}^{${W.length} \\times ${W[0].length}}`, from: [], note: `Trained weights of layer ${l}. Row = the unit sending, column = the unit receiving. Warm = positive (excites), cool = negative (inhibits).`,
        cell: (r, c) => `${unit(l - 1, r)} → ${unit(l, c)}` });
      add({ id: `b${l}`, stage: "weights", label: `Biases b(${l})`, shape: [b.length], data: Float64Array.from(b), rows: [`b(${l})`],
        eq: `b^{(${l})} \\in \\mathbb{R}^{${b.length}}`, from: [], note: "One bias per unit: how easily it switches on before any input arrives.", cell: (r, c) => `bias of ${unit(l, c)}` });
      add({ id: `u${l}`, stage: "weights", label: `Weighted sums u(${l})`, shape: [us[l - 1].length, b.length], data: flat(us[l - 1]), rows,
        eq: `u^{(${l})} = h^{(${l - 1})} W^{(${l})} + b^{(${l})}`, from: [l === 1 ? "h0" : `h${l - 1}`, `W${l}`, `b${l}`], note: "Before the sigmoid: positive means the unit leans towards 1, negative towards 0.",
        cell: (r, c) => `row ${rows[r]}, ${unit(l, c)}` });
      const op = { id: `h${l}`, stage: "attention", label: last ? "Outputs ŷ" : `Hidden layer h(${l})`, shape: [hs[l].length, b.length], data: flat(hs[l]), rows,
        eq: `${h} = \\sigma\\left(u^{(${l})}\\right)`, from: [`u${l}`], note: last ? `Read as a bit: 1 if above 0.5. Right on ${correct(hs[l], net.Y)} of ${net.Y.length} rows.` : "Each hidden unit has learned a smaller gate of its own; together they make the one asked for.",
        cell: (r, c) => `row ${rows[r]}, ${unit(l, c)}` };
      if (ref && ref[l]) op.check = `Recomputed here in JavaScript from the weights; largest difference from the Python (NumPy) run: ${gap(hs[l], ref[l]).toExponential(1)}.`;
      add(op);
    }
    add({ id: "loss", stage: "weights", label: "Loss", shape: [1], data: Float64Array.of(loss(hs[L], net.Y)), rows: ["loss"],
      eq: "\\mathcal{L} = -\\frac{1}{nm}\\sum_{i,j} \\left[y_{ij}\\log\\hat{y}_{ij} + (1-y_{ij})\\log(1-\\hat{y}_{ij})\\right]", from: [`h${L}`],
      note: "Binary cross-entropy over every row and output bit. 0 is perfect; ln 2 = 0.693 is a network that always says 0.5.", cell: () => "the loss" });
    return { ops, byId, prompt: net.name, V: 0, T: -1 };
  }
  root.Gates = { sigmoid, forward, sums, loss, grads, train, step, copy, init, boundary, correct, rowName, trace, mulberry32 };
})(typeof window !== "undefined" ? window : globalThis);
