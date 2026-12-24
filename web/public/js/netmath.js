/* Every step of a small multi-layer network: the browser twin of transparent_transformer/net_steps.py.
   4 inputs -> hidden 1 (4) -> hidden 2 (3) -> 3 outputs -> softmax, cross-entropy loss. Row vectors: z = a W + b.
   Matrices are arrays of rows. tests/test_net_steps.py checks every number here against the Python reference. */
(function (root) {
  "use strict";
  const SIZES = [4, 4, 3, 3], ACTS = ["sigmoid", "tanh", "relu", "leaky"], LEAK = 0.01, SEED = 7;
  const NAMES = { sigmoid: "sigmoid", tanh: "tanh", relu: "ReLU", leaky: "leaky ReLU" };

  function mulberry32(seed) {
    let a = seed >>> 0;
    return () => { a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  }

  // ---------------------------------------------------------------- tiny matrix helpers (arrays of rows)
  const zeros = (n, m) => Array.from({ length: n }, () => new Array(m).fill(0));
  const T = A => A[0].map((_, j) => A.map(r => r[j]));
  function matmul(A, B) {
    const n = A.length, k = B.length, m = B[0].length, C = zeros(n, m);
    for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) { let s = 0; for (let t = 0; t < k; t++) s += A[i][t] * B[t][j]; C[i][j] = s; }
    return C;
  }
  const addRow = (A, b) => A.map(r => r.map((v, j) => v + b[j]));
  const map = (A, f) => A.map((r, i) => r.map((v, j) => f(v, i, j)));
  const colSum = A => A[0].map((_, j) => A.reduce((s, r) => s + r[j], 0));

  // ---------------------------------------------------------------- data
  function standardize(rows) {     // rows: [{x: [4 raw], y, split}] -> training mean and population sd
    const tr = rows.filter(r => r.split === "train"), n = tr.length;
    const mean = [0, 1, 2, 3].map(j => tr.reduce((s, r) => s + r.x[j], 0) / n);
    const sd = [0, 1, 2, 3].map(j => Math.sqrt(tr.reduce((s, r) => s + (r.x[j] - mean[j]) ** 2, 0) / n));
    const pack = s => { const R = rows.filter(r => r.split === s); return { raw: R.map(r => r.x), x: R.map(r => r.x.map((v, j) => (v - mean[j]) / sd[j])), y: R.map(r => r.y) }; };
    return { mean, sd, train: pack("train"), test: pack("test") };
  }

  // ---------------------------------------------------------------- parameters
  function init(seed = SEED) {
    const r = mulberry32(seed), P = {};
    for (let l = 0; l < 3; l++) {
      const nin = SIZES[l], nout = SIZES[l + 1], lim = Math.sqrt(6 / (nin + nout));
      P["W" + (l + 1)] = Array.from({ length: nin }, () => Array.from({ length: nout }, () => (2 * r() - 1) * lim));
      P["b" + (l + 1)] = Array.from({ length: nout }, () => (2 * r() - 1) * 0.1);
    }
    return P;
  }
  const copy = P => { const Q = {}; for (const k in P) Q[k] = Array.isArray(P[k][0]) ? P[k].map(r => r.slice()) : P[k].slice(); return Q; };

  // ---------------------------------------------------------------- activations
  const f = {
    sigmoid: z => 1 / (1 + Math.exp(-z)), tanh: z => Math.tanh(z),
    relu: z => (z > 0 ? z : 0), leaky: z => (z > 0 ? z : LEAK * z),
  };
  const df = {   // f'(z) from z and a = f(z)
    sigmoid: (z, a) => a * (1 - a), tanh: (z, a) => 1 - a * a,
    relu: z => (z > 0 ? 1 : 0), leaky: z => (z > 0 ? 1 : LEAK),
  };
  function softmax(row) { const m = Math.max(...row), e = row.map(v => Math.exp(v - m)), s = e.reduce((a, b) => a + b, 0); return e.map(v => v / s); }

  // ---------------------------------------------------------------- forward, loss, backward, step
  function forward(P, X, acts) {
    if (!Array.isArray(X[0])) X = [X];
    const z1 = addRow(matmul(X, P.W1), P.b1), a1 = map(z1, f[acts[0]]);
    const z2 = addRow(matmul(a1, P.W2), P.b2), a2 = map(z2, f[acts[1]]);
    const z3 = addRow(matmul(a2, P.W3), P.b3), p = z3.map(softmax);
    return { x: X, z1, a1, z2, a2, z3, p };
  }
  function loss(F, Y) { if (!Array.isArray(Y)) Y = [Y]; return -Y.reduce((s, y, i) => s + Math.log(F.p[i][y]), 0) / Y.length; }
  function backward(P, F, Y, acts) {
    if (!Array.isArray(Y)) Y = [Y];
    const n = Y.length;
    const d3 = F.p.map((r, i) => r.map((v, j) => (v - (j === Y[i] ? 1 : 0)) / n));
    const g = { d3, W3: matmul(T(F.a2), d3), b3: colSum(d3) };
    const e2 = matmul(d3, T(P.W3)), d2 = map(e2, (v, i, j) => v * df[acts[1]](F.z2[i][j], F.a2[i][j]));
    Object.assign(g, { e2, d2, W2: matmul(T(F.a1), d2), b2: colSum(d2) });
    const e1 = matmul(d2, T(P.W2)), d1 = map(e1, (v, i, j) => v * df[acts[0]](F.z1[i][j], F.a1[i][j]));
    Object.assign(g, { e1, d1, W1: matmul(T(F.x), d1), b1: colSum(d1) });
    return g;
  }
  function step(P, g, lr) {
    const Q = {};
    for (const k in P) Q[k] = Array.isArray(P[k][0]) ? P[k].map((r, i) => r.map((v, j) => v - lr * g[k][i][j])) : P[k].map((v, j) => v - lr * g[k][j]);
    return Q;
  }
  const accuracy = (P, X, Y, acts) => { const F = forward(P, X, acts); return F.p.filter((r, i) => r.indexOf(Math.max(...r)) === Y[i]).length / Y.length; };

  function gd(P, X, Y, acts, lr, epochs) {
    P = copy(P); const curve = [loss(forward(P, X, acts), Y)];
    for (let e = 0; e < epochs; e++) { P = step(P, backward(P, forward(P, X, acts), Y, acts), lr); curve.push(loss(forward(P, X, acts), Y)); }
    return { P, curve };
  }
  // one stochastic gradient descent run; onBatch(info) sees every update (for the animation)
  function sgd(P, X, Y, acts, lr, epochs, batch, seed = 1, onBatch) {
    P = copy(P);
    const r = mulberry32(seed), n = Y.length, curve = [loss(forward(P, X, acts), Y)], mb = [];
    for (let e = 0; e < epochs; e++) {
      const order = Array.from({ length: n }, (_, i) => i);
      for (let i = n - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [order[i], order[j]] = [order[j], order[i]]; }
      for (let s = 0; s < n; s += batch) {
        const idx = order.slice(s, s + batch), Xb = idx.map(i => X[i]), Yb = idx.map(i => Y[i]);
        const F = forward(P, Xb, acts), L = loss(F, Yb);
        mb.push(L);
        const g = backward(P, F, Yb, acts);
        if (onBatch) onBatch({ epoch: e, idx, loss: L, g, P });
        P = step(P, g, lr);
      }
      curve.push(loss(forward(P, X, acts), Y));
    }
    return { P, curve, mb };
  }

  root.NETMATH = { SIZES, ACTS, NAMES, LEAK, SEED, mulberry32, standardize, init, copy, f, df, softmax, forward, loss, backward, step, accuracy, gd, sgd, matmul, T };
})(typeof window !== "undefined" ? window : globalThis);
