/* The whole agent, every equation, part 1: the browser twin of transparent_transformer/agent_math.py. window.AGENTMATH.
   2 inputs -> hidden 1 (4) -> hidden 2 (4) -> hidden 3 (4) -> 1 output -> sigmoid, binary cross-entropy. Row vectors:
   Z = A W + b, A = f(Z), the whole batch at once. Matrices are arrays of rows. Every product and sum adds in the same
   order as the Python reference (k from 0 up, points from first to last), so the two agree to the last few bits.
   tests/test_agent_math.py and the page's build check every recorded number. */
(function (root) {
  "use strict";
  const SIZES = [2, 4, 4, 4, 1], ACTS = ["linear", "sigmoid", "tanh", "relu", "leaky", "gelu", "silu"], LEAK = 0.01, GA = Math.sqrt(2 / Math.PI);
  const LR = 0.5, EPOCHS = 2000, SEEDS = 8, EVERY = 20, SOLVED = 0.05, WALK = ["tanh", "leaky", "gelu"], WALK_SEED = 1;
  const NAMES = { linear: "linear", sigmoid: "sigmoid", tanh: "tanh", relu: "ReLU", leaky: "leaky ReLU", gelu: "GELU", silu: "SiLU" };
  // each activation and its slope as TeX, for the page
  const TEX = {
    linear: ["f(z) = z", "f'(z) = 1"],
    sigmoid: ["\\sigma(z) = \\frac{1}{1 + e^{-z}}", "\\sigma'(z) = \\sigma(z)\\,\\big(1 - \\sigma(z)\\big)"],
    tanh: ["\\tanh z = \\frac{e^{z} - e^{-z}}{e^{z} + e^{-z}}", "\\tanh' z = 1 - \\tanh^2 z"],
    relu: ["\\mathrm{ReLU}(z) = \\max(0, z)", "\\mathrm{ReLU}'(z) = [z > 0]"],
    leaky: ["\\mathrm{leaky}(z) = \\begin{cases} z & z > 0 \\\\ 0.01\\,z & z \\le 0 \\end{cases}", "\\mathrm{leaky}'(z) = \\begin{cases} 1 & z > 0 \\\\ 0.01 & z \\le 0 \\end{cases}"],
    gelu: ["\\mathrm{GELU}(z) = \\tfrac12 z\\big(1 + \\tanh u\\big),\\ u = \\sqrt{2/\\pi}\\,(z + 0.044715 z^3)", "\\mathrm{GELU}'(z) = \\tfrac12(1 + \\tanh u) + \\tfrac12 z\\,(1 - \\tanh^2 u)\\sqrt{2/\\pi}\\,(1 + 3 \\cdot 0.044715 z^2)"],
    silu: ["\\mathrm{SiLU}(z) = z\\,\\sigma(z)", "\\mathrm{SiLU}'(z) = \\sigma(z)\\big(1 + z(1 - \\sigma(z))\\big)"],
  };

  function mulberry32(seed) {
    let a = seed >>> 0;
    return () => { a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  }

  // ------------------------------------------------------------------------------------ the tasks
  function tasks() {
    const corners = [[0, 0], [0, 1], [1, 0], [1, 1]], g = [0, 1, 2, 3, 4, 5].map(i => i / 5), grid = [];
    for (const b of g) for (const a of g) grid.push([a, b]);
    const ring = grid.map(([a, b]) => ((a - 0.5) ** 2 + (b - 0.5) ** 2 < 0.3 ** 2 ? 1 : 0));
    const checker = grid.map(([a, b]) => ((a > 0.5) !== (b > 0.5) ? 1 : 0));
    const wave = grid.map(([a, b]) => (b > 0.5 + 0.3 * Math.sin(2 * Math.PI * a) ? 1 : 0));
    return {
      xor: { name: "XOR", x: corners, y: [0, 1, 1, 0], about: "1 when exactly one input is 1" },
      and: { name: "AND", x: corners, y: [0, 0, 0, 1], about: "1 when both inputs are 1" },
      ring: { name: "Ring", x: grid, y: ring, about: "1 inside a circle of radius 0.3 around the centre" },
      checker: { name: "Checker", x: grid, y: checker, about: "XOR on the whole square: 1 in two opposite quarters" },
      wave: { name: "Wave", x: grid, y: wave, about: "1 above the curve 0.5 + 0.3 sin(2 pi x)" },
    };
  }

  // ------------------------------------------------------------------------------------ parameters
  function init(seed) {
    const r = mulberry32(seed), P = [];
    for (let l = 0; l < SIZES.length - 1; l++) {
      const lim = Math.sqrt(6 / (SIZES[l] + SIZES[l + 1]));
      const W = Array.from({ length: SIZES[l] }, () => Array.from({ length: SIZES[l + 1] }, () => (2 * r() - 1) * lim));
      const b = Array.from({ length: SIZES[l + 1] }, () => (2 * r() - 1) * 0.1);
      P.push({ W, b });
    }
    return P;
  }
  const copy = P => P.map(p => ({ W: p.W.map(r => r.slice()), b: p.b.slice() }));

  // ------------------------------------------------------------- exp and tanh, written out (bit for bit with Python)
  const LN2_HI = 6.93147180369123816490e-01, LN2_LO = 1.90821492927058770002e-10, INV_LN2 = 1.44269504088896338700e+00;
  const INV_FACT = []; { let f = 1; for (let k = 0; k < 14; k++) { if (k) f *= k; INV_FACT.push(1 / f); } }
  function xexp(x) {
    x = Math.min(700, Math.max(-700, x));
    const k = Math.floor(x * INV_LN2 + 0.5), r = (x - k * LN2_HI) - k * LN2_LO;
    let s = INV_FACT[13]; for (let c = 12; c >= 0; c--) s = s * r + INV_FACT[c];
    return k > 1000 ? s * 2 ** 500 * 2 ** (k - 500) : k < -1000 ? s * 2 ** -500 * 2 ** (k + 500) : s * 2 ** k;
  }
  function xtanh(z) { const t = xexp(-2 * Math.abs(z)), v = (1 - t) / (1 + t); return z < 0 ? -v : v; }

  // ------------------------------------------------------------------------------------ activations
  const sig = z => 1 / (1 + xexp(-z));
  function act(name, z) {
    switch (name) {
      case "linear": return z;
      case "sigmoid": return 1 / (1 + xexp(-z));
      case "tanh": return xtanh(z);
      case "relu": return Math.max(z, 0);
      case "leaky": return z > 0 ? z : LEAK * z;
      case "gelu": return 0.5 * z * (1 + xtanh(GA * (z + 0.044715 * z * z * z)));
      case "silu": return z / (1 + xexp(-z));
    }
    throw new Error(name);
  }
  function slope(name, z, a) {
    switch (name) {
      case "linear": return 1;
      case "sigmoid": return a * (1 - a);
      case "tanh": return 1 - a * a;
      case "relu": return z > 0 ? 1 : 0;
      case "leaky": return z > 0 ? 1 : LEAK;
      case "gelu": { const t = xtanh(GA * (z + 0.044715 * z * z * z)); return 0.5 * (1 + t) + 0.5 * z * (1 - t * t) * GA * (1 + 3 * 0.044715 * z * z); }
      case "silu": { const s = 1 / (1 + xexp(-z)); return s * (1 + z * (1 - s)); }
    }
    throw new Error(name);
  }
  const softplus = x => Math.max(x, 0) + Math.log1p(xexp(-Math.abs(x)));

  // ------------------------------------------------------------------------------------ fixed-order loops
  function mm(A, B) {                    // A (n x k) times B (k x m)
    const n = A.length, k = B.length, m = B[0].length, C = [];
    for (let i = 0; i < n; i++) { const row = new Array(m); for (let j = 0; j < m; j++) { let s = A[i][0] * B[0][j]; for (let t = 1; t < k; t++) s += A[i][t] * B[t][j]; row[j] = s; } C.push(row); }
    return C;
  }
  function mmT(A, B) {                   // A^T B, summed over the rows (the points) in order
    const n = A.length, p = A[0].length, q = B[0].length, C = [];
    for (let a = 0; a < p; a++) { const row = new Array(q); for (let c = 0; c < q; c++) { let s = A[0][a] * B[0][c]; for (let i = 1; i < n; i++) s += A[i][a] * B[i][c]; row[c] = s; } C.push(row); }
    return C;
  }
  function mmBT(A, B) {                  // A B^T
    const n = A.length, m = B.length, k = B[0].length, C = [];
    for (let i = 0; i < n; i++) { const row = new Array(m); for (let j = 0; j < m; j++) { let s = A[i][0] * B[j][0]; for (let t = 1; t < k; t++) s += A[i][t] * B[j][t]; row[j] = s; } C.push(row); }
    return C;
  }
  const rowsum = D => D[0].map((_, j) => { let s = D[0][j]; for (let i = 1; i < D.length; i++) s += D[i][j]; return s; });
  const mean = v => { let s = v[0]; for (let i = 1; i < v.length; i++) s += v[i]; return s / v.length; };
  const T = A => A[0].map((_, j) => A.map(r => r[j]));

  // ------------------------------------------------------------------------------------ forward and backward
  function forward(P, X, acts) {
    const F = { A: [X], Z: [] };
    P.forEach((p, l) => {
      const Z = mm(F.A[l], p.W).map(r => r.map((v, j) => v + p.b[j]));
      F.Z.push(Z);
      F.A.push(l < P.length - 1 ? Z.map(r => r.map(v => act(acts[l], v))) : Z.map(r => r.map(v => 1 / (1 + xexp(-v)))));
    });
    F.p = F.A[F.A.length - 1].map(r => r[0]);
    return F;
  }
  function lossTerms(F, Y) { return F.Z[F.Z.length - 1].map((r, i) => Y[i] * softplus(-r[0]) + (1 - Y[i]) * softplus(r[0])); }
  const loss = (F, Y) => mean(lossTerms(F, Y));
  function backward(P, F, Y, acts) {
    const n = Y.length, g = new Array(P.length), D = new Array(P.length), E = new Array(P.length - 1), S = new Array(P.length - 1);
    let d = F.p.map((p, i) => [(p - Y[i]) / n]);
    for (let l = P.length - 1; l >= 0; l--) {
      D[l] = d;
      g[l] = { W: mmT(F.A[l], d), b: rowsum(d) };
      if (l > 0) {
        E[l - 1] = mmBT(d, P[l].W);
        S[l - 1] = F.Z[l - 1].map((r, i) => r.map((z, j) => slope(acts[l - 1], z, F.A[l][i][j])));
        d = E[l - 1].map((r, i) => r.map((v, j) => v * S[l - 1][i][j]));
      }
    }
    return { g, D, E, S };
  }
  const step = (P, g, lr) => P.map((p, l) => ({ W: p.W.map((r, i) => r.map((v, j) => v - lr * g[l].W[i][j])), b: p.b.map((v, j) => v - lr * g[l].b[j]) }));
  const right = (F, Y) => F.p.reduce((s, p, i) => s + ((p > 0.5) === (Y[i] > 0.5) ? 1 : 0), 0);

  /* full-batch gradient descent from one seed; o.onEpoch(e, L, P) lets the page watch it. */
  function train(task, acts, seed, o = {}) {
    const lr = o.lr ?? LR, epochs = o.epochs ?? EPOCHS, every = o.every ?? EVERY, X = task.x, Y = task.y;
    let P = o.P ? copy(o.P) : init(seed), F, L, first = -1; const curve = [];
    for (let e = 0; e <= epochs; e++) {
      F = forward(P, X, acts); L = loss(F, Y);
      if (first < 0 && right(F, Y) === Y.length && L < SOLVED) first = e;
      if (e % every === 0) curve.push(L);
      if (o.onEpoch) o.onEpoch(e, L, P);
      if (e === epochs) break;
      P = step(P, backward(P, F, Y, acts).g, lr);
    }
    return { curve, loss: L, right: right(F, Y), first, P, F };
  }

  /* the largest gap between the backward pass and central differences, over every weight and bias */
  function finiteDiff(P, X, Y, acts, eps = 1e-6) {
    const g = backward(P, forward(P, X, acts), Y, acts).g; let worst = 0;
    P.forEach((p, l) => {
      const at = (key, i, j, v) => { const Q = copy(P); if (key === "W") Q[l].W[i][j] += v; else Q[l].b[j] += v; return loss(forward(Q, X, acts), Y); };
      p.W.forEach((r, i) => r.forEach((_, j) => { worst = Math.max(worst, Math.abs((at("W", i, j, eps) - at("W", i, j, -eps)) / (2 * eps) - g[l].W[i][j])); }));
      p.b.forEach((_, j) => { worst = Math.max(worst, Math.abs((at("b", 0, j, eps) - at("b", 0, j, -eps)) / (2 * eps) - g[l].b[j])); });
    });
    return worst;
  }

  /* the network's chance of 1 over an n x n grid of the unit square (rows from the top, y = 1 down to 0) */
  function field(P, acts, n = 41) {
    const pts = []; for (let r = 0; r < n; r++) for (let c = 0; c < n; c++) pts.push([c / (n - 1), 1 - r / (n - 1)]);
    const p = forward(P, pts, acts).p, out = [];
    for (let r = 0; r < n; r++) out.push(p.slice(r * n, r * n + n));
    return out;
  }

  const nParams = () => SIZES.slice(1).reduce((s, m, l) => s + SIZES[l] * m + m, 0);
  root.AGENTMATH = { SIZES, ACTS, NAMES, TEX, LEAK, GA, LR, EPOCHS, SEEDS, EVERY, SOLVED, WALK, WALK_SEED, mulberry32, xexp, xtanh, tasks, init, copy, act, slope, sig, softplus,
    mm, mmT, mmBT, rowsum, mean, T, forward, loss, lossTerms, backward, step, right, train, finiteDiff, field, nParams };
})(typeof window !== "undefined" ? window : globalThis);
