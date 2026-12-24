/* Track C, stage 5: the trainer of tools/make_optimizers.py, line for line, so the page can re-run every Python run.
   Full-batch sigmoid networks with the binary cross-entropy loss of transparent_transformer/logic_gates.py, and three
   update rules: plain gradient descent, momentum (heavy ball) and Adam. tests/js/check_c5.js checks it against Python. */
(function (root) {
  "use strict";
  const sig = z => 1 / (1 + Math.exp(-z));
  function forward(P, X) {
    const hs = [X];
    for (const [W, b] of P) {
      const h = hs[hs.length - 1], out = h.map(row => b.map((bj, j) => { let s = 0; for (let i = 0; i < row.length; i++) s += row[i] * W[i][j]; return sig(s + bj); }));
      hs.push(out);
    }
    return hs;
  }
  function lossOf(yh, Y) {
    let s = 0, n = 0;
    for (let r = 0; r < Y.length; r++) for (let k = 0; k < Y[r].length; k++) { s += Y[r][k] * Math.log(yh[r][k] + 1e-12) + (1 - Y[r][k]) * Math.log(1 - yh[r][k] + 1e-12); n++; }
    return -s / n;
  }
  function grads(P, X, Y) {
    const hs = forward(P, X), n = Y.length, m = Y[0].length, out = new Array(P.length);
    let delta = hs[hs.length - 1].map((row, r) => row.map((v, k) => (v - Y[r][k]) / (n * m)));
    for (let l = P.length - 1; l >= 0; l--) {
      const W = P[l][0], h = hs[l], nin = W.length, nout = W[0].length;
      const gW = Array.from({ length: nin }, (_, i) => Array.from({ length: nout }, (_, j) => { let s = 0; for (let r = 0; r < n; r++) s += h[r][i] * delta[r][j]; return s; }));
      const gb = Array.from({ length: nout }, (_, j) => { let s = 0; for (let r = 0; r < n; r++) s += delta[r][j]; return s; });
      out[l] = [gW, gb];
      if (l) delta = delta.map((row, r) => Array.from({ length: nin }, (_, i) => { let s = 0; for (let j = 0; j < nout; j++) s += row[j] * W[i][j]; return s * h[r][i] * (1 - h[r][i]); }));
    }
    return { loss: lossOf(hs[hs.length - 1], Y), g: out, yh: hs[hs.length - 1] };
  }
  const right = (yh, Y) => yh.every((row, r) => row.every((v, k) => (v > 0.5) === (Y[r][k] > 0.5)));
  const copy = P => P.map(([W, b]) => [W.map(r => r.slice()), b.slice()]);
  const zeros = P => P.map(([W, b]) => [W.map(r => r.map(() => 0)), b.map(() => 0)]);

  /* Train one network. o: { opt: "gd" | "momentum" | "adam", lr, steps, every (loss every k steps, 0 = none),
     stopAtSolve, beta, b1, b2, eps, trace(t, P, g) }. Returns { solved, loss, curve, P }. */
  function run(init, X, Y, o) {
    const B = o.beta ?? 0.9, B1 = o.b1 ?? 0.9, B2 = o.b2 ?? 0.999, EPS = o.eps ?? 1e-8;
    let P = copy(init); const M = zeros(init), V = zeros(init), curve = [];
    let solved = null, loss = NaN;
    for (let t = 0; t <= o.steps; t++) {
      const r = grads(P, X, Y); loss = r.loss;
      if (solved === null && right(r.yh, Y)) { solved = t; if (o.stopAtSolve) break; }
      if (o.every && (t % o.every === 0 || t === o.steps)) curve.push(loss);
      if (o.trace) o.trace(t, P, r.g);
      if (t === o.steps) break;
      const c1 = 1 - B1 ** (t + 1), c2 = 1 - B2 ** (t + 1);
      for (let l = 0; l < P.length; l++) for (let k = 0; k < 2; k++) {
        const p = P[l][k], g = r.g[l][k], m = M[l][k], v = V[l][k];
        const upd = (pv, gv, mv, vv, set) => {
          if (o.opt === "gd") set(pv - o.lr * gv, mv, vv);
          else if (o.opt === "momentum") { const nm = B * mv + gv; set(pv - o.lr * nm, nm, vv); }
          else { const nm = B1 * mv + (1 - B1) * gv, nv = B2 * vv + (1 - B2) * gv * gv; set(pv - o.lr * (nm / c1) / (Math.sqrt(nv / c2) + EPS), nm, nv); }
        };
        if (k === 0) for (let i = 0; i < p.length; i++) for (let j = 0; j < p[i].length; j++) upd(p[i][j], g[i][j], m[i][j], v[i][j], (a, b, c) => { p[i][j] = a; m[i][j] = b; v[i][j] = c; });
        else for (let j = 0; j < p.length; j++) upd(p[j], g[j], m[j], v[j], (a, b, c) => { p[j] = a; m[j] = b; v[j] = c; });
      }
    }
    return { solved, loss, curve, P };
  }
  root.OPT = { run, forward, grads };
})(typeof window !== "undefined" ? window : globalThis);
