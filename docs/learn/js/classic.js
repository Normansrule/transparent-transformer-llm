/* Track B, classic machine learning: the methods of tools/make_classic.py, step for step, so each lesson recomputes
   its numbers in the browser. tests/js/check_classic.js runs these and tests/test_track_b_lessons.py compares them with
   artifacts/classic_ml.json. */
(function (root) {
  "use strict";
  const mean = a => a.reduce((s, v) => s + v, 0) / a.length;

  // B1: slope and intercept that minimise the mean squared error
  function leastSquares(x, y) {
    const xm = mean(x), ym = mean(y); let sxy = 0, sxx = 0;
    for (let i = 0; i < x.length; i++) { sxy += (x[i] - xm) * (y[i] - ym); sxx += (x[i] - xm) ** 2; }
    const w = sxy / sxx; return { w, b: ym - w * xm, sxy, sxx, xm, ym };
  }
  const mse = (w, b, x, y) => mean(x.map((v, i) => (w * v + b - y[i]) ** 2));

  // B3: gradient descent on the mean squared error from (0, 0); stops within tol of target, or when it blows up
  function descend(x, y, lr, o = {}) {
    const steps = o.steps ?? 100000, tol = o.tol ?? 1e-6, keep = o.keep ?? 200, n = x.length;
    let w = 0, b = 0; const path = [[w, b]];
    for (let t = 1; t <= steps; t++) {
      let gw = 0, gb = 0;
      for (let i = 0; i < n; i++) { const r = w * x[i] + b - y[i]; gw += r * x[i]; gb += r; }
      w -= lr * 2 * gw / n; b -= lr * 2 * gb / n;
      if (t <= keep) path.push([w, b]);
      if (!isFinite(w) || Math.abs(w) > 1e6) return { steps: null, path, diverged: true };
      if (o.target && Math.hypot(w - o.target[0], b - o.target[1]) < tol) return { steps: t, path };
    }
    return { steps: null, path };
  }
  function bowl(x) {
    const a = 2 * mean(x.map(v => v * v)), c = 2 * mean(x), d = 2, tr = a + d, det = a * d - c * c, s = Math.sqrt(tr * tr / 4 - det);
    return { H: [[a, c], [c, d]], lam: [tr / 2 - s, tr / 2 + s] };
  }

  // B2: Rosenblatt's rule, in order, until an epoch has no mistakes
  function perceptron(X, y, eta = 1, epochs = 100) {
    let w = X[0].map(() => 0), b = 0; const log = [];
    for (let ep = 0; ep < epochs; ep++) {
      let errs = 0;
      for (let i = 0; i < X.length; i++) {
        const z = w.reduce((s, wi, k) => s + wi * X[i][k], 0) + b, e = y[i] - (z >= 0 ? 1 : 0);
        if (e) { w = w.map((wi, k) => wi + eta * e * X[i][k]); b += eta * e; errs++; log.push({ epoch: ep, i, e, w: w.slice(), b }); }
      }
      if (!errs) return { w, b, log, epochs: ep + 1 };
    }
    return { w, b, log, epochs: null };
  }
  function novikoff(X, y, w, b) {
    const u = [...w, b], nu = Math.hypot(...u); let gamma = Infinity, R = 0;
    X.forEach((x, i) => { const xa = [...x, 1], m = (2 * y[i] - 1) * xa.reduce((s, v, k) => s + v * u[k], 0) / nu; gamma = Math.min(gamma, m); R = Math.max(R, Math.hypot(...xa)); });
    return { gamma, R, bound: (R / gamma) ** 2 };
  }

  // B4: least-squares polynomial of degree d by Householder QR, then back substitution
  function polyfit(x, y, d) {
    const m = x.length, n = d + 1, A = x.map(v => Array.from({ length: n }, (_, j) => v ** j)), q = y.slice();
    for (let k = 0; k < n; k++) {
      let nrm = 0; for (let i = k; i < m; i++) nrm += A[i][k] ** 2; nrm = Math.sqrt(nrm);
      if (nrm === 0) continue;
      const alpha = A[k][k] > 0 ? -nrm : nrm, v = new Array(m).fill(0);
      v[k] = A[k][k] - alpha; for (let i = k + 1; i < m; i++) v[i] = A[i][k];
      let vv = 0; for (let i = k; i < m; i++) vv += v[i] * v[i];
      if (vv === 0) continue;
      for (let j = k; j < n; j++) { let s = 0; for (let i = k; i < m; i++) s += v[i] * A[i][j]; s *= 2 / vv; for (let i = k; i < m; i++) A[i][j] -= s * v[i]; }
      let s = 0; for (let i = k; i < m; i++) s += v[i] * q[i]; s *= 2 / vv; for (let i = k; i < m; i++) q[i] -= s * v[i];
    }
    const c = new Array(n).fill(0);
    for (let k = n - 1; k >= 0; k--) { let s = q[k]; for (let j = k + 1; j < n; j++) s -= A[k][j] * c[j]; c[k] = s / A[k][k]; }
    return c;
  }
  const polyval = (c, x) => c.reduceRight((s, ck) => s * x + ck, 0);

  root.CL = { mean, leastSquares, mse, descend, bowl, perceptron, novikoff, polyfit, polyval };
})(typeof window !== "undefined" ? window : globalThis);
