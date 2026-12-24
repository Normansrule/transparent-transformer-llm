/* Latent attention on the lesson model (window.LATENT). Multi-head latent attention (DeepSeek-V2) stores one short
   latent vector per token instead of its keys and values, and rebuilds them with up-projections. Here the lesson
   model's own key and value weights are split the same way after training, by a singular value decomposition:
   W_KV (d × 2d) ≈ A (d × r) · B (r × 2d). The cache then holds c = x·A, r numbers per token per block, and
   K, V = c·B (+ their biases). With r = d the split is exact. The page build and the browser both use this file. */
(function (root) {
  "use strict";
  // eigenvalues and eigenvectors of a symmetric n × n matrix (row-major Float64Array), by cyclic Jacobi rotations
  function eigSym(S, n) {
    const a = Float64Array.from(S), v = new Float64Array(n * n);
    for (let i = 0; i < n; i++) v[i * n + i] = 1;
    for (let sweep = 0; sweep < 60; sweep++) {
      let off = 0;
      for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) off += a[p * n + q] ** 2;
      if (off < 1e-22) break;
      for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) {
        const apq = a[p * n + q]; if (Math.abs(apq) < 1e-300) continue;
        const th = (a[q * n + q] - a[p * n + p]) / (2 * apq), t = Math.sign(th || 1) / (Math.abs(th) + Math.sqrt(th * th + 1)), c = 1 / Math.sqrt(t * t + 1), s = t * c;
        for (let k = 0; k < n; k++) { const akp = a[k * n + p], akq = a[k * n + q]; a[k * n + p] = c * akp - s * akq; a[k * n + q] = s * akp + c * akq; }
        for (let k = 0; k < n; k++) { const apk = a[p * n + k], aqk = a[q * n + k]; a[p * n + k] = c * apk - s * aqk; a[q * n + k] = s * apk + c * aqk; }
        for (let k = 0; k < n; k++) { const vkp = v[k * n + p], vkq = v[k * n + q]; v[k * n + p] = c * vkp - s * vkq; v[k * n + q] = s * vkp + c * vkq; }
      }
    }
    const order = Array.from({ length: n }, (_, i) => i).sort((i, j) => a[j * n + j] - a[i * n + i]);
    return { values: order.map(i => a[i * n + i]), vectors: order.map(i => Float64Array.from({ length: n }, (_, k) => v[k * n + i])) };
  }
  // the key and value columns of one block's qkv weight (d × 3d, row-major) as a d × 2d matrix
  function kvOf(W, d) { const M = new Float64Array(d * 2 * d); for (let i = 0; i < d; i++) for (let j = 0; j < 2 * d; j++) M[i * 2 * d + j] = W[i * 3 * d + d + j]; return M; }
  // singular values and left singular vectors of M (d × m): eigen of M·Mᵀ
  function svd(M, d, m) {
    const S = new Float64Array(d * d);
    for (let i = 0; i < d; i++) for (let j = i; j < d; j++) { let s = 0; for (let k = 0; k < m; k++) s += M[i * m + k] * M[j * m + k]; S[i * d + j] = S[j * d + i] = s; }
    const e = eigSym(S, d);
    return { sigma: e.values.map(v => Math.sqrt(Math.max(0, v))), U: e.vectors };
  }
  // A = U_r (d × r) and B = U_rᵀ·M (r × 2d): the latent split of rank r. A·B is M projected on its top r directions.
  function split(M, d, m, U, r) {
    const A = new Float64Array(d * r), B = new Float64Array(r * m);
    for (let i = 0; i < d; i++) for (let k = 0; k < r; k++) A[i * r + k] = U[k][i];
    for (let k = 0; k < r; k++) for (let j = 0; j < m; j++) { let s = 0; for (let i = 0; i < d; i++) s += U[k][i] * M[i * m + j]; B[k * m + j] = s; }
    return { A, B };
  }
  // per block: the decomposition, computed once per weights object
  function analyse(w, cfg) {
    const d = cfg.d_model, out = [];
    for (let l = 0; l < cfg.n_layers; l++) { const M = kvOf(w[`block${l}.attn.qkv.W`], d), s = svd(M, d, 2 * d); out.push({ M, ...s }); }
    return out;
  }
  // a copy of the weights whose key and value columns are A·B of rank r (the rest shared, unchanged)
  function withRank(w, cfg, an, r) {
    const d = cfg.d_model, nw = Object.assign({}, w);
    for (let l = 0; l < cfg.n_layers; l++) {
      const { A, B } = split(an[l].M, d, 2 * d, an[l].U, r), W = Float64Array.from(w[`block${l}.attn.qkv.W`]);
      for (let i = 0; i < d; i++) for (let j = 0; j < 2 * d; j++) { let s = 0; for (let k = 0; k < r; k++) s += A[i * r + k] * B[k * 2 * d + j]; W[i * 3 * d + d + j] = s; }
      nw[`block${l}.attn.qkv.W`] = W;
    }
    return nw;
  }
  // numbers stored per token: full keys and values, or the latent
  const cachePerToken = (cfg, r) => (r == null ? 2 * cfg.d_model : r) * cfg.n_layers;
  // share of M's squared size kept by its top r directions
  const kept = (sigma, r) => sigma.slice(0, r).reduce((a, s) => a + s * s, 0) / sigma.reduce((a, s) => a + s * s, 0);
  root.LATENT = { eigSym, kvOf, svd, split, analyse, withRank, cachePerToken, kept };
})(typeof window !== "undefined" ? window : globalThis);
