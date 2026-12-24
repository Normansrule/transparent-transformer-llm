/*
 * grad.js - automatic differentiation in about 300 lines, and four kinds of sequence model built with it.
 *
 * Each operation computes its result AND records how to send gradients back to its inputs (a "tape"). backward()
 * replays the tape in reverse. This is what PyTorch's autograd does; trainer.js writes every backward pass by hand
 * instead. Big operations (attention, the selective scan) are single "fused" steps with hand-written backward passes,
 * so the tape stays short and fast enough for a browser. tests/js/check_grad.js compares every backward pass with
 * finite differences, and tests/test_species.py runs it.
 *
 * Models (one mixer per block, then a small MLP; pre-norm residual blocks, as in modern language models):
 *   attention          softmax(QK^T/sqrt(d_h) + M) V                        Vaswani et al. (2017)
 *   linear attention   phi(q_t)^T S_t / phi(q_t)^T z_t, S_t = sum phi(k_j) v_j^T   Katharopoulos et al. (2020)
 *   selective SSM      h_t = exp(D_t A) h_{t-1} + D_t B_t u_t,  y_t = C_t h_t + D u_t   Gu and Dao (2023), "Mamba"
 *   hybrid             a selective-SSM block, then an attention block           as in Jamba, Lieber et al. (2024)
 *   gated attention    attention, then each output number times sigmoid(x W_g)   Qiu et al. (2025), as in Qwen3-Next
 *   gated delta rule   S_t = a_t S_{t-1} (I - b_t k_t k_t^T) + b_t v_t k_t^T,  o_t = S_t q_t   Yang, Kautz and Hatamizadeh (2024)
 */
(function (root, factory) {
  const api = factory();
  if (typeof module === "object" && module.exports) module.exports = api; else root.Grad = api;
})(typeof self !== "undefined" ? self : this, function GradFactory() {
  "use strict";
  function rng(seed) {                                           // mulberry32, as in trainer.js
    let a = seed >>> 0;
    const next = () => { a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
    next.normal = () => { let u = 0; while (u === 0) u = next(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * next()); };
    next.int = n => Math.floor(next() * n);
    return next;
  }

  // ------------------------------------------------------------------------------------------ the tape
  let TAPE = null;
  class Tensor {
    constructor(data, shape, back) { this.data = data; this.shape = shape; this.grad = null; this.back = back || null; if (back && TAPE) TAPE.push(this); }
    get size() { return this.data.length; }
    g() { return this.grad || (this.grad = new Float32Array(this.data.length)); }
  }
  const param = (shape, init) => { const n = shape.reduce((a, b) => a * b, 1), d = new Float32Array(n); if (init) for (let i = 0; i < n; i++) d[i] = init(i); return new Tensor(d, shape); };
  function record(fn) { TAPE = []; try { return fn(); } finally { /* keep TAPE until backward */ } }
  function backward(loss) {
    loss.g()[0] = 1;
    for (let i = TAPE.length - 1; i >= 0; i--) { const t = TAPE[i]; if (t.grad) t.back(t.grad); }
    TAPE = null;
  }

  // ------------------------------------------------------------------------------------------ operations
  // x: (N, a) row-major, W: (a, b). y = x W.   dx = dy W^T,  dW = x^T dy
  function matmul(x, W) {
    const [N, a] = x.shape, b = W.shape[1], X = x.data, M = W.data, y = new Float32Array(N * b);
    for (let n = 0; n < N; n++) { const xo = n * a, yo = n * b; for (let p = 0; p < a; p++) { const v = X[xo + p]; if (v === 0) continue; const mo = p * b; for (let j = 0; j < b; j++) y[yo + j] += v * M[mo + j]; } }
    return new Tensor(y, [N, b], dy => {
      const gx = x.g(), gW = W.g();
      for (let n = 0; n < N; n++) { const xo = n * a, yo = n * b; for (let p = 0; p < a; p++) { const mo = p * b, v = X[xo + p]; let s = 0; for (let j = 0; j < b; j++) { s += dy[yo + j] * M[mo + j]; gW[mo + j] += v * dy[yo + j]; } gx[xo + p] += s; } }
    });
  }
  function add(x, y) {                                            // same shape
    const o = new Float32Array(x.size); for (let i = 0; i < o.length; i++) o[i] = x.data[i] + y.data[i];
    return new Tensor(o, x.shape, d => { const a = x.g(), b = y.g(); for (let i = 0; i < d.length; i++) { a[i] += d[i]; b[i] += d[i]; } });
  }
  function mul(x, y) {
    const o = new Float32Array(x.size); for (let i = 0; i < o.length; i++) o[i] = x.data[i] * y.data[i];
    return new Tensor(o, x.shape, d => { const a = x.g(), b = y.g(); for (let i = 0; i < d.length; i++) { a[i] += d[i] * y.data[i]; b[i] += d[i] * x.data[i]; } });
  }
  function silu(x) {                                              // z * sigmoid(z)
    const o = new Float32Array(x.size), s = new Float32Array(x.size);
    for (let i = 0; i < o.length; i++) { s[i] = 1 / (1 + Math.exp(-x.data[i])); o[i] = x.data[i] * s[i]; }
    return new Tensor(o, x.shape, d => { const g = x.g(); for (let i = 0; i < d.length; i++) g[i] += d[i] * s[i] * (1 + x.data[i] * (1 - s[i])); });
  }
  function sigmoid(x) {                                           // 1 / (1 + e^-z), the gate of gated attention
    const o = new Float32Array(x.size);
    for (let i = 0; i < o.length; i++) o[i] = 1 / (1 + Math.exp(-x.data[i]));
    return new Tensor(o, x.shape, d => { const g = x.g(); for (let i = 0; i < d.length; i++) g[i] += d[i] * o[i] * (1 - o[i]); });
  }
  function softplus(x, b) {                                       // log(1 + e^(z + b)), b a bias per column
    const [N, c] = x.shape, o = new Float32Array(x.size), s = new Float32Array(x.size);
    for (let n = 0; n < N; n++) for (let j = 0; j < c; j++) { const i = n * c + j, z = x.data[i] + b.data[j]; o[i] = z > 20 ? z : Math.log1p(Math.exp(z)); s[i] = 1 / (1 + Math.exp(-z)); }
    return new Tensor(o, x.shape, d => { const g = x.g(), gb = b.g(); for (let n = 0; n < N; n++) for (let j = 0; j < c; j++) { const i = n * c + j, v = d[i] * s[i]; g[i] += v; gb[j] += v; } });
  }
  // RMSNorm (Zhang and Sennrich, 2019): y = g * x / sqrt(mean(x^2) + eps)
  function rmsnorm(x, gain, eps = 1e-5) {
    const [N, c] = x.shape, o = new Float32Array(x.size), inv = new Float32Array(N);
    for (let n = 0; n < N; n++) { let s = 0; for (let j = 0; j < c; j++) s += x.data[n * c + j] ** 2; inv[n] = 1 / Math.sqrt(s / c + eps); for (let j = 0; j < c; j++) o[n * c + j] = gain.data[j] * x.data[n * c + j] * inv[n]; }
    return new Tensor(o, x.shape, d => {
      const gx = x.g(), gg = gain.g();
      for (let n = 0; n < N; n++) {
        let dot = 0; for (let j = 0; j < c; j++) { const i = n * c + j; gg[j] += d[i] * x.data[i] * inv[n]; dot += d[i] * gain.data[j] * x.data[i]; }
        const r = inv[n], k = r * r * r * dot / c;
        for (let j = 0; j < c; j++) { const i = n * c + j; gx[i] += d[i] * gain.data[j] * r - x.data[i] * k; }
      }
    });
  }
  // input embedding: key embedding + value embedding (0 = none) + learned position embedding
  function embed(keys, vals, B, T, E, Ev, P) {
    const d = E.shape[1], o = new Float32Array(B * T * d);
    for (let n = 0; n < B * T; n++) { const e = keys[n] * d, f = vals[n] * d, p = (n % T) * d; for (let j = 0; j < d; j++) o[n * d + j] = E.data[e + j] + Ev.data[f + j] + P.data[p + j]; }
    return new Tensor(o, [B * T, d], dy => { const gE = E.g(), gV = Ev.g(), gP = P.g(); for (let n = 0; n < B * T; n++) { const e = keys[n] * d, f = vals[n] * d, p = (n % T) * d; for (let j = 0; j < d; j++) { gE[e + j] += dy[n * d + j]; gV[f + j] += dy[n * d + j]; gP[p + j] += dy[n * d + j]; } } });
  }
  // columns [from, from + w) of x, as a new tensor (to split one projection into q, k, v, ...)
  function cols(x, from, w) {
    const [N, c] = x.shape, o = new Float32Array(N * w);
    for (let n = 0; n < N; n++) for (let j = 0; j < w; j++) o[n * w + j] = x.data[n * c + from + j];
    return new Tensor(o, [N, w], d => { const g = x.g(); for (let n = 0; n < N; n++) for (let j = 0; j < w; j++) g[n * c + from + j] += d[n * w + j]; });
  }

  // Causal attention, fused. q, k, v: (B*T, H*dh). kind "softmax": a = softmax(q.k/sqrt(dh)) over j <= t.
  // kind "linear": a = phi(q).phi(k) / sum_j phi(q).phi(k), phi(z) = elu(z) + 1 > 0 (Katharopoulos et al., 2020). This is
  // the parallel form used for training; at inference it is the recurrence S_t = S_{t-1} + phi(k_t) v_t^T with a fixed state.
  function mix(q, k, v, B, T, H, kind, win = Infinity) {   // win: sliding window, each token sees only the last win tokens
    const D = q.shape[1], dh = D / H, sc = 1 / Math.sqrt(dh), lin = kind === "linear";
    const phi = z => (z > 0 ? z + 1 : Math.exp(z)), dphi = z => (z > 0 ? 1 : Math.exp(z));
    const A = new Float32Array(B * H * T * T), S = lin ? new Float32Array(B * H * T * T) : null, Z = lin ? new Float32Array(B * H * T) : null, o = new Float32Array(B * T * D);
    const Q = q.data, K = k.data, V = v.data;
    for (let b = 0; b < B; b++) for (let h = 0; h < H; h++) for (let t = 0; t < T; t++) {
      const qo = (b * T + t) * D + h * dh, ao = ((b * H + h) * T + t) * T; const j0 = Math.max(0, t - win + 1);
      if (!lin) {
        let m = -Infinity;
        for (let j = j0; j <= t; j++) { const ko = (b * T + j) * D + h * dh; let s = 0; for (let c = 0; c < dh; c++) s += Q[qo + c] * K[ko + c]; A[ao + j] = s * sc; if (A[ao + j] > m) m = A[ao + j]; }
        let z = 0; for (let j = j0; j <= t; j++) { A[ao + j] = Math.exp(A[ao + j] - m); z += A[ao + j]; }
        for (let j = j0; j <= t; j++) A[ao + j] /= z;
      } else {
        let z = 0;
        for (let j = j0; j <= t; j++) { const ko = (b * T + j) * D + h * dh; let s = 0; for (let c = 0; c < dh; c++) s += phi(Q[qo + c]) * phi(K[ko + c]); S[ao + j] = s; z += s; }
        Z[(b * H + h) * T + t] = z;
        for (let j = j0; j <= t; j++) A[ao + j] = S[ao + j] / z;
      }
      for (let j = j0; j <= t; j++) { const a = A[ao + j], vo = (b * T + j) * D + h * dh; for (let c = 0; c < dh; c++) o[qo + c] += a * V[vo + c]; }
    }
    return new Tensor(o, q.shape, dO => {
      const gq = q.g(), gk = k.g(), gv = v.g(), dA = new Float64Array(T);
      for (let b = 0; b < B; b++) for (let h = 0; h < H; h++) for (let t = 0; t < T; t++) {
        const qo = (b * T + t) * D + h * dh, ao = ((b * H + h) * T + t) * T; const j0 = Math.max(0, t - win + 1);
        let dot = 0;
        for (let j = j0; j <= t; j++) { const vo = (b * T + j) * D + h * dh; let s = 0; for (let c = 0; c < dh; c++) { s += dO[qo + c] * V[vo + c]; gv[vo + c] += A[ao + j] * dO[qo + c]; } dA[j] = s; dot += s * A[ao + j]; }
        for (let j = j0; j <= t; j++) {
          const ko = (b * T + j) * D + h * dh;
          if (!lin) { const ds = A[ao + j] * (dA[j] - dot) * sc; for (let c = 0; c < dh; c++) { gq[qo + c] += ds * K[ko + c]; gk[ko + c] += ds * Q[qo + c]; } }
          else { const ds = (dA[j] - dot) / Z[(b * H + h) * T + t]; for (let c = 0; c < dh; c++) { gq[qo + c] += ds * dphi(Q[qo + c]) * phi(K[ko + c]); gk[ko + c] += ds * phi(Q[qo + c]) * dphi(K[ko + c]); } }
        }
      }
    });
  }

  // The selective scan of Mamba (Gu and Dao, 2023, algorithm 2, without the short convolution), fused.
  //   u (B*T, C) inputs, dt (B*T, C) step sizes > 0, Bm and Cm (B*T, N) input-dependent, A (C, N) negative, Dk (C)
  //   h_t[c,n] = exp(dt_t[c] A[c,n]) h_{t-1}[c,n] + dt_t[c] Bm_t[n] u_t[c]        y_t[c] = sum_n Cm_t[n] h_t[c,n] + Dk[c] u_t[c]
  // The state h has C*N numbers whatever the length of the text.
  function scan(u, dt, Bm, Cm, Alog, Dk, B, T) {
    const C = u.shape[1], N = Bm.shape[1], A = new Float32Array(C * N);
    for (let i = 0; i < A.length; i++) A[i] = -Math.exp(Alog.data[i]);
    const h = new Float32Array(B * T * C * N), al = new Float32Array(B * T * C * N), y = new Float32Array(B * T * C);
    for (let b = 0; b < B; b++) for (let t = 0; t < T; t++) {
      const r = b * T + t, ho = r * C * N, po = (r - 1) * C * N;
      for (let c = 0; c < C; c++) {
        const d = dt.data[r * C + c], x = u.data[r * C + c]; let s = Dk.data[c] * x;
        for (let n = 0; n < N; n++) {
          const i = c * N + n, a = Math.exp(d * A[i]);
          al[ho + i] = a; h[ho + i] = (t ? a * h[po + i] : 0) + d * Bm.data[r * N + n] * x; s += Cm.data[r * N + n] * h[ho + i];
        }
        y[r * C + c] = s;
      }
    }
    return new Tensor(y, [B * T, C], dy => {
      const gu = u.g(), gdt = dt.g(), gB = Bm.g(), gC = Cm.g(), gAl = Alog.g(), gD = Dk.g(), dh = new Float32Array(C * N);
      for (let b = 0; b < B; b++) {
        dh.fill(0);
        for (let t = T - 1; t >= 0; t--) {
          const r = b * T + t, ho = r * C * N, po = (r - 1) * C * N, no = (r + 1) * C * N;
          for (let c = 0; c < C; c++) {
            const g = dy[r * C + c], d = dt.data[r * C + c], x = u.data[r * C + c];
            gD[c] += g * x; gu[r * C + c] += g * Dk.data[c];
            for (let n = 0; n < N; n++) {
              const i = c * N + n;
              dh[i] = Cm.data[r * N + n] * g + (t < T - 1 ? al[no + i] * dh[i] : 0);   // through y_t, and through h_{t+1}
              gC[r * N + n] += g * h[ho + i];
              if (t) { const da = dh[i] * h[po + i] * al[ho + i]; gdt[r * C + c] += da * A[i]; gAl[i] += da * d * A[i]; }   // a = exp(dA), A = -exp(Alog)
              const db = dh[i]; gdt[r * C + c] += db * Bm.data[r * N + n] * x; gB[r * N + n] += db * d * x; gu[r * C + c] += db * d * Bm.data[r * N + n];
            }
          }
        }
      }
    });
  }
  // Each head's slice of every row scaled to length 1: y = x / |x|. dy -> (dy - y (y . dy)) / |x|.
  function l2norm(x, H, eps = 1e-6) {
    const [N, D] = x.shape, dh = D / H, y = new Float32Array(N * D), nr = new Float32Array(N * H);
    for (let n = 0; n < N; n++) for (let h = 0; h < H; h++) {
      const o = n * D + h * dh; let s = 0; for (let c = 0; c < dh; c++) s += x.data[o + c] ** 2;
      const r = Math.sqrt(s + eps); nr[n * H + h] = r; for (let c = 0; c < dh; c++) y[o + c] = x.data[o + c] / r;
    }
    return new Tensor(y, x.shape, d => {
      const g = x.g();
      for (let n = 0; n < N; n++) for (let h = 0; h < H; h++) {
        const o = n * D + h * dh; let s = 0; for (let c = 0; c < dh; c++) s += y[o + c] * d[o + c];
        for (let c = 0; c < dh; c++) g[o + c] += (d[o + c] - y[o + c] * s) / nr[n * H + h];
      }
    });
  }

  // The gated delta rule (Yang, Kautz and Hatamizadeh, 2024, "Gated Delta Networks", the layer of Qwen3-Next), fused,
  // without the short convolution. Per head, a fixed d_h x d_h memory S (values by keys):
  //   predicted value  p_t = S_{t-1} k_t          new memory  S_t = a_t S_{t-1} + b_t (v_t - a_t p_t) k_t^T          o_t = S_t q_t
  // which is S_t = a_t S_{t-1} (I - b_t k_t k_t^T) + b_t v_t k_t^T. b_t = sigmoid(beta) in (0, 1) says how much of the
  // error v_t - a_t p_t to write: the old value stored under key k_t is replaced, not added to. a_t = exp(-exp(Alog) sp_t)
  // fades the whole memory (sp_t > 0 from a softplus); sp = null gives a_t = 1, plain DeltaNet (Schlag et al., 2021).
  // q and k come in with length 1 per head.
  function deltaRule(q, k, v, sp, Alog, beta, B, T, H) {
    const D = q.shape[1], dh = D / H, M = dh * dh, Q = q.data, K = k.data, Vd = v.data;
    const S = new Float64Array(B * H * T * M), al = new Float64Array(B * T * H), be = new Float64Array(B * T * H), o = new Float32Array(B * T * D);
    const p = new Float64Array(dh);
    for (let b = 0; b < B; b++) for (let h = 0; h < H; h++) for (let t = 0; t < T; t++) {
      const r = b * T + t, ro = r * D + h * dh, so = ((b * H + h) * T + t) * M, po = so - M, gi = r * H + h;
      const a = sp ? Math.exp(-Math.exp(Alog.data[h]) * sp.data[gi]) : 1, bb = 1 / (1 + Math.exp(-beta.data[gi]));
      al[gi] = a; be[gi] = bb;
      for (let i = 0; i < dh; i++) { let s = 0; if (t) for (let j = 0; j < dh; j++) s += S[po + i * dh + j] * K[ro + j]; p[i] = s; }
      for (let i = 0; i < dh; i++) {
        const w = bb * (Vd[ro + i] - a * p[i]); let y = 0;
        for (let j = 0; j < dh; j++) { const v2 = (t ? a * S[po + i * dh + j] : 0) + w * K[ro + j]; S[so + i * dh + j] = v2; y += v2 * Q[ro + j]; }
        o[ro + i] = y;
      }
    }
    return new Tensor(o, q.shape, dO => {
      const gq = q.g(), gk = k.g(), gv = v.g(), gbeta = beta.g(), gsp = sp ? sp.g() : null, gA = sp ? Alog.g() : null;
      const G = new Float64Array(M), Gk = new Float64Array(dh), u = new Float64Array(dh);
      for (let b = 0; b < B; b++) for (let h = 0; h < H; h++) {
        G.fill(0);
        for (let t = T - 1; t >= 0; t--) {
          const r = b * T + t, ro = r * D + h * dh, so = ((b * H + h) * T + t) * M, po = so - M, gi = r * H + h, a = al[gi], bb = be[gi];
          for (let i = 0; i < dh; i++) for (let j = 0; j < dh; j++) G[i * dh + j] += dO[ro + i] * Q[ro + j];     // through o_t = S_t q_t
          for (let j = 0; j < dh; j++) { let s = 0; for (let i = 0; i < dh; i++) s += S[so + i * dh + j] * dO[ro + i]; gq[ro + j] += s; }
          for (let i = 0; i < dh; i++) {
            let s = 0, pk = 0; for (let j = 0; j < dh; j++) { s += G[i * dh + j] * K[ro + j]; if (t) pk += S[po + i * dh + j] * K[ro + j]; }
            Gk[i] = s; p[i] = pk; u[i] = Vd[ro + i] - a * pk;
          }
          let db = 0, da = 0;
          for (let i = 0; i < dh; i++) { gv[ro + i] += bb * Gk[i]; db += Gk[i] * u[i]; da -= bb * Gk[i] * p[i]; }
          if (t) for (let m = 0; m < M; m++) da += G[m] * S[po + m];
          for (let j = 0; j < dh; j++) {
            let s = 0; for (let i = 0; i < dh; i++) s += bb * G[i * dh + j] * u[i] - (t ? a * bb * S[po + i * dh + j] * Gk[i] : 0);
            gk[ro + j] += s;
          }
          gbeta[gi] += db * bb * (1 - bb);
          if (sp && t) { const dg = da * a, ex = Math.exp(Alog.data[h]); gsp[gi] -= dg * ex; gA[h] -= dg * ex * sp.data[gi]; }
          for (let i = 0; i < dh; i++) for (let j = 0; j < dh; j++) G[i * dh + j] = a * (G[i * dh + j] - bb * Gk[i] * K[ro + j]);   // on to S_{t-1}
        }
      }
    });
  }
  // Cross-entropy over the positions where mask = 1, averaged.
  function crossEntropy(logits, targets, mask) {
    const [N, V] = logits.shape, L = logits.data, p = new Float32Array(N * V); let loss = 0, n = 0;
    for (let i = 0; i < N; i++) {
      if (!mask[i]) continue; n++;
      let m = -Infinity; for (let v = 0; v < V; v++) if (L[i * V + v] > m) m = L[i * V + v];
      let z = 0; for (let v = 0; v < V; v++) { p[i * V + v] = Math.exp(L[i * V + v] - m); z += p[i * V + v]; }
      for (let v = 0; v < V; v++) p[i * V + v] /= z;
      loss -= Math.log(Math.max(p[i * V + targets[i]], 1e-30));
    }
    return new Tensor(Float32Array.of(loss / Math.max(n, 1)), [1], d => {
      const g = logits.g();
      for (let i = 0; i < N; i++) { if (!mask[i]) continue; for (let v = 0; v < V; v++) g[i * V + v] += d[0] * (p[i * V + v] - (v === targets[i] ? 1 : 0)) / n; }
    });
  }

  // ------------------------------------------------------------------------------------------ the four species
  const SPECIES = {
    attention: { name: "Attention (transformer)", blocks: ["attention", "attention"] },
    linear: { name: "Linear attention", blocks: ["linear", "linear"] },
    ssm: { name: "Selective state space (Mamba-style)", blocks: ["ssm", "ssm"] },
    hybrid: { name: "Hybrid: state space, then attention", blocks: ["ssm", "attention"] },
    window: { name: "Sliding-window attention (last 16 tokens)", blocks: ["window", "window"] },
  };
  const WINDOW = 16;
  class Net {
    constructor(kind, o = {}) {
      this.kind = kind; this.cfg = Object.assign({ K: 64, V: 32, T: 64, d: 32, H: 2, N: 8, ff: 64, seed: 1 }, o);
      const { K, V, T, d, H, N, ff } = this.cfg, r = rng(this.cfg.seed), nrm = s => () => r.normal() * s, P = this.p = {};
      P.E = param([K + 1, d], nrm(0.3)); P.Ev = param([V + 1, d], nrm(0.3)); P.P = param([T, d], nrm(0.02)); P.out = param([d, V], nrm(1 / Math.sqrt(d))); P.gf = param([d], () => 1);
      this.blocks = SPECIES[kind].blocks.map((mixer, l) => {
        const b = { mixer, g1: param([d], () => 1), g2: param([d], () => 1), up: param([d, ff], nrm(1 / Math.sqrt(d))), down: param([ff, d], nrm(0.5 / Math.sqrt(ff))) };
        if (mixer === "ssm") Object.assign(b, { in: param([d, 2 * d + d + 2 * N], nrm(1 / Math.sqrt(d))), dtb: param([d], i => Math.log(Math.expm1(Math.exp(Math.log(0.001) + r() * Math.log(100))))),   // step size log-uniform in [0.001, 0.1], as in Mamba
          Alog: param([d, N], i => Math.log(1 + (i % N))), D: param([d], () => 1), o: param([d, d], nrm(0.5 / Math.sqrt(d))) });
        else if (mixer === "gdn" || mixer === "delta") Object.assign(b, { in: param([d, 4 * d + (mixer === "gdn" ? 2 : 1) * H], nrm(1 / Math.sqrt(d))), o: param([d, d], nrm(0.5 / Math.sqrt(d))) },
          mixer === "gdn" ? { dtb: param([H], () => Math.log(Math.expm1(Math.exp(Math.log(0.001) + r() * Math.log(100))))), Alog: param([H], () => Math.log(1 + 15 * r())) } : {});   // as in Gated DeltaNet: step log-uniform in [0.001, 0.1], A uniform in [1, 16]
        else Object.assign(b, { qkv: param([d, (mixer === "gattn" ? 4 : 3) * d], nrm(1 / Math.sqrt(d))), o: param([d, d], nrm(0.5 / Math.sqrt(d))) });   // gattn: q, k, v and a gate
        return b;
      });
      this.params = [P.E, P.Ev, P.P, P.out, P.gf].concat(...this.blocks.map(b => Object.keys(b).filter(k => k !== "mixer").map(k => b[k])));
      this.params.forEach(t => (t.isParam = true));
    }
    get nParams() { return this.params.reduce((s, t) => s + t.size, 0); }
    // numbers the model carries forward per block while it generates, after reading T tokens
    state(T) { const { d, H, N } = this.cfg, dh = d / H; return SPECIES[this.kind].blocks.map(m => m === "attention" || m === "gattn" ? 2 * T * d : m === "window" ? 2 * Math.min(T, WINDOW) * d : m === "linear" ? H * (dh * dh + dh) : m === "gdn" || m === "delta" ? H * dh * dh : d * N); }
    forward(keys, vals, B, T) {
      const { d, H, N } = this.cfg; let x = embed(keys, vals, B, T, this.p.E, this.p.Ev, this.p.P);
      for (const b of this.blocks) {
        const hn = rmsnorm(x, b.g1);
        let m;
        if (b.mixer === "ssm") {
          const z = matmul(hn, b.in), u = silu(cols(z, 0, d)), gate = silu(cols(z, d, d)), dt = softplus(cols(z, 2 * d, d), b.dtb);
          const y = scan(u, dt, cols(z, 3 * d, N), cols(z, 3 * d + N, N), b.Alog, b.D, B, T);
          m = matmul(mul(y, gate), b.o);
        } else if (b.mixer === "gdn" || b.mixer === "delta") {
          const z = matmul(hn, b.in), gd = b.mixer === "gdn", gate = silu(cols(z, 3 * d, d));
          const y = deltaRule(l2norm(cols(z, 0, d), H), l2norm(cols(z, d, d), H), cols(z, 2 * d, d), gd ? softplus(cols(z, 4 * d, H), b.dtb) : null, gd ? b.Alog : null, cols(z, gd ? 4 * d + H : 4 * d, H), B, T, H);
          m = matmul(mul(y, gate), b.o);
        } else {
          const z = matmul(hn, b.qkv);
          const y = mix(cols(z, 0, d), cols(z, d, d), cols(z, 2 * d, d), B, T, H, b.mixer === "linear" ? "linear" : "softmax", b.mixer === "window" ? WINDOW : Infinity);
          // gated attention (Qiu et al., 2025; Qwen3-Next): each head's output, number by number, times sigmoid(x W_g) before the output map
          m = matmul(b.mixer === "gattn" ? mul(y, sigmoid(cols(z, 3 * d, d))) : y, b.o);
        }
        x = add(x, m);
        x = add(x, matmul(silu(matmul(rmsnorm(x, b.g2), b.up)), b.down));
      }
      return matmul(rmsnorm(x, this.p.gf), this.p.out);
    }
  }
  class Adam {                                                    // AdamW (Loshchilov and Hutter, 2019)
    constructor(params, lr = 3e-3, b1 = 0.9, b2 = 0.98, wd = 0.0) { this.ps = params; this.lr = lr; this.b1 = b1; this.b2 = b2; this.wd = wd; this.t = 0; this.m = params.map(p => new Float32Array(p.size)); this.v = params.map(p => new Float32Array(p.size)); }
    step(lr = this.lr) {
      this.t++; const c1 = 1 - this.b1 ** this.t, c2 = 1 - this.b2 ** this.t;
      let n2 = 0; for (const p of this.ps) if (p.grad) for (const g of p.grad) n2 += g * g;
      const clip = Math.min(1, 1 / (Math.sqrt(n2) + 1e-12));      // clip the gradient norm at 1
      this.ps.forEach((p, k) => {
        if (!p.grad) return; const m = this.m[k], v = this.v[k];
        for (let i = 0; i < p.size; i++) { const g = p.grad[i] * clip; m[i] = this.b1 * m[i] + (1 - this.b1) * g; v[i] = this.b2 * v[i] + (1 - this.b2) * g * g; p.data[i] -= lr * (m[i] / c1 / (Math.sqrt(v[i] / c2) + 1e-8) + this.wd * p.data[i]); }
        p.grad = null;
      });
      return Math.sqrt(n2);
    }
  }

  // ------------------------------------------------------------------------------------------ the task: multi-query associative recall
  // (after Arora et al., 2023, "Zoology"): first `pairs` positions each hold a key and its value (the two embeddings are
  // added), then `queries` positions hold a key alone; the model must name that key's value. An agent does this whenever
  // it reads a tool result or a document and must give back an exact detail from it.
  // Keys are 1..K, values 1..V (0 means "no value here"); the targets are value indices 0..V-1.
  function recallBatch(r, B, pairs, queries, K = 64, V = 32) {
    if (pairs > K) throw new Error(`${pairs} pairs need at least ${pairs} different keys`);
    const T = pairs + queries, keys = new Int32Array(B * T), vals = new Int32Array(B * T), tgt = new Int32Array(B * T), mask = new Uint8Array(B * T);
    for (let b = 0; b < B; b++) {
      const ks = []; while (ks.length < pairs) { const k = 1 + r.int(K); if (!ks.includes(k)) ks.push(k); }
      const vs = ks.map(() => 1 + r.int(V)), o = b * T;
      ks.forEach((k, i) => { keys[o + i] = k; vals[o + i] = vs[i]; });
      for (let q = 0; q < queries; q++) { const i = r.int(pairs), at = o + pairs + q; keys[at] = ks[i]; tgt[at] = vs[i] - 1; mask[at] = 1; }
    }
    return { keys, vals, tgt, mask, T };
  }
  function trainStep(net, opt, r, B, pairs, queries, lr) {
    const { keys, vals, tgt, mask, T } = recallBatch(r, B, pairs, queries, net.cfg.K, net.cfg.V);
    const loss = record(() => crossEntropy(net.forward(keys, vals, B, T), tgt, mask));
    backward(loss);
    return { loss: loss.data[0], gnorm: opt.step(lr) };
  }
  function accuracy(net, r, B, pairs, queries) {
    const { keys, vals, tgt, mask, T } = recallBatch(r, B, pairs, queries, net.cfg.K, net.cfg.V);
    TAPE = null; const lg = net.forward(keys, vals, B, T), V = net.cfg.V; let right = 0, n = 0;
    for (let i = 0; i < B * T; i++) { if (!mask[i]) continue; n++; let best = 0; for (let v = 1; v < V; v++) if (lg.data[i * V + v] > lg.data[i * V + best]) best = v; right += best === tgt[i]; }
    return right / n;
  }

  return { rng, Tensor, param, record, backward, matmul, add, mul, silu, sigmoid, softplus, rmsnorm, embed, cols, mix, scan, l2norm, deltaRule, crossEntropy,
           SPECIES, WINDOW, Net, Adam, recallBatch, trainStep, accuracy, source: "(" + GradFactory.toString() + ")()" };
});
