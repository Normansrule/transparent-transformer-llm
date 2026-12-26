/* centurion.js - Centurion, a decoder-only transformer with every idea of the Centurion-100 design, small enough to
   train on one core and to read number by number. window.CENT. Built on grad.js (window.Grad / require), whose tape
   records each operation and its backward pass; the operations below add what Centurion needs, each with a hand-written
   backward that tests/js/check_centurion.js compares with finite differences.

   One block (pre-norm, root mean square normalisation, RMSNorm, Zhang and Sennrich 2019):
     h_mid = h + Mixer(RMSNorm(h))          mixer: sliding-window or global attention with QK-Norm, rotary positions
                                            (RoPE, Su et al. 2021), grouped-query heads (GQA, Ainslie et al. 2023) and an
                                            output gate (Qiu et al. 2025), or a gated delta rule layer (Yang et al. 2024)
     h_out = h_mid + FFN(RMSNorm(h_mid))    FFN: SwiGLU (Shazeer 2020) in the first layers, then a mixture of experts:
                                            sigmoid router, top-k routed experts plus one shared expert, router bias
                                            balancing without an auxiliary loss (DeepSeek-AI 2024, DeepSeek-V3)
   Around the stack: memory registers (Darcet et al. 2023), taps that read the stream at the end of each stage (deep
   supervision, Lee et al. 2015; early exit), draft-and-correct injections, a loop block with a halting head (after
   Graves 2016 and universal transformers, Dehghani et al. 2018), a verifier tap, multi-token prediction heads
   (Gloeckle et al. 2024; DeepSeek-V3), z-losses (Zoph et al. 2022, ST-MoE), Muon for matrices (Jordan et al. 2024). */
(function (root) {
  "use strict";
  const G = root.Grad;                                             // grad.js, loaded first (in Node: tools/cent_load.js)
  const { Tensor, param, matmul, add, mul, silu, sigmoid, rmsnorm, cols, l2norm, deltaRule, softplus } = G;
  const leaf = (data, shape) => new Tensor(data, shape);            // a constant: no backward, no gradient kept

  // ------------------------------------------------------------------------------------------ extra operations
  // the same numbers seen with another shape (rows of heads): (N, H*dh) is (N*H, dh) in row-major order
  function reshape(x, shape) { return new Tensor(x.data, shape, d => { const g = x.g(); for (let i = 0; i < d.length; i++) g[i] += d[i]; }); }
  function scale(x, s) {
    const o = new Float32Array(x.size); for (let i = 0; i < o.length; i++) o[i] = x.data[i] * s;
    return new Tensor(o, x.shape, d => { const g = x.g(); for (let i = 0; i < d.length; i++) g[i] += d[i] * s; });
  }
  // x + one row vector b added to every row (biases, the loop's pass embedding)
  function addRow(x, b) {
    const [N, c] = x.shape, o = new Float32Array(x.size);
    for (let n = 0; n < N; n++) for (let j = 0; j < c; j++) o[n * c + j] = x.data[n * c + j] + b.data[j];
    return new Tensor(o, x.shape, d => { const g = x.g(), gb = b.g(); for (let n = 0; n < N; n++) for (let j = 0; j < c; j++) { g[n * c + j] += d[n * c + j]; gb[j] += d[n * c + j]; } });
  }
  // x times one learned scalar s (a 1-number tensor), each row
  function scaleBy(x, s) {
    const o = new Float32Array(x.size), v = s.data[0]; for (let i = 0; i < o.length; i++) o[i] = x.data[i] * v;
    return new Tensor(o, x.shape, d => { const g = x.g(), gs = s.g(); let t = 0; for (let i = 0; i < d.length; i++) { g[i] += d[i] * v; t += d[i] * x.data[i]; } gs[0] += t; });
  }
  function concat(a, b) {                                          // [a | b] side by side
    const [N, p] = a.shape, q = b.shape[1], o = new Float32Array(N * (p + q));
    for (let n = 0; n < N; n++) { for (let j = 0; j < p; j++) o[n * (p + q) + j] = a.data[n * p + j]; for (let j = 0; j < q; j++) o[n * (p + q) + p + j] = b.data[n * q + j]; }
    return new Tensor(o, [N, p + q], d => { const ga = a.g(), gb = b.g(); for (let n = 0; n < N; n++) { for (let j = 0; j < p; j++) ga[n * p + j] += d[n * (p + q) + j]; for (let j = 0; j < q; j++) gb[n * q + j] += d[n * (p + q) + p + j]; } });
  }
  // the memory registers: R learned rows in front of each sequence of T token rows
  function withRegisters(x, Rg, B, T) {
    const d = x.shape[1], R = Rg.shape[0], S = R + T, o = new Float32Array(B * S * d);
    for (let b = 0; b < B; b++) { o.set(Rg.data, b * S * d); o.set(x.data.subarray(b * T * d, (b + 1) * T * d), (b * S + R) * d); }
    return new Tensor(o, [B * S, d], dy => {
      const gx = x.g(), gr = Rg.g();
      for (let b = 0; b < B; b++) { for (let i = 0; i < R * d; i++) gr[i] += dy[b * S * d + i]; for (let i = 0; i < T * d; i++) gx[b * T * d + i] += dy[(b * S + R) * d + i]; }
    });
  }
  function dropRegisters(x, B, T, R) {
    const d = x.shape[1], S = R + T, o = new Float32Array(B * T * d);
    for (let b = 0; b < B; b++) o.set(x.data.subarray((b * S + R) * d, (b * S + S) * d), b * T * d);
    return new Tensor(o, [B * T, d], dy => { const g = x.g(); for (let b = 0; b < B; b++) for (let i = 0; i < T * d; i++) g[(b * S + R) * d + i] += dy[b * T * d + i]; });
  }
  // rotary position embedding: in each head, pair (2i, 2i+1) of row at position p turns by p * base^(-2i/dh)
  function rope(x, H, S, base) {
    const [N, D] = x.shape, dh = D / H, o = new Float32Array(x.size), half = dh / 2, cs = new Float32Array(S * half), sn = new Float32Array(S * half);
    for (let p = 0; p < S; p++) for (let i = 0; i < half; i++) { const a = p * Math.pow(base, -2 * i / dh); cs[p * half + i] = Math.cos(a); sn[p * half + i] = Math.sin(a); }
    for (let n = 0; n < N; n++) { const p = n % S; for (let h = 0; h < H; h++) for (let i = 0; i < half; i++) {
      const j = n * D + h * dh + 2 * i, c = cs[p * half + i], s = sn[p * half + i], a = x.data[j], b = x.data[j + 1];
      o[j] = a * c - b * s; o[j + 1] = a * s + b * c;
    } }
    return new Tensor(o, x.shape, d => { const g = x.g(); for (let n = 0; n < N; n++) { const p = n % S; for (let h = 0; h < H; h++) for (let i = 0; i < half; i++) {
      const j = n * D + h * dh + 2 * i, c = cs[p * half + i], s = sn[p * half + i];
      g[j] += d[j] * c + d[j + 1] * s; g[j + 1] += -d[j] * s + d[j + 1] * c;
    } } });
  }
  // Causal softmax attention with grouped-query heads: Hq query heads share Hkv key/value heads (Hq/Hkv each).
  // Row i of a sequence sees rows j <= i inside the window (i - win < j) and, always, the R register rows.
  function attend(q, k, v, B, S, Hq, Hkv, win, R) {
    const dh = q.shape[1] / Hq, Dq = Hq * dh, Dk = Hkv * dh, grp = Hq / Hkv, sc = 1 / Math.sqrt(dh);
    const A = new Float32Array(B * Hq * S * S), o = new Float32Array(B * S * Dq), Q = q.data, K = k.data, V = v.data;
    const lo = i => Math.max(0, i - win + 1), seen = (i, j) => j <= i && (j >= lo(i) || j < R);
    for (let b = 0; b < B; b++) for (let h = 0; h < Hq; h++) { const kh = Math.floor(h / grp); for (let i = 0; i < S; i++) {
      const qo = (b * S + i) * Dq + h * dh, ao = ((b * Hq + h) * S + i) * S; let m = -Infinity;
      for (let j = 0; j <= i; j++) { if (!seen(i, j)) continue; const ko = (b * S + j) * Dk + kh * dh; let s = 0; for (let c = 0; c < dh; c++) s += Q[qo + c] * K[ko + c]; A[ao + j] = s * sc; if (A[ao + j] > m) m = A[ao + j]; }
      let z = 0; for (let j = 0; j <= i; j++) { if (!seen(i, j)) continue; A[ao + j] = Math.exp(A[ao + j] - m); z += A[ao + j]; }
      for (let j = 0; j <= i; j++) { if (!seen(i, j)) continue; const a = (A[ao + j] /= z), vo = (b * S + j) * Dk + kh * dh; for (let c = 0; c < dh; c++) o[qo + c] += a * V[vo + c]; }
    } }
    const out = new Tensor(o, [B * S, Dq], dO => {
      const gq = q.g(), gk = k.g(), gv = v.g(), dA = new Float64Array(S);
      for (let b = 0; b < B; b++) for (let h = 0; h < Hq; h++) { const kh = Math.floor(h / grp); for (let i = 0; i < S; i++) {
        const qo = (b * S + i) * Dq + h * dh, ao = ((b * Hq + h) * S + i) * S; let dot = 0;
        for (let j = 0; j <= i; j++) { if (!seen(i, j)) continue; const vo = (b * S + j) * Dk + kh * dh; let s = 0; for (let c = 0; c < dh; c++) { s += dO[qo + c] * V[vo + c]; gv[vo + c] += A[ao + j] * dO[qo + c]; } dA[j] = s; dot += s * A[ao + j]; }
        for (let j = 0; j <= i; j++) { if (!seen(i, j)) continue; const ko = (b * S + j) * Dk + kh * dh, ds = A[ao + j] * (dA[j] - dot) * sc; for (let c = 0; c < dh; c++) { gq[qo + c] += ds * K[ko + c]; gk[ko + c] += ds * Q[qo + c]; } }
      } }
    });
    out.att = A; return out;
  }
  // Mixture of experts, fused. xn (N, d) normalised rows, r (N, E) router logits (a tensor, so a z-loss can use it too).
  // s = sigmoid(r); each row picks the topk experts by s + bias (the bias only chooses, it never weights); weights
  // g = s / (sum of the chosen s). y = sum_chosen g_e SwiGLU_e(xn) + SwiGLU_shared(xn), SwiGLU(x) = (silu(x W1) * x W3) W2.
  function moe(xn, r, ex, sh, bias, topk, keep) {
    const [N, d] = xn.shape, E = r.shape[1], X = xn.data, S = new Float32Array(N * E), sel = new Int32Array(N * topk), gw = new Float32Array(N * topk);
    const y = new Float32Array(N * d), store = [];
    for (let n = 0; n < N; n++) {
      for (let e = 0; e < E; e++) S[n * E + e] = 1 / (1 + Math.exp(-r.data[n * E + e]));
      const order = Array.from({ length: E }, (_, e) => e).sort((a, b) => (S[n * E + b] + bias[b]) - (S[n * E + a] + bias[a]) || a - b);
      let z = 0; for (let k = 0; k < topk; k++) { sel[n * topk + k] = order[k]; z += S[n * E + order[k]]; }
      for (let k = 0; k < topk; k++) gw[n * topk + k] = S[n * E + sel[n * topk + k]] / z;
    }
    const run = (P, rows, w) => {                                    // one SwiGLU expert on some rows; w: weight per row
      const h = P.W1.shape[1], M = rows.length, a = new Float32Array(M * h), b = new Float32Array(M * h), u = new Float32Array(M * h), out = new Float32Array(M * d);
      for (let m = 0; m < M; m++) { const xo = rows[m] * d; for (let p = 0; p < d; p++) { const xv = X[xo + p]; if (xv === 0) continue; for (let j = 0; j < h; j++) { a[m * h + j] += xv * P.W1.data[p * h + j]; b[m * h + j] += xv * P.W3.data[p * h + j]; } } }
      for (let i = 0; i < M * h; i++) { const sg = 1 / (1 + Math.exp(-a[i])); u[i] = a[i] * sg * b[i]; }
      for (let m = 0; m < M; m++) for (let j = 0; j < h; j++) { const uv = u[m * h + j]; if (uv === 0) continue; for (let c = 0; c < d; c++) out[m * d + c] += uv * P.W2.data[j * d + c]; }
      for (let m = 0; m < M; m++) { const yo = rows[m] * d; for (let c = 0; c < d; c++) y[yo + c] += w[m] * out[m * d + c]; }
      return { P, rows, w, a, b, u, out, h };
    };
    const all = Array.from({ length: N }, (_, n) => n);
    if (sh) store.push(run(sh, all, new Float32Array(N).fill(1)));
    for (let e = 0; e < E; e++) {
      const rows = [], w = [], slot = [];
      for (let n = 0; n < N; n++) for (let k = 0; k < topk; k++) if (sel[n * topk + k] === e) { rows.push(n); w.push(gw[n * topk + k]); slot.push(n * topk + k); }
      if (rows.length) { const st = run(ex[e], rows, Float32Array.from(w)); st.e = e; st.slot = slot; store.push(st); }
    }
    const out = new Tensor(y, [N, d], dy => {
      const gx = xn.g(), gr = r.g(), dg = new Float32Array(N * topk);
      for (const st of store) {
        const { P, rows, w, a, b, u, h } = st, M = rows.length, gW1 = P.W1.g(), gW2 = P.W2.g(), gW3 = P.W3.g(), du = new Float32Array(M * h);
        for (let m = 0; m < M; m++) {
          const yo = rows[m] * d;
          if (st.slot) { let s = 0; for (let c = 0; c < d; c++) s += dy[yo + c] * st.out[m * d + c]; dg[st.slot[m]] = s; }
          for (let j = 0; j < h; j++) { let s = 0; const uv = u[m * h + j]; for (let c = 0; c < d; c++) { const dv = dy[yo + c] * w[m]; s += dv * P.W2.data[j * d + c]; gW2[j * d + c] += uv * dv; } du[m * h + j] = s; }
        }
        for (let m = 0; m < M; m++) { const xo = rows[m] * d; for (let j = 0; j < h; j++) {
          const i = m * h + j, sg = 1 / (1 + Math.exp(-a[i])), si = a[i] * sg, da = du[i] * b[i] * sg * (1 + a[i] * (1 - sg)), db = du[i] * si;
          for (let p = 0; p < d; p++) { gx[xo + p] += da * P.W1.data[p * h + j] + db * P.W3.data[p * h + j]; gW1[p * h + j] += X[xo + p] * da; gW3[p * h + j] += X[xo + p] * db; }
        } }
      }
      for (let n = 0; n < N; n++) {                                  // through g = s / z, then s = sigmoid(r)
        let z = 0, dot = 0; for (let k = 0; k < topk; k++) { z += S[n * E + sel[n * topk + k]]; dot += gw[n * topk + k] * dg[n * topk + k]; }
        for (let k = 0; k < topk; k++) { const e = sel[n * topk + k], s = S[n * E + e]; gr[n * E + e] += (dg[n * topk + k] - dot) / z * s * (1 - s); }
      }
    });
    out.route = { S, sel, gw, topk, E };
    if (keep) out.experts = store.map(st => ({ e: st.e ?? -1, rows: st.rows, a: st.a, h: st.h }));   // z = x W1 of each expert, for the map
    return out;
  }
  // z-loss: w * mean over rows of (log sum exp of the row)^2 (Zoph et al. 2022). Keeps logits from drifting large.
  function zloss(x, w, mask) {
    const [N, c] = x.shape, p = new Float32Array(N * c), lse = new Float32Array(N); let tot = 0, n = 0;
    for (let i = 0; i < N; i++) { if (mask && !mask[i]) continue; n++; let m = -Infinity; for (let j = 0; j < c; j++) m = Math.max(m, x.data[i * c + j]); let z = 0; for (let j = 0; j < c; j++) { p[i * c + j] = Math.exp(x.data[i * c + j] - m); z += p[i * c + j]; } for (let j = 0; j < c; j++) p[i * c + j] /= z; lse[i] = m + Math.log(z); tot += lse[i] * lse[i]; }
    return new Tensor(Float32Array.of(w * tot / Math.max(n, 1)), [1], d => { const g = x.g(); for (let i = 0; i < N; i++) { if (mask && !mask[i]) continue; const f = d[0] * w * 2 * lse[i] / n; for (let j = 0; j < c; j++) g[i * c + j] += f * p[i * c + j]; } });
  }
  // binary cross-entropy on logits z (N, 1) against targets in {0, 1}, mean over rows where mask = 1
  function bce(z, t, mask) {
    const N = z.shape[0], s = new Float32Array(N); let tot = 0, n = 0;
    for (let i = 0; i < N; i++) { if (mask && !mask[i]) continue; n++; const v = z.data[i]; s[i] = 1 / (1 + Math.exp(-v)); tot += Math.max(v, 0) - v * t[i] + Math.log1p(Math.exp(-Math.abs(v))); }
    return new Tensor(Float32Array.of(tot / Math.max(n, 1)), [1], d => { const g = z.g(); for (let i = 0; i < N; i++) { if (mask && !mask[i]) continue; g[i] += d[0] * (s[i] - t[i]) / n; } });
  }
  // cross-entropy of logits against a teacher's probabilities (soft targets), mean over rows; tau scales the student
  // logits (the teacher's probabilities come already at temperature tau). Times tau^2, as in Hinton et al. (2015).
  function softCE(logits, P, tau, mask) {
    const [N, V] = logits.shape, q = new Float32Array(N * V); let tot = 0, n = 0;
    for (let i = 0; i < N; i++) { if (mask && !mask[i]) continue; n++; let m = -Infinity; for (let v = 0; v < V; v++) m = Math.max(m, logits.data[i * V + v] / tau); let z = 0; for (let v = 0; v < V; v++) { q[i * V + v] = Math.exp(logits.data[i * V + v] / tau - m); z += q[i * V + v]; } for (let v = 0; v < V; v++) { q[i * V + v] /= z; if (P[i * V + v] > 0) tot -= P[i * V + v] * Math.log(Math.max(q[i * V + v], 1e-30)); } }
    return new Tensor(Float32Array.of(tau * tau * tot / Math.max(n, 1)), [1], d => { const g = logits.g(); for (let i = 0; i < N; i++) { if (mask && !mask[i]) continue; for (let v = 0; v < V; v++) g[i * V + v] += d[0] * tau * (q[i * V + v] - P[i * V + v]) / n; } });
  }
  function combine(ts, ws) {                                       // sum of w_i * scalar_i
    let v = 0; ts.forEach((t, i) => (v += ws[i] * t.data[0]));
    return new Tensor(Float32Array.of(v), [1], d => ts.forEach((t, i) => { t.g()[0] += d[0] * ws[i]; }));
  }

  // ------------------------------------------------------------------------------------------ the layer map
  // Layer l (1-based) of L: pattern per 5 layers [sliding, sliding, linear, sliding, global]; 4 stages of L/4; taps at
  // the end of stages 1-3; a correction layer right after each tap; the loop block on layers 0.55L+1 .. 0.65L; the
  // verifier tap at 0.9L. For L = 100 this is exactly the Centurion-100 layer map.
  const PATTERN = ["sliding", "sliding", "linear", "sliding", "global"];
  function layerMap(L, denseN) {
    const q = L / 4, taps = [q, 2 * q, 3 * q], loop = [Math.round(0.55 * L) + 1, Math.round(0.65 * L)], ver = Math.round(0.9 * L);
    const nd = denseN ?? Math.max(1, Math.round(0.03 * L));
    return Array.from({ length: L }, (_, i) => {
      const l = i + 1;
      return { l, mixer: PATTERN[i % 5], ffn: l <= nd ? "dense" : "moe", stage: Math.min(3, Math.floor(i / q)), tap: taps.indexOf(l) + 1 || 0,
        correct: taps.indexOf(l - 1) + 1 || 0, loopStart: l === loop[0], loopEnd: l === loop[1], inLoop: l >= loop[0] && l <= loop[1], verifier: l === ver };
    });
  }
  const STAGES = ["Perception", "Composition", "Reasoning", "Expression"];

  // ------------------------------------------------------------------------------------------ configuration
  const FEATURES = { registers: true, qknorm: true, gate: true, taps: true, correct: true, loop: true, verifier: true, mtp: true, moe: true, balance: true, zloss: true, hybrid: true, muon: true };
  const BASE = { V: 64, d: 16, Hq: 4, Hkv: 2, R: 4, T: 64, win: 16, E: 8, topk: 2, eh: 8, ff: 32, L: 20, dense: null, ropeLocal: 10000, ropeGlobal: 1e6,
    w: { tap: [0.1, 0.2, 0.3], mtp: 0.1, verifier: 0.05, conf: 0.05, halt: 0.05, routerZ: 1e-3, outZ: 1e-4 }, topDraft: 16, mtpN: 2 };
  function config(o = {}) { const c = Object.assign({}, BASE, o); c.f = Object.assign({}, FEATURES, o.f || {}); c.w = Object.assign({}, BASE.w, o.w || {}); c.dh = c.d / c.Hq; return c; }

  // ------------------------------------------------------------------------------------------ the model
  class Model {
    constructor(o = {}, seed = 1) {
      const c = this.cfg = config(o), r = G.rng(seed), { V, d, Hq, Hkv, dh, R, E, eh, ff, L, f } = c;
      const nrm = s => () => r.normal() * s, fan = n => 1 / Math.sqrt(n), deep = 1 / Math.sqrt(2 * L);   // output maps: depth-scaled
      const named = this.named = [];
      const P = (name, shape, init, opt = "muon") => { const t = param(shape, init); t.name = name; t.opt = shape.length === 2 && opt === "muon" ? "muon" : "adam"; named.push(t); return t; };
      this.map = layerMap(L, c.dense).map(m => Object.assign({}, m, (!f.hybrid && m.mixer !== "global") ? { mixer: f.hybridAs || "global" } : {}, !f.moe ? { ffn: "dense" } : {}));
      this.E = P("embed", [V, d], nrm(fan(d)), "adam");
      this.out = P("head", [d, V], nrm(fan(d)), "adam");
      this.gf = P("final.norm", [d], () => 1);
      if (f.registers) this.reg = P("registers", [R, d], nrm(0.5));
      this.layers = this.map.map(m => {
        const p = `L${m.l}.`, b = { m, g1: P(p + "norm1", [d], () => 1), g2: P(p + "norm2", [d], () => 1), bias: new Float32Array(E), load: new Float64Array(E) };
        if (m.mixer === "linear") { b.inp = P(p + "gdn.in", [d, 4 * d + 2 * Hq], nrm(fan(d))); b.dtb = P(p + "gdn.dt", [Hq], () => Math.log(Math.expm1(Math.exp(Math.log(0.001) + r() * Math.log(100))))); b.Alog = P(p + "gdn.A", [Hq], () => Math.log(1 + 15 * r())); }
        else { b.inp = P(p + "att.in", [d, 2 * Hq * dh + 2 * Hkv * dh], nrm(fan(d))); if (f.qknorm) { b.qn = P(p + "att.qnorm", [dh], () => 1); b.kn = P(p + "att.knorm", [dh], () => 1); } }
        b.o = P(p + "mix.out", [Hq * dh, d], nrm(fan(Hq * dh) * deep));
        if (m.ffn === "dense") b.ffn = { W1: P(p + "ffn.W1", [d, ff], nrm(fan(d))), W3: P(p + "ffn.W3", [d, ff], nrm(fan(d))), W2: P(p + "ffn.W2", [ff, d], nrm(fan(ff) * deep)) };
        else {
          b.router = P(p + "router", [d, E], nrm(fan(d)));
          const ex = k => ({ W1: P(`${p}e${k}.W1`, [d, eh], nrm(fan(d))), W3: P(`${p}e${k}.W3`, [d, eh], nrm(fan(d))), W2: P(`${p}e${k}.W2`, [eh, d], nrm(fan(eh) * deep)) });
          b.experts = Array.from({ length: E }, (_, k) => ex(k)); b.shared = ex("s");
        }
        if (m.tap && f.taps) { b.tapNorm = P(`tap${m.tap}.norm`, [d], () => 1); b.conf = P(`tap${m.tap}.conf`, [d, 1], nrm(fan(d)), "adam"); b.confb = P(`tap${m.tap}.confb`, [1], () => 0); }
        if (m.correct && f.taps && f.correct) { b.Wc = P(p + "correct.W", [d + 1, d], nrm(fan(d + 1))); b.gate = P(p + "correct.gate", [1], () => -4); }   // sigmoid(-4) = 0.018: starts near 0
        if (m.loopStart && f.loop) b.passE = P(p + "loop.pass", [2, d], nrm(0.1));
        if (m.loopEnd && f.loop) { b.halt = P(p + "loop.halt", [d, 1], nrm(fan(d)), "adam"); b.haltb = P(p + "loop.haltb", [1], () => 0); }
        if (m.verifier && f.verifier) { b.verNorm = P("verifier.norm", [d], () => 1); b.ver = P("verifier.w", [d, 1], nrm(fan(d)), "adam"); b.verb = P("verifier.b", [1], () => 0); }
        return b;
      });
      if (f.mtp) this.mtp = Array.from({ length: c.mtpN }, (_, k) => ({ proj: P(`mtp${k + 1}.proj`, [2 * d, d], nrm(fan(2 * d))), n1: P(`mtp${k + 1}.normh`, [d], () => 1), n2: P(`mtp${k + 1}.norme`, [d], () => 1),
        g1: P(`mtp${k + 1}.norm1`, [d], () => 1), g2: P(`mtp${k + 1}.norm2`, [d], () => 1), inp: P(`mtp${k + 1}.att.in`, [d, 2 * Hq * dh + 2 * Hkv * dh], nrm(fan(d))), o: P(`mtp${k + 1}.att.out`, [Hq * dh, d], nrm(fan(d) * deep)),
        qn: P(`mtp${k + 1}.att.qnorm`, [dh], () => 1), kn: P(`mtp${k + 1}.att.knorm`, [dh], () => 1),
        ffn: { W1: P(`mtp${k + 1}.ffn.W1`, [d, ff], nrm(fan(d))), W3: P(`mtp${k + 1}.ffn.W3`, [d, ff], nrm(fan(d))), W2: P(`mtp${k + 1}.ffn.W2`, [ff, d], nrm(fan(ff) * deep)) }, m: { mixer: "global", l: 0 } }));
      this.params = named; named.forEach(t => (t.isParam = true));
    }
    get nParams() { return this.params.reduce((s, t) => s + t.size, 0); }
    // the attention or delta-rule mixer of one layer on normalised rows hn (B*S rows)
    mixer(b, hn, B, S, rec) {
      const { d, Hq, Hkv, dh, win, R, f } = this.cfg, m = b.m;
      if (m.mixer === "linear") {
        const z = matmul(hn, b.inp), gate = silu(cols(z, 3 * d, d)), qn = l2norm(cols(z, 0, d), Hq), kn = l2norm(cols(z, d, d), Hq), sp = softplus(cols(z, 4 * d, Hq), b.dtb);
        const y = deltaRule(qn, kn, cols(z, 2 * d, d), sp, b.Alog, cols(z, 4 * d + Hq, Hq), B, S, Hq), gated = mul(y, gate), o = matmul(gated, b.o);
        if (rec) Object.assign(rec, { z: z.data, y: y.data, gate: gate.data });
        if (rec && rec.T) Object.assign(rec.T, { z, q: qn, k: kn, sp, gate, y, gated, o });
        return o;
      }
      const z = matmul(hn, b.inp), Dq = Hq * dh, Dk = Hkv * dh;
      let q = cols(z, 0, Dq), k = cols(z, Dq, Dk);
      const v = cols(z, Dq + Dk, Dk), gz = cols(z, Dq + 2 * Dk, Dq);
      if (b.qn) { q = reshape(rmsnorm(reshape(q, [q.shape[0] * Hq, dh]), b.qn), q.shape); k = reshape(rmsnorm(reshape(k, [k.shape[0] * Hkv, dh]), b.kn), k.shape); }
      const base = m.mixer === "global" ? this.cfg.ropeGlobal : this.cfg.ropeLocal;
      q = rope(q, Hq, S, base); k = rope(k, Hkv, S, base);
      const y = attend(q, k, v, B, S, Hq, Hkv, m.mixer === "sliding" ? win : Infinity, f.registers ? R : 0);
      const gated = f.gate ? mul(y, sigmoid(gz)) : y;
      if (rec) Object.assign(rec, { z: z.data, q: q.data, k: k.data, v: v.data, att: y.att, y: y.data, gate: f.gate ? gated.data : null });
      const o = matmul(gated, b.o);
      if (rec && rec.T) Object.assign(rec.T, { z, q, k, y, gated, o });
      return o;
    }
    ffn(b, hn, rec, keep) {
      if (b.ffn) { const a = matmul(hn, b.ffn.W1); if (rec) rec.ffnZ = a.data; if (rec && rec.T) rec.T.a = a; return matmul(mul(silu(a), matmul(hn, b.ffn.W3)), b.ffn.W2); }
      const r = matmul(hn, b.router), y = moe(hn, r, b.experts, b.shared, this.cfg.f.balance ? b.bias : new Float32Array(this.cfg.E), this.cfg.topk, keep);
      if (rec) Object.assign(rec, { routerZ: r.data, route: y.route, experts: y.experts }); if (rec && rec.T) rec.T.router = r;
      this._routerLogits.push(r); this._routes.push([b, y.route]);
      return y;
    }
    /* One forward pass. ids: Int32Array (B*T) of token ids. o.passes: 1 or 2 runs of the loop block (training draws
       one per step); o.select (Uint8Array per row): with 2 passes, rows marked 1 keep their second-pass state, the rest
       their first (adaptive compute at inference); o.trace keeps every layer's numbers. Returns logits (B*T, V) and the
       taps, confidences, verifier and halting logits. */
    forward(ids, B, T, o = {}) {
      const c = this.cfg, { d, R, f } = c, S = (f.registers ? R : 0) + T, Rr = f.registers ? R : 0, rec = o.trace ? [] : null;
      this._routerLogits = []; this._routes = []; this._keep = !!(o.keep && rec);
      let x = new Float32Array(B * T * d); for (let n = 0; n < B * T; n++) for (let j = 0; j < d; j++) x[n * d + j] = this.E.data[ids[n] * d + j];
      const emb = new Tensor(x, [B * T, d], dy => { const g = this.E.g(); for (let n = 0; n < B * T; n++) for (let j = 0; j < d; j++) g[ids[n] * d + j] += dy[n * d + j]; });
      let h = scale(emb, Math.sqrt(d));
      if (f.registers) h = withRegisters(h, this.reg, B, T);
      const out = { taps: [], conf: [], halt: null, ver: null, rec, S, R: Rr };
      const toks = t => (Rr ? dropRegisters(t, B, T, Rr) : t);
      const head = (t, g) => matmul(rmsnorm(toks(t), g), this.out);
      const passes = f.loop ? (o.passes || 1) : 1;
      let i = 0, loopFrom = -1, pass = 0, h1 = null;
      while (i < this.layers.length) {
        const b = this.layers[i], m = b.m;
        if (m.loopStart && f.loop) { if (loopFrom < 0) loopFrom = i; h = addRow(h, passRow(b.passE, pass)); }
        if (o.skip && o.skip.has(m.l) && !m.tap && !b.halt && !b.ver && !b.Wc && !b.passE) { i++; continue; }   // layer ablation: the block adds nothing
        if (b.Wc && out.taps[m.correct - 1]) h = this.correct(b, h, out, m.correct - 1, B, T, Rr, rec);
        const r = rec ? { l: m.l, pass, mixer: m.mixer, ffn: m.ffn, hin: h.data } : null, K = r && this._keep ? (r.T = { hin: h }) : null;
        const hn = rmsnorm(h, b.g1); if (r) r.hn = hn.data; if (K) K.hn = hn;
        h = add(h, this.mixer(b, hn, B, S, r)); if (r) r.hmid = h.data; if (K) K.hmid = h;
        const hn2 = rmsnorm(h, b.g2); if (r) r.hn2 = hn2.data; if (K) K.hn2 = hn2;
        h = add(h, this.ffn(b, hn2, r, !!rec)); if (r) { r.hout = h.data; rec.push(r); } if (K) K.hout = h;
        if (b.tapNorm) {
          const hn3 = rmsnorm(toks(h), b.tapNorm); out.taps[m.tap - 1] = matmul(hn3, this.out);
          const cz = addRow(matmul(hn3, b.conf), b.confb); out.conf[m.tap - 1] = cz;
        }
        if (b.halt) { out.halt = addRow(matmul(rmsnorm(toks(h), b.g2), b.halt), b.haltb); (out.halts = out.halts || [])[pass] = out.halt; }
        if (b.ver) out.ver = addRow(matmul(rmsnorm(toks(h), b.verNorm), b.ver), b.verb);
        if (m.loopEnd && f.loop && pass + 1 < passes) { if (!h1) h1 = h; pass++; i = loopFrom; continue; }
        if (m.loopEnd && f.loop && passes === 2 && o.select && h1) h = rowSelect(h1, h, o.select, B, T, Rr);
        i++;
      }
      out.hidden = h;
      out.logits = head(h, this.gf);
      out.passes = passes;
      return out;
    }
    // draft-and-correct: the previous tap's probabilities, top-k renormalised, give a soft draft embedding
    // e = sum p_i E[i]; the layer adds sigmoid(gate) * [e ; c] W_c to every token row. The draft and c are constants
    // (no gradient flows back through them): the next stage learns what to do with a draft, not how to change it.
    correct(b, h, out, k, B, T, Rr, rec) {
      const { d, V, topDraft } = this.cfg, L = out.taps[k].data, C = out.conf[k].data, N = B * T, inj = new Float32Array(N * (d + 1));
      for (let n = 0; n < N; n++) {
        let m = -Infinity; for (let v = 0; v < V; v++) m = Math.max(m, L[n * V + v]);
        const p = Array.from({ length: V }, (_, v) => [Math.exp(L[n * V + v] - m), v]).sort((a, c) => c[0] - a[0] || a[1] - c[1]).slice(0, topDraft);
        const z = p.reduce((s, q) => s + q[0], 0);
        for (const [pv, v] of p) for (let j = 0; j < d; j++) inj[n * (d + 1) + j] += (pv / z) * this.E.data[v * d + j];
        inj[n * (d + 1) + d] = 1 / (1 + Math.exp(-C[n]));
      }
      const add1 = scaleBy(matmul(leaf(inj, [N, d + 1]), b.Wc), sigmoid(b.gate));
      const full = Rr ? padRegisters(add1, B, T, Rr) : add1;
      const res = add(h, full);
      if (rec) rec.push(Object.assign({ correct: k + 1, l: b.m.l, draft: inj, gate: 1 / (1 + Math.exp(-b.gate.data[0])), added: add1.data }, this._keep ? { T: { out: res } } : {}));
      return res;
    }
  }
  // the loop's learned pass embedding: row `pass` of a (2, d) parameter, as a (1, d) tensor
  function passRow(P, pass) { const d = P.shape[1]; return new Tensor(P.data.slice(pass * d, pass * d + d), [d], dy => { const g = P.g(); for (let j = 0; j < d; j++) g[pass * d + j] += dy[j]; }); }
  // rows of a (B*T, d) tensor placed into (B*S, d) with zero register rows
  function padRegisters(x, B, T, R) {
    const d = x.shape[1], S = R + T, o = new Float32Array(B * S * d);
    for (let b = 0; b < B; b++) o.set(x.data.subarray(b * T * d, (b + 1) * T * d), (b * S + R) * d);
    return new Tensor(o, [B * S, d], dy => { const g = x.g(); for (let b = 0; b < B; b++) for (let i = 0; i < T * d; i++) g[b * T * d + i] += dy[(b * S + R) * d + i]; });
  }
  // per token row: keep a's row (first pass) or b's (second pass); register rows take b
  function rowSelect(a, b, sel, B, T, R) {
    const d = a.shape[1], S = R + T, o = Float32Array.from(b.data);
    for (let bb = 0; bb < B; bb++) for (let t = 0; t < T; t++) if (!sel[bb * T + t]) { const n = (bb * S + R + t) * d; for (let j = 0; j < d; j++) o[n + j] = a.data[n + j]; }
    return new Tensor(o, a.shape, dy => { const ga = a.g(), gb = b.g(); for (let bb = 0; bb < B; bb++) for (let s = 0; s < S; s++) { const t = s - R, keepA = t >= 0 && !sel[bb * T + t], n = (bb * S + s) * d; for (let j = 0; j < d; j++) (keepA ? ga : gb)[n + j] += dy[n + j]; } });
  }

  // ------------------------------------------------------------------------------------------ multi-token prediction
  // Module k (1..mtpN): h^k = Block_k( [RMSNorm(h^(k-1)) ; RMSNorm(E[x_(t+k)])] W_proj ), logits = RMSNorm(h^k) W_head,
  // which predicts token t+k+1 (DeepSeek-V3's sequential form). Block: global attention + dense SwiGLU, same pieces.
  Model.prototype.mtpLogits = function (hidden, ids, B, T, Tall) {
    const { d } = this.cfg, outs = []; let hp = hidden;
    this.mtp.forEach((M, k) => {
      const e = new Float32Array(B * T * d);
      for (let b = 0; b < B; b++) for (let t = 0; t < T; t++) { const id = ids[b * Tall + t + k + 1]; for (let j = 0; j < d; j++) e[(b * T + t) * d + j] = this.E.data[id * d + j] * Math.sqrt(d); }
      const et = new Tensor(e, [B * T, d], dy => { const g = this.E.g(), sq = Math.sqrt(d); for (let b = 0; b < B; b++) for (let t = 0; t < T; t++) { const id = ids[b * Tall + t + k + 1]; for (let j = 0; j < d; j++) g[id * d + j] += dy[(b * T + t) * d + j] * sq; } });
      let h = matmul(concat(rmsnorm(hp, M.n1), rmsnorm(et, M.n2)), M.proj);
      const save = this.cfg.f.registers; this.cfg.f.registers = false;
      h = add(h, this.mixer(M, rmsnorm(h, M.g1), B, T, null));
      this.cfg.f.registers = save;
      h = add(h, this.ffn(M, rmsnorm(h, M.g2), null, false));
      outs.push(matmul(rmsnorm(h, this.gf), this.out)); hp = h;
    });
    return outs;
  };

  // ------------------------------------------------------------------------------------------ data: characters
  // the course's pretraining text, one character per token; every tenth line is held out
  function data(text) {
    const lines = text.split("\n").filter(Boolean), chars = Array.from(new Set(text)).sort(), id = new Map(chars.map((c, i) => [c, i]));
    const enc = s => Int32Array.from(Array.from(s), c => id.get(c) ?? id.get(" "));
    const train = enc(lines.filter((_, i) => i % 10 !== 9).join("\n") + "\n"), val = enc(lines.filter((_, i) => i % 10 === 9).join("\n") + "\n");
    return { chars, enc, dec: ids => Array.from(ids, i => chars[i]).join(""), train, val, V: chars.length };
  }
  function batch(src, r, B, len) {                                 // B random windows of len tokens
    const ids = new Int32Array(B * len);
    for (let b = 0; b < B; b++) { const s = r.int(src.length - len); ids.set(src.subarray(s, s + len), b * len); }
    return ids;
  }
  const argmax = (a, o, n) => { let k = 0; for (let i = 1; i < n; i++) if (a[o + i] > a[o + k]) k = i; return k; };

  // ------------------------------------------------------------------------------------------ the loss of one batch
  // L = CE(final) + sum w_k CE(tap_k) + sum 0.1 CE(mtp) + 0.05 BCE(verifier) + 0.05 BCE(confidence_k) + 0.05 BCE(halt)
  //     + 1e-3 router z + 1e-4 output z.  win: the batch's windows, T + 1 + mtpN long. tapScale: deep-supervision schedule.
  Model.prototype.loss = function (win, B, o = {}) {
    const c = this.cfg, { T, V, f, w } = c, extra = 1 + (f.mtp ? c.mtpN : 0), Tall = T + extra, ids = new Int32Array(B * T), tgt = new Int32Array(B * T);
    for (let b = 0; b < B; b++) for (let t = 0; t < T; t++) { ids[b * T + t] = win[b * Tall + t]; tgt[b * T + t] = win[b * Tall + t + 1]; }
    const all = new Uint8Array(B * T).fill(1), out = this.forward(ids, B, T, { passes: o.passes || 1 });
    const parts = [G.crossEntropy(out.logits, tgt, all)], ws = [1], names = ["final"];
    const right = lg => Float32Array.from({ length: B * T }, (_, n) => +(argmax(lg.data, n * V, V) === tgt[n]));
    const fin = right(out.logits), sc = o.tapScale ?? 1;
    out.taps.forEach((tl, k) => { parts.push(G.crossEntropy(tl, tgt, all)); ws.push(w.tap[k] * sc); names.push("tap" + (k + 1));
      parts.push(bce(out.conf[k], right(tl), all)); ws.push(w.conf); names.push("conf" + (k + 1)); });
    if (out.ver) { parts.push(bce(out.ver, fin.map(v => 1 - v), all)); ws.push(w.verifier); names.push("verifier"); }
    if (out.halt && out.passes === 1) { parts.push(bce(out.halt, fin, all)); ws.push(w.halt); names.push("halt"); }
    if (f.mtp) this.mtpLogits(out.hidden_tokens || dropIf(out.hidden, B, T, out.R), win, B, T, Tall).forEach((lg, k) => {
      const tk = new Int32Array(B * T); for (let b = 0; b < B; b++) for (let t = 0; t < T; t++) tk[b * T + t] = win[b * Tall + t + k + 2];
      parts.push(G.crossEntropy(lg, tk, all)); ws.push(w.mtp); names.push("mtp" + (k + 2)); });
    if (f.zloss) { parts.push(zloss(out.logits, 1, null)); ws.push(w.outZ); names.push("outZ");
      this._routerLogits.filter(r => r.shape[0] === out.hidden.shape[0]).forEach(r => { parts.push(zloss(r, 1, null)); ws.push(w.routerZ / Math.max(1, this.layers.filter(b => b.router).length)); names.push("routerZ"); }); }
    const total = combine(parts, ws);
    total.parts = Object.fromEntries(names.map((n, i) => [n, parts[i].data[0]]));
    total.parts.acc = fin.reduce((a, v) => a + v, 0) / (B * T);
    total.out = out;
    return total;
  };
  function dropIf(h, B, T, R) { return R ? dropRegisters(h, B, T, R) : h; }

  // ------------------------------------------------------------------------------------------ optimizers
  // Muon (Jordan et al. 2024) for the 2-D matrices: momentum, then the update's nearest orthogonal matrix by five
  // Newton-Schulz steps X <- aX + b(XX^T)X + c(XX^T)^2 X, scaled by 0.2 sqrt(max(m, n)) so its size matches AdamW's
  // (Liu et al. 2025, Moonlight). AdamW (Loshchilov and Hutter 2019) for embeddings, norms, gates and the head.
  function ns5(g, m, n) {
    const tr = m > n, R = tr ? n : m, C = tr ? m : n; let X = new Float64Array(R * C);
    let nr = 0; for (let i = 0; i < g.length; i++) nr += g[i] * g[i]; nr = Math.sqrt(nr) + 1e-7;
    for (let i = 0; i < m; i++) for (let j = 0; j < n; j++) X[tr ? j * C + i : i * C + j] = g[i * n + j] / nr;
    const a = 3.4445, b = -4.775, c = 2.0315, A = new Float64Array(R * R), BB = new Float64Array(R * R), Y = new Float64Array(R * C);
    for (let it = 0; it < 5; it++) {
      for (let i = 0; i < R; i++) for (let j = 0; j <= i; j++) { let s = 0; for (let k = 0; k < C; k++) s += X[i * C + k] * X[j * C + k]; A[i * R + j] = A[j * R + i] = s; }
      for (let i = 0; i < R; i++) for (let j = 0; j < R; j++) { let s = 0; for (let k = 0; k < R; k++) s += A[i * R + k] * A[k * R + j]; BB[i * R + j] = b * A[i * R + j] + c * s; }
      for (let i = 0; i < R; i++) for (let j = 0; j < C; j++) { let s = 0; for (let k = 0; k < R; k++) s += BB[i * R + k] * X[k * C + j]; Y[i * C + j] = a * X[i * C + j] + s; }
      X.set(Y);
    }
    const o = new Float32Array(m * n); for (let i = 0; i < m; i++) for (let j = 0; j < n; j++) o[i * n + j] = X[tr ? j * C + i : i * C + j];
    return o;
  }
  class Optim {
    constructor(params, o = {}) { Object.assign(this, { lr: 3e-3, b1: 0.9, b2: 0.95, mu: 0.95, wd: 0.01, muon: true }, o); this.ps = params; this.t = 0; this.m = params.map(p => new Float32Array(p.size)); this.v = params.map(p => new Float32Array(p.size)); }
    step(lr = this.lr) {
      this.t++; let n2 = 0; for (const p of this.ps) if (p.grad) for (const g of p.grad) n2 += g * g;
      const norm = Math.sqrt(n2), clip = Math.min(1, 1 / (norm + 1e-12)), c1 = 1 - this.b1 ** this.t, c2 = 1 - this.b2 ** this.t;   // clip the global norm at 1.0
      if (!isFinite(norm)) { this.ps.forEach(p => (p.grad = null)); return norm; }
      this.ps.forEach((p, k) => {
        if (!p.grad) return; const g = p.grad, m = this.m[k];
        if (this.muon && p.opt === "muon") {
          const u = new Float32Array(p.size); for (let i = 0; i < p.size; i++) { m[i] = this.mu * m[i] + g[i] * clip; u[i] = g[i] * clip + this.mu * m[i]; }   // Nesterov
          const O = ns5(u, p.shape[0], p.shape[1]), s = 0.2 * Math.sqrt(Math.max(p.shape[0], p.shape[1]));
          for (let i = 0; i < p.size; i++) p.data[i] -= lr * (s * O[i] + this.wd * p.data[i]);
        } else {
          const v = this.v[k], decay = p.shape.length === 2 ? this.wd : 0;
          for (let i = 0; i < p.size; i++) { const gi = g[i] * clip; m[i] = this.b1 * m[i] + (1 - this.b1) * gi; v[i] = this.b2 * v[i] + (1 - this.b2) * gi * gi; p.data[i] -= lr * (m[i] / c1 / (Math.sqrt(v[i] / c2) + 1e-8) + decay * p.data[i]); }
        }
        p.grad = null;
      });
      return norm;
    }
  }
  // auxiliary-loss-free balancing (DeepSeek-V3): after each step, each expert's bias moves by u toward equal load
  Model.prototype.balance = function (u = 1e-3) {
    for (const [b, rt] of this._routes) {
      if (!this.cfg.f.balance) break;
      const cnt = new Float64Array(rt.E); for (const e of rt.sel) cnt[e]++;
      const mean = rt.sel.length / rt.E; for (let e = 0; e < rt.E; e++) { b.bias[e] += u * Math.sign(mean - cnt[e]); b.load[e] += cnt[e]; }
    }
  };

  // ------------------------------------------------------------------------------------------ training, with fault guards
  // Warmup-Stable-Decay learning rate; loss-spike guard (loss > 1.5 x moving average: roll back to the last snapshot and
  // skip that batch); NaN/Inf guard (skip the step, reload the last good state). Snapshots every `every` steps.
  class Run {
    constructor(model, D, o = {}) {
      Object.assign(this, { B: 8, steps: 1000, lr: 3e-3, warm: 50, decayFrom: 0.8, every: 50, spike: 1.5, seed: 1 }, o);
      this.model = model; this.D = D; this.r = G.rng(1000 + this.seed); this.opt = new Optim(model.params, { lr: this.lr, muon: model.cfg.f.muon });
      this.s = 0; this.avg = null; this.log = []; this.events = []; this.snap = this.save();
    }
    save() { return { s: this.s, w: this.model.params.map(p => Float32Array.from(p.data)), m: this.opt.m.map(a => Float32Array.from(a)), v: this.opt.v.map(a => Float32Array.from(a)), t: this.opt.t, bias: this.model.layers.map(b => Float32Array.from(b.bias)) }; }
    load(S) { this.model.params.forEach((p, i) => p.data.set(S.w[i])); this.opt.m.forEach((a, i) => a.set(S.m[i])); this.opt.v.forEach((a, i) => a.set(S.v[i])); this.opt.t = S.t; this.model.layers.forEach((b, i) => b.bias.set(S.bias[i])); }
    lrAt(s) { const n = this.steps, d0 = Math.floor(this.decayFrom * n); return this.lr * Math.min(1, s / this.warm) * (s <= d0 ? 1 : 1 - 0.9 * (s - d0) / (n - d0)); }
    tapScale(s) { const d0 = this.decayFrom * this.steps; return s <= d0 ? 1 : 1 - (1 - 0.05 / 0.3) * (s - d0) / (this.steps - d0); }   // to about 0.05 at the end
    step(o = {}) {
      const c = this.model.cfg, len = c.T + 1 + (c.f.mtp ? c.mtpN : 0), win = o.win || batch(this.D.train, this.r, this.B, len);
      const passes = c.f.loop ? 1 + this.r.int(2) : 1;
      this.s++;
      const loss = G.record(() => this.model.loss(win, this.B, { passes, tapScale: this.tapScale(this.s) }));
      let L = loss.data[0]; if (o.poison) L = o.poison(L);
      if (!isFinite(L)) { G.record(() => null); this.model.params.forEach(p => (p.grad = null)); this.load(this.snap); this.events.push({ s: this.s, kind: "nan" }); return { s: this.s, skipped: "nan" }; }
      if (this.avg !== null && this.s > this.warm && L > this.spike * this.avg) { this.model.params.forEach(p => (p.grad = null)); this.load(this.snap); this.events.push({ s: this.s, kind: "spike", loss: L, avg: this.avg }); return { s: this.s, skipped: "spike", loss: L }; }
      G.backward(loss);
      const gn = this.opt.step(this.lrAt(this.s));
      this.model.balance();
      this.avg = this.avg === null ? L : 0.95 * this.avg + 0.05 * L;
      if (this.s % this.every === 0) this.snap = this.save();
      const rec = Object.assign({ s: this.s, loss: L, gn, passes }, loss.parts); this.log.push(rec);
      return rec;
    }
  }

  // ------------------------------------------------------------------------------------------ reading the model
  // Evaluate on fixed held-out windows: loss and accuracy of the final head and each tap, verifier and halting quality.
  Model.prototype.evaluate = function (D, o = {}) {
    const c = this.cfg, { T, V } = c, n = o.n || 16, r = G.rng(o.seed ?? 4242), B = o.B || 4, res = { loss: 0, acc: 0, taps: [], passes: o.passes || 1 };
    const tot = { n: 0 }, tap = [], verr = []; let lsum = 0, asum = 0;
    for (let i = 0; i < n / B; i++) {
      const win = batch(D.val, r, B, T + 1), ids = new Int32Array(B * T), tgt = new Int32Array(B * T);
      for (let b = 0; b < B; b++) for (let t = 0; t < T; t++) { ids[b * T + t] = win[b * (T + 1) + t]; tgt[b * T + t] = win[b * (T + 1) + t + 1]; }
      G.record(() => null);
      const out = this.forward(ids, B, T, { passes: res.passes, skip: o.skip });
      const ce = (lg, k) => { let l = 0, a = 0; for (let m = 0; m < B * T; m++) { let mx = -Infinity; for (let v = 0; v < V; v++) mx = Math.max(mx, lg[m * V + v]); let z = 0; for (let v = 0; v < V; v++) z += Math.exp(lg[m * V + v] - mx); l += mx + Math.log(z) - lg[m * V + tgt[m]]; a += argmax(lg, m * V, V) === tgt[m]; } return [l, a]; };
      const [l, a] = ce(out.logits.data); lsum += l; asum += a; tot.n += B * T;
      out.taps.forEach((tl, k) => { const [tl_, ta] = ce(tl.data); tap[k] = tap[k] || [0, 0]; tap[k][0] += tl_; tap[k][1] += ta; });
      if (out.ver) for (let m = 0; m < B * T; m++) verr.push([1 / (1 + Math.exp(-out.ver.data[m])), argmax(out.logits.data, m * V, V) !== tgt[m]]);
    }
    res.loss = lsum / tot.n; res.acc = asum / tot.n; res.taps = tap.map(([l, a]) => ({ loss: l / tot.n, acc: a / tot.n }));
    if (verr.length) res.verifierAUC = auc(verr);
    G.record(() => null);
    return res;
  };
  function auc(pairs) {                                            // chance a wrong token gets a higher risk than a right one
    const pos = pairs.filter(p => p[1]).map(p => p[0]), neg = pairs.filter(p => !p[1]).map(p => p[0]); if (!pos.length || !neg.length) return null;
    const all = pairs.map(p => p[0]).slice().sort((a, b) => a - b); let s = 0;
    const rank = v => { let lo = 0, hi = all.length; while (lo < hi) { const m = (lo + hi) >> 1; if (all[m] < v) lo = m + 1; else hi = m; } let e = lo; while (e < all.length && all[e] === v) e++; return (lo + e + 1) / 2; };
    for (const v of pos) s += rank(v); return (s - pos.length * (pos.length + 1) / 2) / (pos.length * neg.length);
  }
  // One position's full record: every layer's numbers for a text (the map and the walkers read this).
  Model.prototype.trace = function (ids, o = {}) {
    G.record(() => null);
    const T = ids.length, out = this.forward(Int32Array.from(ids), 1, T, { trace: true, passes: o.passes || 1, select: o.select });
    G.record(() => null);
    return out;
  };
  /* The backward pass for one character: the trace above, keeping every tensor, then the loss -ln P(target) of the
     final head at position t alone (none of the taps, MTP or side losses), and grad.js's backward pass. Each record's
     T holds the tensors, each with .grad = dL/d(tensor) over every row; out.pgrad maps each parameter to its full
     slope (summed over every position where the weight is used). Parameter .grad is cleared afterwards. */
  Model.prototype.traceGrad = function (ids, t, target, o = {}) {
    this.params.forEach(p => (p.grad = null));
    G.record(() => null);
    const T = ids.length, out = this.forward(Int32Array.from(ids), 1, T, { trace: true, keep: true, passes: o.passes || 1, select: o.select });
    // v84: t may be a list of [position, target] rows; the loss is then their mean (train on a whole text)
    const tgt = new Int32Array(T), mask = new Uint8Array(T), rows = Array.isArray(t) ? t : [[t, target]]; rows.forEach(([r, y]) => { tgt[r] = y; mask[r] = 1; });
    const loss = G.crossEntropy(out.logits, tgt, mask);
    G.backward(loss);
    out.loss = loss.data[0]; out.t = t; out.target = target; out.pgrad = new Map(this.params.map(p => [p, p.grad || new Float32Array(p.size)]));
    this.params.forEach(p => (p.grad = null)); this._keep = false;
    return out;
  };


  // ------------------------------------------------------------------------------------------ distillation
  // The teacher's next-token probabilities at temperature tau, softmax(z / tau), for every token of a batch.
  function teach(teacher, ids, B, T, tau, passes = 1) {
    G.record(() => null); const lg = teacher.forward(ids, B, T, { passes }).logits.data, V = teacher.cfg.V, P = new Float32Array(B * T * V); G.record(() => null);
    for (let n = 0; n < B * T; n++) { let m = -Infinity; for (let v = 0; v < V; v++) m = Math.max(m, lg[n * V + v] / tau); let z = 0; for (let v = 0; v < V; v++) { P[n * V + v] = Math.exp(lg[n * V + v] / tau - m); z += P[n * V + v]; } for (let v = 0; v < V; v++) P[n * V + v] /= z; }
    return P;
  }
  // Student loss (Hinton, Vinyals and Dean 2015): (1 - alpha) CE(labels) + alpha tau^2 CE(teacher at tau, student at tau)
  Model.prototype.distillLoss = function (win, B, P, tau, alpha) {
    const { T } = this.cfg, ids = new Int32Array(B * T), tgt = new Int32Array(B * T), all = new Uint8Array(B * T).fill(1);
    for (let b = 0; b < B; b++) for (let t = 0; t < T; t++) { ids[b * T + t] = win[b * (T + 1) + t]; tgt[b * T + t] = win[b * (T + 1) + t + 1]; }
    const out = this.forward(ids, B, T, {}), hard = G.crossEntropy(out.logits, tgt, all), soft = softCE(out.logits, P, tau, all);
    const L = combine([hard, soft], [1 - alpha, alpha]); L.parts = { hard: hard.data[0], soft: soft.data[0] }; return L;
  };
  class DistillRun {
    constructor(student, teacher, D, o = {}) {
      Object.assign(this, { B: 8, steps: 1000, lr: 1e-2, tau: 2, alpha: 0.5, seed: 1, warm: 50 }, o);
      this.model = student; this.teacher = teacher; this.D = D; this.r = G.rng(2000 + this.seed); this.opt = new Optim(student.params, { lr: this.lr, muon: student.cfg.f.muon }); this.s = 0; this.log = [];
    }
    lrAt(s) { const d0 = Math.floor(0.8 * this.steps); return this.lr * Math.min(1, s / this.warm) * (s <= d0 ? 1 : 1 - 0.9 * (s - d0) / (this.steps - d0)); }
    step() {
      const T = this.model.cfg.T, win = batch(this.D.train, this.r, this.B, T + 1), ids = new Int32Array(this.B * T);
      for (let b = 0; b < this.B; b++) for (let t = 0; t < T; t++) ids[b * T + t] = win[b * (T + 1) + t];
      const P = this.alpha > 0 ? teach(this.teacher, ids, this.B, T, this.tau) : null;
      this.s++;
      const L = G.record(() => this.alpha > 0 ? this.model.distillLoss(win, this.B, P, this.tau, this.alpha) : this.model.distillLoss(win, this.B, new Float32Array(this.B * T * this.model.cfg.V), 1, 0));
      G.backward(L); this.opt.step(this.lrAt(this.s)); this.model.balance();
      const rec = Object.assign({ s: this.s, loss: L.data[0] }, L.parts); this.log.push(rec); return rec;
    }
  }
  // how often student and teacher pick the same next token, and the mean KL(teacher || student) at tau = 1
  function agreement(student, teacher, D, o = {}) {
    const { T, V } = student.cfg, r = G.rng(o.seed ?? 4242), B = 4, n = o.n || 32; let same = 0, kl = 0, N = 0;
    for (let i = 0; i < n / B; i++) {
      const win = batch(D.val, r, B, T + 1), ids = new Int32Array(B * T);
      for (let b = 0; b < B; b++) for (let t = 0; t < T; t++) ids[b * T + t] = win[b * (T + 1) + t];
      const P = teach(teacher, ids, B, T, 1), Q = teach(student, ids, B, T, 1);
      for (let m = 0; m < B * T; m++) { same += argmax(P, m * V, V) === argmax(Q, m * V, V); for (let v = 0; v < V; v++) if (P[m * V + v] > 0) kl += P[m * V + v] * (Math.log(P[m * V + v]) - Math.log(Math.max(Q[m * V + v], 1e-30))); N++; }
    }
    return { agree: same / N, kl: kl / N };
  }

  // ------------------------------------------------------------------------------------------ number formats
  // bfloat16: the top 16 bits of a float32, rounded to nearest even. FP8 E4M3 (1 sign, 4 exponent, 3 mantissa bits, bias
  // 7, largest 448; Micikevicius et al. 2022), with one scale per row so each row's largest number maps to 448.
  const f32 = new Float32Array(1), u32 = new Uint32Array(f32.buffer);
  function bf16(x) { f32[0] = x; const u = u32[0], r = ((u >>> 16) & 1) + 0x7fff; u32[0] = ((u + r) >>> 16) << 16; return f32[0]; }
  const E4M3 = (() => { const v = []; for (let b = 0; b < 127; b++) { const e = b >> 3, m = b & 7; v.push(e === 0 ? m / 8 * 2 ** -6 : (1 + m / 8) * 2 ** (e - 7)); } return v; })();   // 0x7F is NaN
  function e4m3(x) { const s = x < 0 ? -1 : 1, a = Math.abs(x); let lo = 0, hi = E4M3.length - 1; if (a >= E4M3[hi]) return s * E4M3[hi]; while (hi - lo > 1) { const m = (lo + hi) >> 1; if (E4M3[m] <= a) lo = m; else hi = m; } const p = a - E4M3[lo], q = E4M3[hi] - a; return s * (p < q || (p === q && (lo & 1) === 0) ? E4M3[lo] : E4M3[hi]); }
  function encodeFP8(data, rows) {                                 // -> { bytes, scales }
    const cols = data.length / rows, bytes = new Uint8Array(data.length), scales = new Float32Array(rows);
    for (let r = 0; r < rows; r++) {
      let mx = 0; for (let j = 0; j < cols; j++) mx = Math.max(mx, Math.abs(data[r * cols + j])); const sc = mx > 0 ? mx / 448 : 1; scales[r] = sc;
      for (let j = 0; j < cols; j++) { const v = e4m3(data[r * cols + j] / sc), a = Math.abs(v); let k = 0, lo = 0, hi = 126; while (lo <= hi) { const m = (lo + hi) >> 1; if (E4M3[m] === a) { k = m; break; } if (E4M3[m] < a) lo = m + 1; else hi = m - 1; } bytes[r * cols + j] = (v < 0 ? 128 : 0) | k; }
    }
    return { bytes, scales };
  }
  function decodeFP8(bytes, scales) { const rows = scales.length, cols = bytes.length / rows, o = new Float32Array(bytes.length); for (let r = 0; r < rows; r++) for (let j = 0; j < cols; j++) { const b = bytes[r * cols + j]; o[r * cols + j] = (b & 128 ? -1 : 1) * E4M3[b & 127] * scales[r]; } return o; }
  const rowsOf = p => (p.shape.length === 2 ? p.shape[0] : 1);
  // ship a model: float32 for vectors (norms, gates, biases), FP8 E4M3 for matrices; base64
  function b64(u8) { if (typeof Buffer !== "undefined") return Buffer.from(u8.buffer, u8.byteOffset, u8.byteLength).toString("base64"); let s = ""; for (let i = 0; i < u8.length; i++) s += String.fromCharCode(u8[i]); return btoa(s); }
  function unb64(s) { if (typeof Buffer !== "undefined") { const b = Buffer.from(s, "base64"); return new Uint8Array(b.buffer, b.byteOffset, b.length); } const t = atob(s), u = new Uint8Array(t.length); for (let i = 0; i < t.length; i++) u[i] = t.charCodeAt(i); return u; }
  function pack(model) {
    return { cfg: { V: model.cfg.V, d: model.cfg.d, Hq: model.cfg.Hq, Hkv: model.cfg.Hkv, R: model.cfg.R, T: model.cfg.T, win: model.cfg.win, E: model.cfg.E, topk: model.cfg.topk, eh: model.cfg.eh, ff: model.cfg.ff, L: model.cfg.L, f: model.cfg.f },
      params: model.params.map(p => p.shape.length === 2 ? Object.assign({ n: p.name, fp8: 1 }, (e => ({ b: b64(e.bytes), s: b64(new Uint8Array(e.scales.buffer)) }))(encodeFP8(p.data, rowsOf(p)))) : { n: p.name, b: b64(new Uint8Array(Float32Array.from(p.data).buffer)) }),
      bias: model.layers.map(b => b.router ? b64(new Uint8Array(Float32Array.from(b.bias).buffer)) : null) };
  }
  function unpack(P) {
    const m = new Model(P.cfg, 1);
    P.params.forEach((q, i) => { const p = m.params[i]; if (p.name !== q.n) throw new Error(`centurion: parameter ${i} is ${p.name}, file has ${q.n}`);
      const f32 = u8 => new Float32Array(u8.slice().buffer);
      p.data.set(q.fp8 ? decodeFP8(unb64(q.b), f32(unb64(q.s))) : f32(unb64(q.b))); });
    P.bias.forEach((s, i) => { if (s) m.layers[i].bias.set(new Float32Array(unb64(s).slice().buffer)); });
    return m;
  }
  function quantize(model, kind) {                                 // round every matrix in place: "bf16" or "fp8"
    model.params.forEach(p => { if (p.shape.length !== 2) return; if (kind === "bf16") for (let i = 0; i < p.size; i++) p.data[i] = bf16(p.data[i]); else { const e = encodeFP8(p.data, rowsOf(p)); p.data.set(decodeFP8(e.bytes, e.scales)); } });
    return model;
  }
  function clone(model) { const m = new Model(model.cfg, 1); m.params.forEach((p, i) => p.data.set(model.params[i].data)); m.layers.forEach((b, i) => b.bias.set(model.layers[i].bias)); return m; }

  const api = { G, Model, Run, Optim, DistillRun, teach, agreement, config, layerMap, PATTERN, STAGES, FEATURES, BASE, data, batch, argmax, auc,
    ops: { reshape, scale, addRow, scaleBy, concat, withRegisters, dropRegisters, rope, attend, moe, zloss, bce, softCE, combine, padRegisters, rowSelect, passRow },
    ns5, bf16, e4m3, E4M3, encodeFP8, decodeFP8, pack, unpack, quantize, clone };
  root.CENT = api;
  if (typeof module === "object" && module.exports) module.exports = api;

})(typeof window !== "undefined" ? window : globalThis);
