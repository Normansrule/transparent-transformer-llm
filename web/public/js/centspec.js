/* centspec.js - count the Centurion-100 design exactly: parameters, active parameters per token, key/value (KV) cache,
   compute per token and for training, and every node of the layer map with its shape. window.CSPEC.
   tests/test_centurion.py repeats every count in Python and checks the design's own figures. */
(function (root) {
  "use strict";
  // the design as written (Centurion-100), and the two trained twins on this page
  const GIANT = { name: "Centurion-100", L: 100, d: 7168, Hq: 56, Hkv: 8, dh: 128, E: 128, shared: 1, topk: 8, eh: 2048, dense: 3, ff: 18432, V: 200000, ctx: 262144, win: 4096, R: 64,
    gdnHeads: 32, gdnDim: 128, mtp: 2, gate: "head", bytesKV: 1, bytesState: 2, tied: false };
  const TWIN = { name: "Centurion-100 twin", L: 100, d: 16, Hq: 4, Hkv: 2, dh: 4, E: 8, shared: 1, topk: 2, eh: 8, dense: 3, ff: 32, V: 64, ctx: 64, win: 16, R: 4, gdnHeads: 4, gdnDim: 4, mtp: 2, gate: "elem", bytesKV: 4, bytesState: 4, tied: false };
  const MINI = Object.assign({}, TWIN, { name: "Centurion-20", L: 20, dense: 1 });
  const PATTERN = ["sliding", "sliding", "linear", "sliding", "global"];
  const kinds = c => Array.from({ length: c.L }, (_, i) => PATTERN[i % 5]);

  // parameters of one piece, by the design's own accounting (attention: W_q, W_k, W_v, W_o; the design counts its
  // linear layers the same way). gate "head": one gate per head (d x Hq); "elem": one per output number (d x Hq dh).
  function pieces(c) {
    const att = c.d * c.Hq * c.dh + 2 * c.d * c.Hkv * c.dh + c.Hq * c.dh * c.d, expert = 3 * c.d * c.eh, dense = 3 * c.d * c.ff;
    const gate = c.gate === "elem" ? c.d * c.Hq * c.dh : c.gate === "head" ? c.d * c.Hq : 0;
    const router = c.d * c.E, correct = (c.d + 1) * c.d + 1, tapHead = c.d + c.d + 1;   // tap: its norm and a confidence head
    return { att, expert, dense, gate, router, correct, tapHead, embed: c.V * c.d, head: c.d * c.V, qknorm: 2 * c.dh, norms: 2 * c.d };
  }
  function count(c, o = {}) {
    const p = pieces(c), moeL = c.L - c.dense, gates = o.withGates ? p.gate * c.L : 0;
    const attention = p.att * c.L, experts = p.expert * (c.E + c.shared) * moeL, dense = p.dense * c.dense;
    const embeddings = p.embed + (c.tied ? 0 : p.head), routers = p.router * moeL, correction = 3 * p.correct + 3 * p.tapHead + 2 * c.d + 2 + (c.d + 1) * 2 + c.R * c.d;
    const total = attention + experts + dense + embeddings + routers + correction + gates;
    const activeExperts = p.expert * (c.topk + c.shared) * moeL;
    const active = attention + dense + activeExperts + p.head + routers + correction + gates;   // the input embedding is a lookup, not a multiply
    const loopL = Math.round(0.65 * c.L) - Math.round(0.55 * c.L);
    const loopExtra = loopL * (p.att + (c.topk + c.shared) * p.expert);
    const mtp = c.mtp * (p.att + p.dense + 2 * c.d * c.d);         // each module: one dense block and a [2d -> d] projection
    return { attention, experts, dense, embeddings, routers, correction, gates, total, activeExperts, active, loopExtra, mtp, perLayerAtt: p.att, perExpert: p.expert, perDense: p.dense, p };
  }
  // KV cache per token and at a context length: keys and values of global layers for every token, sliding layers for
  // the last `win` tokens only, and the fixed state of the linear layers
  function cache(c, ctx = c.ctx) {
    const k = kinds(c), g = k.filter(x => x === "global").length, s = k.filter(x => x === "sliding").length, l = k.filter(x => x === "linear").length;
    const perTok = 2 * c.Hkv * c.dh * c.bytesKV;                    // one layer, one token: K and V
    return { global: g, sliding: s, linear: l, perTokenGlobal: g * perTok, globalBytes: g * perTok * ctx, slidingBytes: s * perTok * Math.min(ctx, c.win), linearBytes: l * c.gdnHeads * c.gdnDim * c.gdnDim * c.bytesState,
      allGlobalBytes: c.L * perTok * ctx };
  }
  // forward FLOPs for one token at position n: 2 per weight used, plus attention scores and mixing, 4 Hq dh per seen token
  function flops(c, n = c.ctx) {
    const k = kinds(c), C = count(c); let att = 0;
    for (const x of k) att += x === "global" ? 4 * c.Hq * c.dh * n : x === "sliding" ? 4 * c.Hq * c.dh * Math.min(n, c.win) : 4 * c.gdnHeads * c.gdnDim * c.gdnDim;
    return { weights: 2 * C.active, attention: att, total: 2 * C.active + att };
  }
  // training compute, the usual estimate 6 N D (Kaplan et al. 2020): forward 2 N D, backward 4 N D
  function training(c, tokens = 20e12, o = {}) {
    const C = count(c), fl = 6 * C.active * tokens, gpus = o.gpus || 2048, peak = o.peak || 989.4e12, mfu = o.mfu ?? 0.4;   // H100 SXM dense BF16
    const sec = fl / (gpus * peak * mfu);
    return { flops: fl, seconds: sec, days: sec / 86400, gpuHours: gpus * sec / 3600 };
  }
  // every node of the map: what it computes, its shape at this size and how many weights it holds
  function nodes(c) {
    const q = c.L / 4, taps = [q, 2 * q, 3 * q], loop = [Math.round(0.55 * c.L) + 1, Math.round(0.65 * c.L)], ver = Math.round(0.9 * c.L), p = pieces(c);
    const k = kinds(c), out = [];
    const sh = a => "[" + a.map(v => v.toLocaleString("en")).join(" × ") + "]";
    out.push({ id: "tok", kind: "input", label: "Tokens", fn: "byte-level BPE ids", shape: sh(["T"]), params: 0 });
    out.push({ id: "emb", kind: "embed", label: "Embedding", fn: "x = E[id] · √d", shape: sh([c.V, c.d]), params: p.embed });
    out.push({ id: "reg", kind: "registers", label: c.R + " memory registers", fn: "R learned rows in front", shape: sh([c.R, c.d]), params: c.R * c.d });
    for (let l = 1; l <= c.L; l++) {
      const m = k[l - 1], ffn = l <= c.dense ? "dense" : "moe", L = { l, mixer: m, ffn, stage: Math.min(3, Math.floor((l - 1) / q)) };
      if (taps.indexOf(l - 1) >= 0) out.push(Object.assign({ id: `c${l}`, kind: "correct", label: "Correction", fn: "h += σ(γ) [e_draft ; c] W_c", shape: sh([c.d + 1, c.d]), params: p.correct }, L));
      if (l === loop[0]) out.push(Object.assign({ id: "pass", kind: "pass", label: "Pass embedding", fn: "h += P[pass]", shape: sh([2, c.d]), params: 2 * c.d }, L));
      out.push(Object.assign({ id: `n1_${l}`, kind: "norm", label: "RMSNorm", fn: "g ⊙ h / √(mean h² + ε)", shape: sh([c.d]), params: c.d }, L));
      if (m === "linear") out.push(Object.assign({ id: `a${l}`, kind: "linear", label: "Gated DeltaNet", fn: "S_t = a_t S_{t−1}(I − b_t k_t k_tᵀ) + b_t v_t k_tᵀ, o_t = S_t q_t", shape: sh([c.gdnHeads, c.gdnDim, c.gdnDim]) + " state", params: p.att }, L));
      else out.push(Object.assign({ id: `a${l}`, kind: m, label: m === "global" ? "Global attention" : "Sliding attention", fn: "softmax(QKᵀ/√d_h) V, QK-Norm, RoPE, GQA", shape: `Q ${sh([c.Hq, c.dh])} · KV ${sh([c.Hkv, c.dh])}` + (m === "sliding" ? ` · window ${c.win.toLocaleString("en")}` : ""), params: p.att }, L));
      out.push(Object.assign({ id: `g${l}`, kind: "gate", label: "Output gate", fn: "y ⊙ σ(x W_g)", shape: c.gate === "elem" ? sh([c.d, c.Hq * c.dh]) : sh([c.d, c.Hq]), params: p.gate }, L));
      out.push(Object.assign({ id: `r1_${l}`, kind: "add", label: "Residual +", fn: "h_mid = h + attn", shape: sh([c.d]), params: 0 }, L));
      out.push(Object.assign({ id: `n2_${l}`, kind: "norm", label: "RMSNorm", fn: "g ⊙ h / √(mean h² + ε)", shape: sh([c.d]), params: c.d }, L));
      if (ffn === "dense") out.push(Object.assign({ id: `f${l}`, kind: "dense", label: "Dense SwiGLU", fn: "(SiLU(x W₁) ⊙ x W₃) W₂", shape: sh([c.d, c.ff]), params: p.dense }, L));
      else {
        out.push(Object.assign({ id: `rt${l}`, kind: "router", label: "Router", fn: `s = σ(x W_r), top-${c.topk} of s + b`, shape: sh([c.d, c.E]), params: p.router }, L));
        out.push(Object.assign({ id: `f${l}`, kind: "moe", label: `${c.E} experts + ${c.shared} shared`, fn: "Σ g_e SwiGLU_e(x) + SwiGLU_s(x)", shape: `${c.E + c.shared} × ` + sh([c.d, c.eh]), params: p.expert * (c.E + c.shared), active: p.expert * (c.topk + c.shared) }, L));
      }
      out.push(Object.assign({ id: `r2_${l}`, kind: "add", label: "Residual +", fn: "h_out = h_mid + ffn", shape: sh([c.d]), params: 0 }, L));
      if (taps.indexOf(l) >= 0) out.push(Object.assign({ id: `t${taps.indexOf(l) + 1}`, kind: "tap", label: `TAP-${taps.indexOf(l) + 1}`, fn: "p_k = softmax(RMSNorm(h) W_head), c_k = σ(h·w)", shape: sh([c.d, c.V]) + " shared", params: p.tapHead }, L));
      if (l === loop[1]) out.push(Object.assign({ id: "halt", kind: "halt", label: "Halting head", fn: "p_halt = σ(h·w_h)", shape: sh([c.d, 1]), params: c.d + 1 }, L));
      if (l === ver) out.push(Object.assign({ id: "ver", kind: "verifier", label: "Verifier tap", fn: "risk = σ(RMSNorm(h)·w_v)", shape: sh([c.d, 1]), params: 2 * c.d + 1 }, L));
    }
    out.push({ id: "final", kind: "head", label: "Final norm + head", fn: "softmax(RMSNorm(h) W_head)", shape: sh([c.d, c.V]), params: p.head + c.d, l: c.L + 1 });
    out.push({ id: "mtp", kind: "mtp", label: `${c.mtp} MTP heads`, fn: "predict t+2, t+3", shape: `${c.mtp} dense blocks`, params: c.mtp * (p.att + p.dense + 2 * c.d * c.d), l: c.L + 1 });
    return { nodes: out, taps, loop, ver };
  }
  const fmt = (v, u = "") => { const a = Math.abs(v); return (a >= 1e12 ? (v / 1e12).toFixed(2) + "T" : a >= 1e9 ? (v / 1e9).toFixed(2) + "B" : a >= 1e6 ? (v / 1e6).toFixed(2) + "M" : a >= 1e3 ? (v / 1e3).toFixed(1) + "k" : String(Math.round(v))) + u; };
  const bytes = v => (v >= 2 ** 30 ? (v / 2 ** 30).toFixed(2) + " GiB" : v >= 2 ** 20 ? (v / 2 ** 20).toFixed(1) + " MiB" : v >= 1024 ? (v / 1024).toFixed(1) + " KiB" : v + " B");
  root.CSPEC = { GIANT, TWIN, MINI, PATTERN, kinds, pieces, count, cache, flops, training, nodes, fmt, bytes };
  if (typeof module === "object" && module.exports) module.exports = root.CSPEC;
})(typeof window !== "undefined" ? window : globalThis);
