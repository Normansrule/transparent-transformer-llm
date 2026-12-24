/*
 * trace.js - one forward pass of the lesson model, as a list of named tensors with their equations.
 * The backbone of the Tensor Inspector: every arrow in a diagram points at one of these tensors.
 *
 *   const tr = Trace.run("What is the weather in Los Angeles?");
 *   tr.ops        -> [{ id, stage, label, shape, data, eq, from, rows, cols, note }]
 *   tr.byId[id]   -> the same op
 *   tr.check      -> largest difference between this file's own arithmetic and engine.js (should be ~1e-6)
 *
 * Every number comes from engine.js running the real weights in model.js (the same model as the Python package).
 * Notation follows design/NOTATION.md: rows are token positions, columns are features; x W, not W x.
 */
(function (root) {
  "use strict";
  function run(prompt, o = {}) {
    const E = root.Engine, name = o.model || "aligned", w = E.weights(name), cfg = E.config;
    const D = cfg.d_model, H = cfg.n_heads, HD = D / H, FF = cfg.d_ff, V = cfg.vocab_size, L = cfg.n_layers;
    const text = E.formatPrompt(prompt), ids = E.encode(text).slice(-cfg.context_length), T = ids.length;
    const pieces = ids.map(i => E.piece(i));
    const { logits, cap } = E.forward(w, ids, true);
    const ops = [], byId = {};
    const add = op => { op.rows = op.rows || pieces; ops.push(op); byId[op.id] = op; return op; };
    const slice = (src, T, width, from, n) => { const out = new Float32Array(T * n); for (let t = 0; t < T; t++) for (let k = 0; k < n; k++) out[t * n + k] = src[t * width + from + k]; return out; };

    // ---- stage 1: input text -> bytes
    const bytes = Array.from(new TextEncoder().encode(prompt));
    add({ id: "bytes", stage: "input", label: "Bytes", shape: [bytes.length], data: Float32Array.from(bytes), rows: [prompt],
          cols: Array.from(prompt), eq: "b_i = \\mathrm{UTF8}(c_i) \\in \\{0, \\dots, 255\\}", from: [],
          note: "One whole number per character. This is all the computer receives." });
    // ---- stage 2: tokens
    add({ id: "tokens", stage: "tokens", label: "Token ids", shape: [T], data: Float32Array.from(ids), rows: ["ids"], cols: pieces,
          eq: "t_{1:T} = \\mathrm{BPE}(b_{1:n})", from: ["bytes"],
          note: `Byte-pair encoding merges frequent pairs (${E.nMerges} merges learned). The chat template adds <|user|> and <|assistant|>.` });
    // ---- stage 3: embedding
    const tokRows = new Float32Array(T * D), posRows = new Float32Array(T * D);
    for (let t = 0; t < T; t++) for (let i = 0; i < D; i++) { tokRows[t * D + i] = w["embed.tok"][ids[t] * D + i]; posRows[t * D + i] = w["embed.pos"][t * D + i]; }
    add({ id: "tok_emb", stage: "embedding", label: "Token embeddings", shape: [T, D], data: tokRows, eq: "e_i = W_E[t_i] \\in \\mathbb{R}^{d}", from: ["tokens"],
          note: `Row t_i of the ${V} x ${D} token table W_E.` });
    add({ id: "pos_emb", stage: "embedding", label: "Position embeddings", shape: [T, D], data: posRows, eq: "p_i = W_P[i] \\in \\mathbb{R}^{d}", from: [],
          note: `Row i of the ${cfg.context_length} x ${D} position table W_P.` });
    add({ id: "x0", stage: "embedding", label: "Residual stream, start", shape: [T, D], data: cap.embed, eq: "x^{(0)}_i = e_i + p_i", from: ["tok_emb", "pos_emb"],
          note: "What the first block reads." });
    // ---- stage 4/5: the blocks
    for (let l = 0; l < L; l++) {
      const s = `L${l}.`, prev = l === 0 ? "x0" : `L${l - 1}.x_out`, qkv = cap.qkv[l];
      add({ id: s + "ln1", stage: "block", layer: l, label: `Layer norm 1 (block ${l})`, shape: [T, D], data: cap.ln1[l], from: [prev],
            eq: "\\hat{x}_i = \\gamma \\odot \\frac{x_i - \\mu_i}{\\sqrt{\\sigma_i^2 + \\epsilon}} + \\beta", note: "Each row rescaled to mean 0, spread 1, then by learned gamma and beta." });
      const Q = slice(qkv, T, 3 * D, 0, D), K = slice(qkv, T, 3 * D, D, D), Vv = slice(qkv, T, 3 * D, 2 * D, D);
      add({ id: s + "Q", stage: "attention", layer: l, label: `Queries Q (block ${l})`, shape: [T, D], data: Q, from: [s + "ln1"], eq: "Q = \\hat{X} W_Q + b_Q", note: `${H} heads of ${HD} columns each.` });
      add({ id: s + "K", stage: "attention", layer: l, label: `Keys K (block ${l})`, shape: [T, D], data: K, from: [s + "ln1"], eq: "K = \\hat{X} W_K + b_K", note: `${H} heads of ${HD} columns each.` });
      add({ id: s + "V", stage: "attention", layer: l, label: `Values V (block ${l})`, shape: [T, D], data: Vv, from: [s + "ln1"], eq: "V = \\hat{X} W_V + b_V", note: `${H} heads of ${HD} columns each.` });
      const mixed = new Float32Array(T * D);
      for (let h = 0; h < H; h++) {
        const A = new Float32Array(T * T);
        cap.attention[l][h].forEach((row, i) => row.forEach((a, j) => {
          A[i * T + j] = a;
          if (a) for (let k = 0; k < HD; k++) mixed[i * D + h * HD + k] += a * Vv[j * D + h * HD + k];
        }));
        add({ id: `${s}A${h}`, stage: "attention", layer: l, head: h, label: `Attention weights, head ${h} (block ${l})`, shape: [T, T], data: A, cols: pieces,
              from: [s + "Q", s + "K"], eq: "A^{(h)} = \\mathrm{softmax}\\!\\left(\\frac{Q^{(h)} K^{(h)\\top}}{\\sqrt{d_k}} + M\\right)",
              note: `d_k = ${HD}. M is the causal mask: minus infinity above the diagonal, so no token sees the future.` });
      }
      add({ id: s + "heads", stage: "attention", layer: l, label: `Heads, joined (block ${l})`, shape: [T, D], data: mixed, from: [`${s}A0`, s + "V"],
            eq: "Z = \\big[ A^{(1)} V^{(1)} \\;\\big|\\; \\cdots \\;\\big|\\; A^{(H)} V^{(H)} \\big]", note: "Each head's weighted average of values, side by side." });
      add({ id: s + "attn_out", stage: "attention", layer: l, label: `Attention output (block ${l})`, shape: [T, D], data: cap.attnOut[l], from: [s + "heads"],
            eq: "O = Z W_O + b_O", note: "Mixes the heads back into the stream's width." });
      const xmid = new Float32Array(T * D), base = l === 0 ? cap.embed : cap.stream[l];
      for (let k = 0; k < xmid.length; k++) xmid[k] = base[k] + cap.attnOut[l][k];
      add({ id: s + "x_mid", stage: "block", layer: l, label: `Residual stream after attention (block ${l})`, shape: [T, D], data: xmid, from: [prev, s + "attn_out"],
            eq: "x' = x + O", note: "The residual connection: attention adds to the stream, it does not replace it." });
      add({ id: s + "ln2", stage: "mlp", layer: l, label: `Layer norm 2 (block ${l})`, shape: [T, D], data: cap.ln2[l], from: [s + "x_mid"],
            eq: "\\hat{x}'_i = \\mathrm{LN}(x'_i)", note: "Same recipe as layer norm 1, its own gamma and beta." });
      add({ id: s + "mlp_pre", stage: "mlp", layer: l, label: `MLP, before GELU (block ${l})`, shape: [T, FF], data: cap.mlpPre[l], from: [s + "ln2"],
            eq: "u = \\hat{X}' W_1 + b_1", note: `Widened from ${D} to ${FF} features.` });
      add({ id: s + "mlp_act", stage: "mlp", layer: l, label: `MLP, after GELU (block ${l})`, shape: [T, FF], data: cap.mlpHidden[l], from: [s + "mlp_pre"],
            eq: "\\begin{aligned} g &= \\mathrm{GELU}(u) \\\\ &\\approx \\tfrac{1}{2} u \\left(1 + \\tanh\\!\\big[\\sqrt{2/\\pi}\\,(u + 0.044715\\,u^3)\\big]\\right) \\end{aligned}", note: "Applied to every number on its own." });
      add({ id: s + "mlp_out", stage: "mlp", layer: l, label: `MLP output (block ${l})`, shape: [T, D], data: cap.mlpOut[l], from: [s + "mlp_act"],
            eq: "m = g W_2 + b_2", note: `Back from ${FF} to ${D} features.` });
      add({ id: s + "x_out", stage: "block", layer: l, label: `Residual stream after block ${l}`, shape: [T, D], data: cap.stream[l + 1], from: [s + "x_mid", s + "mlp_out"],
            eq: "x^{(\\ell+1)} = x' + m", note: l === L - 1 ? "The last block's output." : "What the next block reads." });
    }
    // ---- stage 10: the output: final norm, scores over the vocabulary, probabilities
    const last = cap.stream[L], g = w["ln_f.g"], b = w["ln_f.b"], h = new Float32Array(D);
    { let mu = 0, va = 0; for (let i = 0; i < D; i++) mu += last[(T - 1) * D + i]; mu /= D;
      for (let i = 0; i < D; i++) va += (last[(T - 1) * D + i] - mu) ** 2; const sd = Math.sqrt(va / D + 1e-5);
      for (let i = 0; i < D; i++) h[i] = (last[(T - 1) * D + i] - mu) / sd * g[i] + b[i]; }
    const z = new Float32Array(V); let check = 0;
    for (let v = 0; v < V; v++) { let s = 0; for (let i = 0; i < D; i++) s += h[i] * w["embed.tok"][v * D + i]; z[v] = s; check = Math.max(check, Math.abs(s - logits[v])); }
    const vocab = Array.from({ length: V }, (_, v) => E.piece(v));
    add({ id: "h_final", stage: "output", label: "Final layer norm, last position", shape: [D], data: h, rows: [pieces[T - 1]], from: [`L${L - 1}.x_out`],
          eq: "h = \\mathrm{LN}_f\\big(x^{(L)}_T\\big)", note: "Only the last position predicts the next token." });
    add({ id: "logits", stage: "output", label: "Scores (logits)", shape: [V], data: z, rows: ["scores"], cols: vocab, from: ["h_final"],
          eq: "z = h\\, W_E^{\\top} \\in \\mathbb{R}^{|\\mathcal{V}|}", note: "Weight tying: the same token table, used in reverse." });
    const temp = o.temperature ?? 1, mx = Math.max(...z), p = new Float32Array(V); let Z = 0;
    for (let v = 0; v < V; v++) { p[v] = Math.exp((z[v] - mx) / temp); Z += p[v]; }
    for (let v = 0; v < V; v++) p[v] /= Z;
    add({ id: "probs", stage: "sampling", label: "Probabilities", shape: [V], data: p, rows: ["p"], cols: vocab, from: ["logits"],
          eq: `p_v = \\frac{\\exp(z_v / \\tau)}{\\sum_{u} \\exp(z_u / \\tau)}, \\quad \\tau = ${temp}`, note: "Softmax with temperature tau." });
    const top = Array.from(p.keys()).sort((a, c) => p[c] - p[a]).slice(0, 10).map(v => ({ id: v, piece: vocab[v], p: p[v], z: z[v] }));
    return { prompt, text, ids, pieces, T, D, H, HD, FF, V, L, ops, byId, top, check, vocab };
  }


  // Independent re-derivation: recompute every op from the weights in float64 with plain loops
  // (no engine.js arithmetic reused) and report the largest gap per op. The inspector shows this as a green tick.
  function verify(tr, name = "aligned") {
    const E = root.Engine, w = E.weights(name), { T, D, H, HD, FF, L } = tr, out = {};
    const get = id => tr.byId[id].data;
    const gap = (id, ref) => { const a = get(id); let m = 0; for (let k = 0; k < a.length; k++) m = Math.max(m, Math.abs(a[k] - ref[k])); out[id] = m; };
    const lin = (x, n, W, b, nin, nout) => { const y = new Float64Array(n * nout); for (let t = 0; t < n; t++) for (let j = 0; j < nout; j++) { let s = b[j]; for (let i = 0; i < nin; i++) s += x[t * nin + i] * W[i * nout + j]; y[t * nout + j] = s; } return y; };
    const ln = (x, g, b) => { const y = new Float64Array(T * D); for (let t = 0; t < T; t++) { let mu = 0; for (let i = 0; i < D; i++) mu += x[t * D + i]; mu /= D; let va = 0; for (let i = 0; i < D; i++) va += (x[t * D + i] - mu) ** 2; const sd = Math.sqrt(va / D + 1e-5); for (let i = 0; i < D; i++) y[t * D + i] = (x[t * D + i] - mu) / sd * g[i] + b[i]; } return y; };
    let x = new Float64Array(T * D);
    for (let t = 0; t < T; t++) for (let i = 0; i < D; i++) x[t * D + i] = w["embed.tok"][tr.ids[t] * D + i] + w["embed.pos"][t * D + i];
    gap("x0", x);
    for (let l = 0; l < L; l++) {
      const p = `block${l}.`, s = `L${l}.`;
      const n1 = ln(x, w[p + "ln1.g"], w[p + "ln1.b"]); gap(s + "ln1", n1);
      const qkv = lin(n1, T, w[p + "attn.qkv.W"], w[p + "attn.qkv.b"], D, 3 * D);
      const part = o => { const r = new Float64Array(T * D); for (let t = 0; t < T; t++) for (let k = 0; k < D; k++) r[t * D + k] = qkv[t * 3 * D + o + k]; return r; };
      const Q = part(0), K = part(D), Vv = part(2 * D); gap(s + "Q", Q); gap(s + "K", K); gap(s + "V", Vv);
      const Z = new Float64Array(T * D);
      for (let h = 0; h < H; h++) {
        const A = new Float64Array(T * T);
        for (let i = 0; i < T; i++) {
          const sc = []; for (let j = 0; j < T; j++) { if (j > i) { sc.push(-Infinity); continue; } let d = 0; for (let k = 0; k < HD; k++) d += Q[i * D + h * HD + k] * K[j * D + h * HD + k]; sc.push(d / Math.sqrt(HD)); }
          const m = Math.max(...sc), e = sc.map(v => Math.exp(v - m)), z = e.reduce((a, b) => a + b, 0);
          for (let j = 0; j < T; j++) { A[i * T + j] = e[j] / z; for (let k = 0; k < HD; k++) Z[i * D + h * HD + k] += A[i * T + j] * Vv[j * D + h * HD + k]; }
        }
        gap(`${s}A${h}`, A);
      }
      gap(s + "heads", Z);
      const O = lin(Z, T, w[p + "attn.proj.W"], w[p + "attn.proj.b"], D, D); gap(s + "attn_out", O);
      x = x.map((v, k) => v + O[k]); gap(s + "x_mid", x);
      const n2 = ln(x, w[p + "ln2.g"], w[p + "ln2.b"]); gap(s + "ln2", n2);
      const u = lin(n2, T, w[p + "mlp.up.W"], w[p + "mlp.up.b"], D, FF); gap(s + "mlp_pre", u);
      const g = u.map(v => 0.5 * v * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (v + 0.044715 * v ** 3)))); gap(s + "mlp_act", g);
      const m = lin(g, T, w[p + "mlp.down.W"], w[p + "mlp.down.b"], FF, D); gap(s + "mlp_out", m);
      x = x.map((v, k) => v + m[k]); gap(s + "x_out", x);
    }
    let worst = 0; for (const k in out) worst = Math.max(worst, out[k]);
    return { perOp: out, worst };
  }

  // small helpers every concept uses
  function stats(data) {
    let mn = Infinity, mx = -Infinity, s = 0, s2 = 0;
    for (const v of data) { if (v < mn) mn = v; if (v > mx) mx = v; s += v; s2 += v * v; }
    const n = data.length, mean = s / n;
    return { min: mn, max: mx, mean, std: Math.sqrt(Math.max(0, s2 / n - mean * mean)), n };
  }
  const fmt = (v, d = 3) => (Math.abs(v) >= 1000 ? v.toExponential(2) : v.toFixed(d)).replace(/^-0\.0+$/, "0.000");
  root.Trace = { run, verify, stats, fmt };
})(typeof window !== "undefined" ? window : globalThis);
