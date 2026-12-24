/* Track C: every step of a small language model. One line of text is turned into numbers (characters, bytes or byte
   pair encoding), runs forward through two stacked transformer blocks to log-probabilities and a loss, runs backward
   to a gradient for every weight, takes a gradient descent step, and is decoded back to text token by token. Every
   value comes from js/slm.js, the twin of transparent_transformer/tiny_lm.py, run on the shipped weights. */
(function () {
  "use strict";
  const $ = s => document.querySelector(s), $$ = s => Array.from(document.querySelectorAll(s));
  const SLM = window.SLM, M = window.MUI, X = JSON.parse($("#lm-data").textContent);
  const { f, tf, tn, esc } = M;
  const ENC_NAME = { char: "characters", byte: "bytes", bpe: "byte pair encoding (BPE)" };
  const S = { enc: "char", wt: "trained", line: 0, t: null, c: 0, head: 0, view: "lookup", lr: 1, P: null, steps: 0 };
  const vis = p => p.replace(/ /g, "␣").replace(/\n/g, "↵");
  const pm = (A, d = 3) => `\\begin{bmatrix}${(Array.isArray(A[0]) ? A : [A]).map(r => r.map(v => tn(v, d)).join(" & ")).join(" \\\\ ")}\\end{bmatrix}`;
  const hex = b => b.toString(16).toUpperCase().padStart(2, "0");
  const norm = A => Math.sqrt((Array.isArray(A[0]) ? A.flat() : A).reduce((s, v) => s + v * v, 0));

  let R = null;
  function compute() {
    const m = SLM.load(S.enc), tok = m.tok, cfg = m.cfg, line = m.lines[S.line], ids = tok.encode(line);
    const P = S.P || m[S.wt], inp = ids.slice(0, -1), tg = ids.slice(1);
    const C = SLM.forward(P, inp, cfg), G = SLM.backward(P, C, tg, cfg);
    const q = line.indexOf("?"), qTok = tok.decode(inp.slice(0, 1)).length ? inp.findIndex((_, i) => tok.decode(inp.slice(0, i + 1)).includes("?")) : 0;
    if (S.t === null || S.t >= inp.length) S.t = Math.max(0, qTok);
    R = { m, tok, cfg, line, ids, inp, tg, P, C, G, loss: SLM.loss(C, tg), T: inp.length, labels: inp.map((id, i) => `${i}: ${vis(tok.pieces[id])}`), q };
  }
  const piece = id => vis(R.tok.pieces[id]);

  // ------------------------------------------------------------------ the strip of stations
  const STATIONS = ["text", "encode", "embed", "block 1", "block 2", "final norm", "logits", "log-softmax", "loss", "update", "decode"];
  function strip(st) {
    const on = st.station, back = st.kind === "back";
    $("#lm-strip").innerHTML = STATIONS.map((s, i) => `<li class="${i === on ? "on" : ""}${back && i >= on && i <= 8 ? " back" : ""}${!back && i < on ? " past" : ""}"><span>${s}</span></li>`).join("");
  }

  // ------------------------------------------------------------------ shared bits
  const mats = [];
  function mx(title, A, o = {}) {
    const id = ident(A);                                              // a forward matrix: every cell can be traced back
    if (id && window.WHY) o = Object.assign({}, o, { why: (r, c) => trace(id, r, c) });
    mats.push({ title, A, o }); return `<div class="lm-mx" data-mx="${mats.length - 1}"></div>`;
  }

  // ------------------------------------------------------------------ trace any number back to the raw bytes
  // ident: which forward value a matrix is (the walk passes the very arrays SLM.forward made)
  const BLOCK_KEYS = ["x_out", "x_mid", "n1", "qkv", "mix", "proj", "n2", "pre", "up", "down"];
  function ident(A) {
    const C = R.C;
    for (const k of ["tok", "pos", "x0", "hf", "logits", "logp"]) if (A === C[k]) return { name: k };
    for (let l = C.blocks.length - 1; l >= 0; l--) {
      const B = C.blocks[l];
      for (const k of BLOCK_KEYS) if (A === B[k]) return { name: k, l };
      for (let h = 0; h < B.scores.length; h++) { if (A === B.scores[h]) return { name: "scores", l, h }; if (A === B.att[h]) return { name: "att", l, h }; }
    }
    return null;
  }
  const stepOf = (title, l) => STEPS.findIndex(s => s.title === title && (l === undefined || s.block === l));
  const goTo = (k, r, c, h) => () => { S.t = r; S.c = c; if (h !== undefined) S.head = h; walk.go(k); const el = document.querySelector("#lm-step"); if (el) el.scrollIntoView({ block: "start", behavior: M.reduce() ? "auto" : "smooth" }); };
  const STEP = { tok: "Token embedding", pos: "Position embedding, and the sum", ln1: "Layer norm 1", qkv: "Queries, keys and values", scores: "Attention scores and the causal mask",
    att: "Softmax: attention weights", mix: "Mix the values, project, add back", up: "Layer norm 2, multi-layer perceptron up and GELU", down: "Multi-layer perceptron down, add back",
    lnf: "Final layer norm", logits: "Logits: a score for every token", logp: "Log-softmax: log-probabilities", enc: "Encode: text to token ids", text: "The input text" };
  // each source opens its own recipe in the trace panel (spec), or jumps the walk to the step that made it (go)
  const from = (label, step, l, r, c, h, id) => ({ label, go: goTo(stepOf(STEP[step], l), r, c, h), spec: id ? () => trace(id, r, c) : undefined });
  // where a block's input came from: block 1 reads x0, block 2 reads block 1's output
  const streamIn = (l, r, c) => (l === 0 ? from(`x₀[${r}, ${c + 1}], the embeddings summed`, "pos", undefined, r, c, undefined, { name: "x0" }) : from(`block 1's output [${r}, ${c + 1}]`, "down", 0, r, c, undefined, { name: "down", l: 0 }));
  function lnSpec(x, cache, g, b, out, r, c, name, src, fromX) {
    return { title: `${name}[${r}, ${c + 1}]`, value: f(out[r][c], 4), shape: `one number of a T × 16 matrix (T = ${R.T})`,
      eq: String.raw`${name}_{${r},${c + 1}} = \frac{x_{${r},${c + 1}} - \mu_{${r}}}{\sigma_{${r}}}\, g_{${c + 1}} + b_{${c + 1}} = \frac{${tn(x[r][c], 4)} - ${tf(cache.mu[r], 4)}}{${tn(cache.sd[r], 4)}} \times ${tf(g[c], 4)} + ${tf(b[c], 4)} = ${tn(out[r][c], 4)}`,
      note: `μ and σ are the mean and spread of all 16 numbers of row ${r}, so every number of that row takes part. g and b are learned weights.`,
      from: [fromX], src };
  }
  function trace(id, r, c) {
    const C = R.C, P = R.P, B = id.l !== undefined ? C.blocks[id.l] : null, p = `block${id.l}.`, tokId = R.inp[r], pc = `“${piece(tokId)}”`;
    const bytes = R.tok.bytesOf ? R.tok.bytesOf(tokId) : null;
    switch (id.name) {
      case "tok": return { title: `e[${r}, ${c + 1}]`, value: f(C.tok[r][c], 4), shape: "row id of E, which is vocabulary × 16",
        eq: String.raw`e_{${r},${c + 1}} = E[\,\text{id}_{${r}},\ ${c + 1}\,] = E[\,${tokId},\ ${c + 1}\,] = ${tn(C.tok[r][c], 4)}`,
        note: `Token ${r} is ${esc(pc)}, id ${tokId}${bytes ? `, made of the byte${bytes.length > 1 ? "s" : ""} ${bytes.map(hex).join(" ")} of the raw text` : ""}. The number itself is a learned weight: training put it there.`,
        from: [from(`the token id ${tokId}, from the encoding`, "enc", undefined, r, c), from(`the raw text${bytes ? ` (bytes ${bytes.map(hex).join(" ")})` : ""}`, "text", undefined, r, c)], src: 'slm.js forward: P["embed.tok"][id]' };
      case "pos": return { title: `p[${r}, ${c + 1}]`, value: f(C.pos[r][c], 4), shape: "row r of P, which is 32 × 16", eq: String.raw`p_{${r},${c + 1}} = P[\,${r},\ ${c + 1}\,] = ${tn(C.pos[r][c], 4)}`,
        root: `a learned weight for position ${r}; it depends only on where the token sits, not on the text`, src: 'slm.js forward: P["embed.pos"][t]' };
      case "x0": return { title: `x₀[${r}, ${c + 1}]`, value: f(C.x0[r][c], 4), shape: `T × 16 (T = ${R.T})`,
        eq: String.raw`x^{(0)}_{${r},${c + 1}} = e_{${r},${c + 1}} + p_{${r},${c + 1}} = ${tn(C.tok[r][c], 4)} + ${tf(C.pos[r][c], 4)} = ${tn(C.x0[r][c], 4)}`,
        from: [from(`e[${r}, ${c + 1}], the token's row`, "tok", undefined, r, c, undefined, { name: "tok" }), from(`p[${r}, ${c + 1}], the position's row`, "pos", undefined, r, c, undefined, { name: "pos" })], src: "slm.js forward: add(tok, pos)" };
      case "n1": return lnSpec(B.x_in, B.ln1, P[p + "ln1.g"], P[p + "ln1.b"], B.n1, r, c, "n", "slm.js lnFwd (layer norm 1)", streamIn(id.l, r, c));
      case "n2": return lnSpec(B.x_mid, B.ln2, P[p + "ln2.g"], P[p + "ln2.b"], B.n2, r, c, "n'", "slm.js lnFwd (layer norm 2)", from(`the stream after attention [${r}, ${c + 1}]`, "mix", id.l, r, c, undefined, { name: "x_mid", l: id.l }));
      case "hf": return lnSpec(C.blocks[1].x_out, C.lnf, P["ln_f.g"], P["ln_f.b"], C.hf, r, c, "h", "slm.js lnFwd (final layer norm)", from(`block 2's output [${r}, ${c + 1}]`, "down", 1, r, c, undefined, { name: "down", l: 1 }));
      case "qkv": { const W = P[p + "attn.qkv.W"], b = P[p + "attn.qkv.b"], part = ["q", "k", "v"][Math.floor(c / 16)];
        return { title: `${part}[${r}, ${(c % 16) + 1}], block ${id.l + 1}`, value: f(B.qkv[r][c], 4), shape: "T × 48: queries, keys and values side by side",
          eq: M.dotTex(B.n1[r], colOf(W, c), { bias: b[c], lhs: `${part}_{${r},${(c % 16) + 1}}`, out: B.qkv[r][c], d: 3 }),
          note: "16 products of the layer-normed row with one column of W_qkv (learned), plus a learned bias.",
          from: [from(`the layer-normed number n[${r}, ${(c % 16) + 1}] of block ${id.l + 1} (one of 16 in the sum)`, "ln1", id.l, r, c % 16, undefined, { name: "n1", l: id.l })], src: "slm.js forward: mm(n1, W_qkv) + b" }; }
      case "scores": { const h = id.h, a = h * 8, j = c;
        if (j > r) return { title: `s[${r}, ${j}], head ${h + 1}`, value: "−∞", shape: "T × T", eq: String.raw`s_{${r},${j}} = -\infty \quad (${j} > ${r})`, root: "the causal mask: position " + j + " comes after " + r + ", so it is hidden, not computed", src: "slm.js forward: the causal mask" };
        const q = B.q[r].slice(a, a + 8), k = B.k[j].slice(a, a + 8);
        return { title: `s[${r}, ${j}], head ${h + 1}`, value: f(B.scores[h][r][j], 4), shape: "T × T, one map per head",
          eq: String.raw`s_{${r},${j}} = \frac{\mathbf{q}_{${r}} \cdot \mathbf{k}_{${j}}}{\sqrt{8}} = \frac{${q.map((v, i) => `${tf(v)} \\times ${tf(k[i])}`).join(" + ")}}{${tn(Math.sqrt(8))}} = ${tn(B.scores[h][r][j], 4)}`,
          from: [from(`query of token ${r}, head ${h + 1}`, "qkv", id.l, r, a, undefined, { name: "qkv", l: id.l }), from(`key of token ${j}, head ${h + 1}`, "qkv", id.l, j, 16 + a, undefined, { name: "qkv", l: id.l })], src: "slm.js forward: q·k / √8" }; }
      case "att": { const h = id.h, j = c, s = B.scores[h][r].slice(0, r + 1), m = Math.max(...s), z = s.reduce((t, v) => t + Math.exp(v - m), 0);
        if (j > r) return { title: `A[${r}, ${j}], head ${h + 1}`, value: "0", shape: "T × T", eq: String.raw`A_{${r},${j}} = e^{-\infty} / \cdots = 0`, root: "the causal mask", src: "slm.js forward" };
        return { title: `A[${r}, ${j}], head ${h + 1}`, value: f(B.att[h][r][j], 4), shape: "T × T; each row adds up to 1",
          eq: String.raw`A_{${r},${j}} = \frac{e^{s_{${r},${j}} - \max}}{\sum_{m \le ${r}} e^{s_{${r},m} - \max}} = \frac{e^{${tn(s[j] - m, 4)}}}{${tn(z, 4)}} = ${tn(B.att[h][r][j], 4)}`,
          note: `Every score of row ${r} up to position ${r} is in the sum, so they all shape this one weight.`,
          from: [from(`the score s[${r}, ${j}]`, "scores", id.l, r, j, h, { name: "scores", l: id.l, h })], src: "slm.js forward: softmax over row " + r }; }
      case "mix": { const h = c < 8 ? 0 : 1, A = B.att[h], vcol = B.v.slice(0, r + 1).map(x => x[c]);
        return { title: `y[${r}, ${c + 1}], block ${id.l + 1}`, value: f(B.mix[r][c], 4), shape: "T × 16: the two heads' 8 columns side by side",
          eq: M.dotTex(A[r].slice(0, r + 1), vcol, { lhs: `y_{${r},${c + 1}}`, out: B.mix[r][c] }),
          from: [from(`the attention weights of row ${r}, head ${h + 1}`, "att", id.l, r, 0, h, { name: "att", l: id.l, h }), from(`the values, column ${c + 1}`, "qkv", id.l, r, 32 + c, undefined, { name: "qkv", l: id.l })], src: "slm.js forward: A V" }; }
      case "proj": { const W = P[p + "attn.proj.W"], b = P[p + "attn.proj.b"];
        return { title: `attn[${r}, ${c + 1}], block ${id.l + 1}`, value: f(B.proj[r][c], 4), shape: "T × 16", eq: M.dotTex(B.mix[r], colOf(W, c), { bias: b[c], lhs: `\\mathrm{attn}_{${r},${c + 1}}`, out: B.proj[r][c] }),
          from: [from(`the mixed heads, row ${r}`, "mix", id.l, r, c, undefined, { name: "mix", l: id.l })], src: "slm.js forward: mm(mix, W_o) + b" }; }
      case "x_mid": return { title: `x_mid[${r}, ${c + 1}], block ${id.l + 1}`, value: f(B.x_mid[r][c], 4), shape: "T × 16",
        eq: String.raw`x^{\text{mid}}_{${r},${c + 1}} = x_{${r},${c + 1}} + \mathrm{attn}_{${r},${c + 1}} = ${tn(B.x_in[r][c], 4)} + ${tf(B.proj[r][c], 4)} = ${tn(B.x_mid[r][c], 4)}`,
        note: "The residual connection: attention only adds a change to the stream.",
        from: [streamIn(id.l, r, c), from(`attention's output [${r}, ${c + 1}]`, "mix", id.l, r, c, undefined, { name: "proj", l: id.l })], src: "slm.js forward: add(x, proj)" };
      case "pre": case "up": { const W = P[p + "mlp.up.W"], b = P[p + "mlp.up.b"], z = B.pre[r][c];
        const sp = { title: `u[${r}, ${c + 1}], block ${id.l + 1}`, value: f(z, 4), shape: "T × 64 neurons", eq: M.dotTex(B.n2[r], colOf(W, c), { bias: b[c], lhs: `u_{${r},${c + 1}}`, out: z }),
          from: [from(`the layer-normed number n'[${r}, ${(c % 16) + 1}] (layer norm 2)`, "up", id.l, r, c % 16, undefined, { name: "n2", l: id.l })], src: "slm.js forward: mm(n2, W_up) + b" };
        if (id.name === "pre") return sp;
        return { title: `GELU(u)[${r}, ${c + 1}], block ${id.l + 1}`, value: f(B.up[r][c], 4), shape: "T × 64 neurons",
          eq: String.raw`\mathrm{GELU}(${tn(z, 4)}) = \tfrac12 \times ${tf(z, 4)} \times \big(1 + \tanh(${tn(Math.sqrt(2 / Math.PI) * (z + 0.044715 * z ** 3), 4)})\big) = ${tn(B.up[r][c], 4)}`,
          from: [{ label: `the neuron's input u[${r}, ${c + 1}] = ${f(z, 4)}`, spec: sp }], src: "slm.js gelu" }; }
      case "down": { const W = P[p + "mlp.down.W"], b = P[p + "mlp.down.b"];
        return { title: `x_out[${r}, ${c + 1}], block ${id.l + 1}`, value: f(B.x_out[r][c], 4), shape: "T × 16",
          eq: String.raw`x^{\text{out}}_{${r},${c + 1}} = x^{\text{mid}}_{${r},${c + 1}} + m_{${r},${c + 1}} = ${tn(B.x_mid[r][c], 4)} + ${tf(B.down[r][c], 4)} = ${tn(B.x_out[r][c], 4)}`,
          note: `m is the MLP's output: all 64 neurons of row ${r} times column ${c + 1} of W_down, plus a bias (${f(b[c], 4)}).`,
          from: [from(`the stream after attention [${r}, ${c + 1}]`, "mix", id.l, r, c, undefined, { name: "x_mid", l: id.l }), from(`the 64 neurons of row ${r}`, "up", id.l, r, 0, undefined, { name: "up", l: id.l })], src: "slm.js forward: x_mid + mm(GELU(u), W_down) + b" }; }
      case "x_out": return trace({ name: "down", l: id.l }, r, c);
      case "logits": { const E = P["embed.tok"], v = c;
        return { title: `ℓ[${r}, token ${v} “${piece(v)}”]`, value: f(C.logits[r][v], 4), shape: `T × ${E.length}: a score for every token in the vocabulary`,
          eq: M.dotTex(C.hf[r], E[v], { lhs: `\\ell_{${r},${v}}`, out: C.logits[r][v] }),
          note: `The final row h of position ${r} times row ${v} of the same E the input used (tied weights).`,
          from: [from(`the final row h[${r}]`, "lnf", undefined, r, 0, undefined, { name: "hf" }), from(`token ${v}'s embedding row`, "tok", undefined, r, 0)], src: "slm.js forward: mm(hf, Eᵀ)" }; }
      case "logp": return { title: `log p[${r}, token ${c} “${piece(c)}”]`, value: f(C.logp[r][c], 4), shape: "T × vocabulary",
        eq: String.raw`\log p_{${r}}(${c}) = \ell_{${r},${c}} - \mathrm{lse}_{${r}} = ${tn(C.logits[r][c], 4)} - ${tf(C.lse[r], 4)} = ${tn(C.logp[r][c], 4)} \quad (p = ${(100 * Math.exp(C.logp[r][c])).toFixed(2)}\%)`,
        from: [from(`the score ℓ[${r}, ${c}]`, "logits", undefined, r, c, undefined, { name: "logits" })], src: "slm.js forward: logits − log-sum-exp" };
    }
    return null;
  }
  const tRow = o => ({ rowLabels: R.labels, row: S.t, sel: [S.t, Math.min(S.c, o - 1)], onPick: (r, c) => { S.t = r; S.c = c; show(walk.k, true); } });
  const dimLabels = n => Array.from({ length: n }, (_, i) => `dim ${i + 1}`);
  const vocabLabels = () => R.tok.pieces.map((p, i) => `${i} “${vis(p)}”`);
  const card = (title, html) => `<section class="ns-card"><h4>${title}</h4>${html}</section>`;
  const tokChips = (ids, hi, o = {}) => `<span class="mx-chips">${ids.map((id, i) => `<button type="button" class="mx-chip lm-tok${i === hi ? " on" : ""}" data-t="${o.noPick ? "" : i}"${o.noPick ? " disabled" : ""}><small>${o.pos === false ? "" : i + " · "}id ${id}</small>${esc(piece(id))}</button>`).join("")}</span>`;
  // a long dot product: the biggest terms, then the rest summed
  function dotTop(a, b, o = {}) {
    const terms = a.map((v, i) => [i, v * b[i]]).sort((x, y) => Math.abs(y[1]) - Math.abs(x[1])), keep = o.keep || 6;
    if (a.length <= (o.all || 16)) return M.dotTex(a, b, o);
    const shown = terms.slice(0, keep).sort((x, y) => x[0] - y[0]), rest = terms.slice(keep).reduce((s, x) => s + x[1], 0);
    return `${o.lhs ? o.lhs + " = " : ""}${shown.map(([i]) => `${tf(a[i])} \\times ${tf(b[i])}`).join(" + ")} + \\underbrace{\\cdots}_{${a.length - keep}\\text{ smaller terms: } ${tn(rest)}}${o.bias !== undefined ? ` + ${tf(o.bias)}` : ""} = ${tn(o.out)}`;
  }
  const colOf = (A, c) => A.map(r => r[c]);

  // ------------------------------------------------------------------ the steps
  const STEPS = [];
  const add = (group, kind, station, title, fn, extra = {}) => STEPS.push(Object.assign({ group, kind, station, title, fn }, extra));
  add("Encode", "enc", 0, "The input text", stText);
  add("Encode", "enc", 1, "Encode: text to token ids", stEncode);
  add("Encode", "enc", 1, "Inputs and targets", stTargets);
  add("Embed", "fwd", 2, "Token embedding", stTok);
  add("Embed", "fwd", 2, "Position embedding, and the sum", stPos);
  for (const l of [0, 1]) {
    const g = `Block ${l + 1}`, s = 3 + l;
    add(g, "fwd", s, "Layer norm 1", () => stLN(l, 1), { block: l });
    add(g, "fwd", s, "Queries, keys and values", () => stQKV(l), { block: l });
    add(g, "fwd", s, "Attention scores and the causal mask", () => stScores(l), { block: l });
    add(g, "fwd", s, "Softmax: attention weights", () => stSoft(l), { block: l });
    add(g, "fwd", s, "Mix the values, project, add back", () => stMix(l), { block: l });
    add(g, "fwd", s, "Layer norm 2, multi-layer perceptron up and GELU", () => stUp(l), { block: l });
    add(g, "fwd", s, "Multi-layer perceptron down, add back", () => stDown(l), { block: l });
  }
  add("Output", "out", 5, "Final layer norm", stLNf);
  add("Output", "out", 6, "Logits: a score for every token", stLogits);
  add("Output", "out", 7, "Log-softmax: log-probabilities", stLogSoft);
  add("Output", "err", 8, "The loss", stLoss);
  add("Backward", "back", 8, "Backward: from the loss to the logits", stB0);
  add("Backward", "back", 5, "Backward: through the final layer norm", stBLN);
  for (const l of [1, 0]) {
    add("Backward", "back", 3 + l, `Backward: block ${l + 1}, the multi-layer perceptron`, () => stBMLP(l));
    add("Backward", "back", 3 + l, `Backward: block ${l + 1}, attention`, () => stBAtt(l));
  }
  add("Backward", "back", 2, "Backward: into the embeddings", stBEmb);
  add("Learn", "learn", 9, "One gradient descent step", stStep);
  add("Decode", "out", 10, "Decode: from log-probabilities back to text", stDecode);

  function stText() {
    const chars = Array.from(R.line), enc = new TextEncoder();
    return `<p>The model learned eight short lines of made-up weather. Here is line ${S.line + 1}. Before it can do anything, the text must become numbers. Every character is stored as one or more <b>bytes</b> (UTF-8): plain letters take one, “ã” takes two.</p>
      ${card(`“${esc(vis(R.line))}”, character by character`, `<span class="mx-chips">${chars.map(ch => `<span class="mx-chip"><small>${Array.from(enc.encode(ch)).map(hex).join(" ")}</small>${esc(vis(ch))}</span>`).join("")}</span>
      <p class="small">${chars.length} characters, ${enc.encode(R.line).length} bytes. ↵ is the line break that ends every line; ␣ is a space.</p>`)}`;
  }
  function stEncode() {
    const tok = R.tok, kinds = ["char", "byte", "bpe"], counts = kinds.map(k => SLM.load(k).tok.encode(R.line).length);
    let h = `<p>Three ways to cut text into tokens. Choose one with the buttons above; each has its own model, trained the same way. Fewer, bigger tokens mean shorter sequences but a bigger vocabulary.</p>
      ${card("This line in each encoding", `<div class="tbl-wrap" tabindex="0" role="group" aria-label="Table; scroll sideways if it is cut off"><table class="tbl"><thead><tr><th>encoding</th><th>vocabulary</th><th>tokens in this line</th></tr></thead><tbody>${kinds.map((k, i) => `<tr${k === S.enc ? ' class="on"' : ""}><td>${ENC_NAME[k]}</td><td>${SLM.load(k).tok.size}</td><td>${counts[i]}</td></tr>`).join("")}</tbody></table></div>`)}`;
    if (S.enc === "char") h += card(`Characters: the ${tok.size} characters that appear in the lines, each with its id`, `<span class="mx-chips">${tok.chars.map((c, i) => `<span class="mx-chip"><small>${i}</small>${esc(vis(c))}</span>`).join("")}</span><p class="small">A character the model never saw has no id: characters only work on text like the training text.</p>`);
    else if (S.enc === "byte") h += card("Bytes: the id is the byte's value, 0 to 255", `<p>So every text can be encoded, in any language, with a vocabulary of 256. “ã” is the two bytes C3 A3, ids 195 and 163.</p>`);
    else {
      h += card(`Byte pair encoding: start from bytes, then apply the ${tok.merges.length} merges learned from the lines`, tok.words(R.line).map(w => {
        const st = tok.mergeSteps(w);
        return `<ol class="merge-steps">${st.map((s, i) => `<li><span class="n">${i ? `merge ${s.merge + 1}` : "bytes"}</span><span class="tiles">${s.ids.map(id => `<span class="tile${i && s.ids.includes(256 + s.merge) && id === 256 + s.merge ? " new" : ""}"><b>${esc(vis(tok.pieces[id]))}</b><span>${id}</span></span>`).join("")}</span></li>`).join("")}</ol>`;
      }).join("") + `<p class="small">Merges were learned by counting the most frequent neighbouring pair in the eight lines and joining it, 40 times (the same algorithm as the lesson model's 512 merges). Merge 1 is “${esc(vis(tok.pieces[256]))}”.</p>`);
    }
    h += card("The token ids that go in", tokChips(R.ids, -1, { noPick: true }));
    return h;
  }
  function stTargets() {
    return `<p>A language model learns to predict the <b>next</b> token. So the line is used twice: all tokens but the last go in, and the target at each position is the token after it. One line teaches ${R.T} predictions at once. Click a token to follow it through every step below.</p>
      ${card("Inputs (top) and the target each must predict (bottom)", `<div class="lm-pairs">${R.inp.map((id, i) => `<button type="button" class="lm-pair${i === S.t ? " on" : ""}" data-t="${i}"><span>${esc(piece(id))}</span><span class="ar">↓</span><span>${esc(piece(R.tg[i]))}</span><small>${i}</small></button>`).join("")}</div>`)}`;
  }
  function stTok() {
    const t = S.t, id = R.inp[t], E = R.P["embed.tok"], V = E.length, c = S.c % 16;
    let h = `<p>Each token id picks one row of the <b>token embedding</b> matrix E (${V} rows, one per token in the vocabulary; 16 numbers each). These 16 numbers are what the network learns about the token. Two ways to say the same thing: look up row ${id}, or multiply a <b>one-hot</b> vector (all zeros except a 1 at position ${id}) by E. Switch between them with the buttons above.</p>`;
    if (S.view === "lookup") h += M.tex(String.raw`\mathbf{e}_t = E[\,\text{id}_t\,] = E[\,${id}\,] = ${pm(E[id])}`);
    else {
      h += M.tex(String.raw`\mathbf{e}_t = \mathrm{onehot}(${id})\, E, \qquad \mathrm{onehot}(${id}) = [\,\underbrace{0, 0, \ldots, 0}_{${id}},\, 1,\, \underbrace{0, \ldots, 0}_{${V - id - 1}}\,] \quad (1 \times ${V})`);
      h += card(`Column ${c + 1} of the product, every term`, M.tex(`e_{t,${c + 1}} = ` + [0, 1].map(v => `${v === id ? 1 : 0} \\times ${tf(E[v][c])}`).join(" + ") + ` + \\cdots + 1 \\times ${tf(E[id][c])} + \\cdots + 0 \\times ${tf(E[V - 1][c])} = ${tn(E[id][c])}`) +
        `<p class="small">Every term but one is multiplied by 0, so the product is just row ${id}. That is why real models look the row up instead: same answer, ${V}× less work. The one-hot form is how the math is usually written.</p>`);
    }
    h += mx(`The token embedding E (${V} × 16): row ${id} is “${esc(piece(id))}”`, E, { rowLabels: vocabLabels(), colLabels: dimLabels(16), sel: [id, c], max: 14, ch: V > 60 ? 3 : 10, rowNums: true });
    h += mx("Every input token's row, stacked (T × 16)", R.C.tok, Object.assign(tRow(16), { colLabels: dimLabels(16) }));
    return h;
  }
  function stPos() {
    const t = S.t;
    return `<p>Attention by itself does not know the order of the tokens. So each position 0, 1, 2, … has its own learned row too, the <b>position embedding</b>, and the two are added. The result, x₀, is the <b>residual stream</b>: every block reads from it and adds back into it.</p>
      ${M.tex(String.raw`\mathbf{x}^{(0)}_t = E[\text{id}_t] + P[t] = ${pm(R.C.tok[t], 2)} + ${pm(R.C.pos[t], 2)} = ${pm(R.C.x0[t], 2)}`)}
      <div class="ns-two">${mx("Token rows", R.C.tok, tRow(16))}${mx("Position rows", R.C.pos, tRow(16))}</div>
      ${mx("x₀ = token + position (T × 16)", R.C.x0, Object.assign(tRow(16), { colLabels: dimLabels(16) }))}`;
  }
  function lnTex(x, c, g, b, name, nm) {
    const t = S.t, mu = c.mu[t], sd = c.sd[t];
    return card(`Row ${t} (“${esc(piece(R.inp[t]))}”), every number`, M.tex(String.raw`\mu = \tfrac{1}{16}\textstyle\sum_i x_i = ${tn(mu, 4)}, \qquad \sigma^2 = \tfrac{1}{16}\textstyle\sum_i (x_i - \mu)^2 = ${tn(sd * sd - 1e-5, 4)}, \qquad \sqrt{\sigma^2 + 10^{-5}} = ${tn(sd, 4)}`) +
      M.tex(String.raw`\hat{\mathbf{x}} = \frac{\mathbf{x} - \mu}{\sqrt{\sigma^2+\epsilon}} = ${pm(c.xhat[t], 2)}`) + M.tex(String.raw`${nm} = \hat{\mathbf{x}} \odot \mathbf{g} + \mathbf{b} = ${pm(name[t], 2)}`));
  }
  function stLN(l, which) {
    const B = R.C.blocks[l], p = `block${l}.`;
    return `<p>Block ${l + 1} starts by <b>normalising</b> each token's row: shift it so its 16 numbers average 0, scale them so they spread by 1, then apply a learned gain g and bias b. This keeps the numbers in a steady range however deep the stack. The stream itself (x) is left untouched for the residual addition later.</p>
      ${M.tex(String.raw`\mathrm{LN}(\mathbf{x}) = \frac{\mathbf{x} - \mu}{\sqrt{\sigma^2 + \epsilon}} \odot \mathbf{g} + \mathbf{b}, \qquad \epsilon = 10^{-5}`)}
      ${lnTex(B.x_in, B.ln1, R.P[p + "ln1.g"], R.P[p + "ln1.b"], B.n1, "\\mathbf{n}")}
      <div class="ns-two">${mx(`Stream into block ${l + 1}`, B.x_in, tRow(16))}${mx("After layer norm 1", B.n1, tRow(16))}</div>`;
  }
  function stQKV(l) {
    const B = R.C.blocks[l], p = `block${l}.`, W = R.P[p + "attn.qkv.W"], b = R.P[p + "attn.qkv.b"], t = S.t, c = S.c % 48, part = ["query", "key", "value"][Math.floor(c / 16)], hd = (c % 16) < 8 ? 1 : 2;
    return `<p>One matrix product makes three things for every token: a <b>query</b> (what am I looking for?), a <b>key</b> (what do I offer?) and a <b>value</b> (what do I pass on if chosen). W holds all three side by side: 16 rows in, 48 columns out (16 each). Each set of 16 is split into 2 heads of 8.</p>
      ${M.tex(String.raw`[\,Q \mid K \mid V\,] = N W_{qkv} + \mathbf{b}_{qkv} \qquad (T \times 16)(16 \times 48) = T \times 48`)}
      ${card(`Row ${t}, column ${c + 1} (${part}, head ${hd}), every term`, M.tex(M.dotTex(B.n1[t], colOf(W, c), { bias: b[c], lhs: `${part[0]}_{${t},${(c % 16) + 1}}`, out: B.qkv[t][c] })))}
      ${mx(`W_qkv (16 × 48)`, W, { rowLabels: dimLabels(16), colLabels: Array.from({ length: 48 }, (_, i) => `${["q", "k", "v"][Math.floor(i / 16)]}${(i % 16) + 1}`), sel: [0, c], max: 14 })}
      ${mx("Q | K | V for every token (T × 48)", B.qkv, Object.assign(tRow(48), { colLabels: Array.from({ length: 48 }, (_, i) => `${["q", "k", "v"][Math.floor(i / 16)]}${(i % 16) + 1}`) }))}`;
  }
  function headPick() { return `<div class="seg wrap lm-heads" role="group" aria-label="Which head"><span class="seg-l">Head</span>${[0, 1].map(h => `<button type="button" data-head="${h}" aria-pressed="${S.head === h}">${h + 1}</button>`).join("")}</div>`; }
  function stScores(l) {
    const B = R.C.blocks[l], h = S.head, a = h * 8, t = S.t, j = Math.min(S.c, R.T - 1), S_ = B.scores[h];
    const q = B.q[t].slice(a, a + 8), k = B.k[j].slice(a, a + 8);
    const work = j > t ? `<p>Position ${j} comes <b>after</b> position ${t}. A language model may not peek at the future, so the score is set to −∞ (the <b>causal mask</b>). After softmax that becomes exactly 0.</p>`
      : M.tex(String.raw`s_{${t},${j}} = \frac{\mathbf{q}_{${t}} \cdot \mathbf{k}_{${j}}}{\sqrt{8}} = \frac{${q.map((v, i) => `${tf(v)} \\times ${tf(k[i])}`).join(" + ")}}{${tn(Math.sqrt(8))}} = ${tn(S_[t][j])}`);
    return `<p>Each token's query is compared with every token's key by a dot product: a large score means “this one is relevant to me”. Dividing by √8 (the head size) keeps the scores from growing with the size. Row = the token asking, column = the token being looked at. Click a cell.</p>
      ${headPick()}
      ${M.tex(String.raw`S = \frac{Q_h K_h^{\top}}{\sqrt{d_h}}, \qquad S_{tj} = -\infty \text{ for } j > t`)}
      ${card(`Row ${t} (“${esc(piece(R.inp[t]))}”) looks at position ${j} (“${esc(piece(R.inp[j]))}”)`, work)}
      ${mx(`Scores, head ${h + 1} (T × T); the crossed cells are masked`, S_, Object.assign(tRow(R.T), { colLabels: R.labels, sel: [t, j] }))}`;
  }
  function stSoft(l) {
    const B = R.C.blocks[l], h = S.head, t = S.t, s = B.scores[h][t].slice(0, t + 1), mxv = Math.max(...s), e = s.map(v => Math.exp(v - mxv)), z = e.reduce((x, y) => x + y, 0), A = B.att[h];
    return `<p>Softmax turns each row of scores into <b>attention weights</b>: positive, adding to 1 over the tokens so far. Row ${t} shows how token ${t} splits its attention.</p>
      ${headPick()}
      ${M.tex(String.raw`A_{tj} = \frac{e^{S_{tj}}}{\sum_{m \le t} e^{S_{tm}}}`)}
      ${card(`Row ${t}, every number`, M.tex(String.raw`e^{S_{${t},j} - \max} = ${pm(e, 3)}, \quad \textstyle\sum = ${tn(z, 4)}, \quad A_{${t},\cdot} = ${pm(A[t].slice(0, t + 1), 3)}`) +
        `<div class="bars">${A[t].slice(0, t + 1).map((w, j) => `<div class="r${j === t ? " on" : ""}"><span>${j} ${esc(piece(R.inp[j]))}</span><span class="t"><i style="transform:scaleX(${w.toFixed(4)})"></i></span><span class="v">${(100 * w).toFixed(1)}%</span></div>`).join("")}</div>`)}
      ${mx(`Attention weights, head ${h + 1}`, A, Object.assign(tRow(R.T), { colLabels: R.labels, scale: 1 }))}`;
  }
  function stMix(l) {
    const B = R.C.blocks[l], p = `block${l}.`, t = S.t, c = S.c % 16, h = c < 8 ? 0 : 1, A = B.att[h], Wo = R.P[p + "attn.proj.W"], bo = R.P[p + "attn.proj.b"];
    const vcol = B.v.slice(0, t + 1).map(r => r[c]);
    return `<p>Each head adds up the value rows, each weighted by its attention weight. The two heads' 8 numbers sit side by side (16), and one more matrix, W_o, mixes them. That result is <b>added</b> to the stream: the residual connection, so the block only has to learn a change.</p>
      ${M.tex(String.raw`Y_h = A_h V_h, \qquad \mathrm{attn} = [\,Y_1 \mid Y_2\,]\, W_o + \mathbf{b}_o, \qquad \mathbf{x}_{\text{mid}} = \mathbf{x} + \mathrm{attn}`)}
      ${card(`Row ${t}, column ${c + 1} (head ${h + 1}): weights times values`, M.tex(M.dotTex(A[t].slice(0, t + 1), vcol, { lhs: `y_{${t},${c + 1}}`, out: B.mix[t][c] })))}
      ${card(`Row ${t}, column ${c + 1}: project`, M.tex(M.dotTex(B.mix[t], colOf(Wo, c), { bias: bo[c], lhs: `\\mathrm{attn}_{${t},${c + 1}}`, out: B.proj[t][c] })) +
        M.tex(String.raw`x_{\text{mid}} = ${tn(B.x_in[t][c])} + ${tf(B.proj[t][c])} = ${tn(B.x_mid[t][c])}`))}
      <div class="ns-two">${mx("Heads mixed (T × 16)", B.mix, tRow(16))}${mx("After W_o", B.proj, tRow(16))}</div>
      ${mx(`The stream after block ${l + 1}'s attention`, B.x_mid, tRow(16))}`;
  }
  function stUp(l) {
    const B = R.C.blocks[l], p = `block${l}.`, t = S.t, c = S.c % 64, W = R.P[p + "mlp.up.W"], b = R.P[p + "mlp.up.b"], z = B.pre[t][c];
    return `<p>Attention moved information between tokens. The <b>multi-layer perceptron</b> (MLP) now works on each token alone: normalise again, widen 16 numbers to 64 neurons, and bend them with GELU (a smooth ReLU). This is exactly a hidden layer from the network lesson, applied to every token.</p>
      ${M.tex(String.raw`\mathbf{n}_2 = \mathrm{LN}_2(\mathbf{x}_{\text{mid}}), \quad \mathbf{u} = \mathbf{n}_2 W_{\text{up}} + \mathbf{b}_{\text{up}}, \quad \mathrm{GELU}(u) = \tfrac12 u\Big(1 + \tanh\big(\sqrt{2/\pi}\,(u + 0.044715\,u^3)\big)\Big)`)}
      ${card(`Row ${t}, neuron ${c + 1}`, M.tex(M.dotTex(B.n2[t], colOf(W, c), { bias: b[c], lhs: `u_{${t},${c + 1}}`, out: z })) +
        M.tex(String.raw`\mathrm{GELU}(${tn(z)}) = \tfrac12 \times ${tf(z)} \times \big(1 + \tanh(${tn(Math.sqrt(2 / Math.PI) * (z + 0.044715 * z ** 3))})\big) = ${tn(B.up[t][c])}`))}
      ${mx("Layer norm 2 (T × 16)", B.n2, tRow(16))}
      <div class="ns-two">${mx("Before GELU (T × 64)", B.pre, tRow(64))}${mx("After GELU", B.up, tRow(64))}</div>`;
  }
  function stDown(l) {
    const B = R.C.blocks[l], p = `block${l}.`, t = S.t, c = S.c % 16, W = R.P[p + "mlp.down.W"], b = R.P[p + "mlp.down.b"];
    return `<p>The 64 neurons are mapped back down to 16 numbers and added to the stream: the second residual addition. ${l === 0 ? "The stream now goes into block 2, which does all of this again with its own weights: the blocks are <b>stacked</b>, each refining the last one's output." : "That was the last block."}</p>
      ${M.tex(String.raw`\mathbf{x}_{\text{out}} = \mathbf{x}_{\text{mid}} + \mathrm{GELU}(\mathbf{u})\, W_{\text{down}} + \mathbf{b}_{\text{down}}`)}
      ${card(`Row ${t}, column ${c + 1}: all 64 neurons, the largest shown`, M.tex(dotTop(B.up[t], colOf(W, c), { bias: b[c], lhs: `m_{${t},${c + 1}}`, out: B.down[t][c], keep: 8 })) +
        M.tex(String.raw`x_{\text{out}} = ${tn(B.x_mid[t][c])} + ${tf(B.down[t][c])} = ${tn(B.x_out[t][c])}`))}
      <div class="ns-two">${mx("MLP output (T × 16)", B.down, tRow(16))}${mx(`Stream out of block ${l + 1}`, B.x_out, tRow(16))}</div>`;
  }
  function stLNf() {
    return `<p>One last layer norm on the stream, so the scores that follow come from rows of a steady size.</p>
      ${lnTex(R.C.blocks[1].x_out, R.C.lnf, R.P["ln_f.g"], R.P["ln_f.b"], R.C.hf, "\\mathbf{h}")}
      ${mx("h: the final rows (T × 16)", R.C.hf, tRow(16))}`;
  }
  function topk(row, k = 5) { return row.map((v, i) => i).sort((a, b) => row[b] - row[a]).slice(0, k); }
  function stLogits() {
    const t = S.t, h = R.C.hf[t], E = R.P["embed.tok"], V = E.length, top = topk(R.C.logits[t]), v = S.c < V ? S.c : top[0];
    return `<p>To score every token in the vocabulary, the final row is compared with each token's embedding, the same matrix E used at the start (<b>tied weights</b>, as in GPT-2). A large dot product means “this token fits next”. That gives ${V} scores, the <b>logits</b>, at every position.</p>
      ${M.tex(String.raw`\boldsymbol{\ell}_t = \mathbf{h}_t E^{\top} \qquad (1 \times 16)(16 \times ${V}) = 1 \times ${V}`)}
      ${card(`Position ${t}: the score for token ${v} “${esc(piece(v))}”`, M.tex(M.dotTex(h, E[v], { lhs: `\\ell_{${t},${v}}`, out: R.C.logits[t][v] })))}
      ${card(`Position ${t}'s five highest scores`, `<span class="mx-chips">${top.map(i => `<span class="mx-chip${i === R.tg[t] ? " on" : ""}"><small>id ${i}</small>${esc(piece(i))} ${f(R.C.logits[t][i], 2)}</span>`).join("")}</span><p class="small">Ringed: the right next token, “${esc(piece(R.tg[t]))}”.</p>`)}
      ${mx(`Logits (T × ${V}); click a column to work out another token`, R.C.logits, Object.assign(tRow(V), { colLabels: vocabLabels(), max: 8, rowNums: false }))}`;
  }
  function stLogSoft() {
    const t = S.t, row = R.C.logits[t], mxv = Math.max(...row), sum = row.reduce((s, v) => s + Math.exp(v - mxv), 0), lse = R.C.lse[t], top = topk(row);
    return `<p>Scores become <b>log-probabilities</b> by subtracting one number from the whole row: the log of the sum of e to every score (log-sum-exp). Taking e of a log-probability gives the chance; the chances add to 1. Working in logs keeps tiny chances from rounding to 0.</p>
      ${M.tex(String.raw`\log p_t(v) = \ell_{t,v} - \log\sum_{u} e^{\ell_{t,u}} = \ell_{t,v} - \Big(\max_u \ell_{t,u} + \log\sum_u e^{\ell_{t,u} - \max}\Big)`)}
      ${card(`Position ${t}, every number`, M.tex(String.raw`\max = ${tn(mxv, 4)}, \quad \textstyle\sum_{u=1}^{${row.length}} e^{\ell_u - \max} = ${tn(sum, 4)}, \quad \mathrm{lse} = ${tn(mxv, 4)} + \log ${tn(sum, 4)} = ${tn(lse, 4)}`) +
        `<div class="tbl-wrap" tabindex="0" role="group" aria-label="Table; scroll sideways if it is cut off"><table class="tbl"><thead><tr><th>token</th><th>logit</th><th>log p = logit − ${f(lse, 3)}</th><th>chance</th></tr></thead><tbody>${top.map(i => `<tr${i === R.tg[t] ? ' class="on"' : ""}><td>${esc(piece(i))}</td><td>${f(row[i], 3)}</td><td>${f(R.C.logp[t][i], 3)}</td><td>${(100 * Math.exp(R.C.logp[t][i])).toFixed(2)}%</td></tr>`).join("")}</tbody></table></div>`)}
      ${mx("Log-probabilities (T × V)", R.C.logp, Object.assign(tRow(row.length), { colLabels: vocabLabels(), max: 8, rowNums: false }))}`;
  }
  function stLoss() {
    const rows = R.tg.map((y, i) => [i, R.C.logp[i][y]]);
    return `<p>The loss is the average, over every position, of minus the log-probability the model gave the right next token (cross-entropy). ${S.wt === "untrained" && !S.P ? `Untrained, the model spreads its chances almost evenly: −log(1/${R.tok.size}) = ${f(Math.log(R.tok.size), 3)}.` : ""}</p>
      ${M.tex(String.raw`L = -\frac{1}{T}\sum_{t=0}^{T-1} \log p_t(\text{target}_t) = ${tn(R.loss, 4)}, \qquad T = ${R.T}`)}
      ${card("Every position", `<div class="tbl-wrap" tabindex="0" role="group" aria-label="Table; scroll sideways if it is cut off"><table class="tbl"><thead><tr><th>pos</th><th>input</th><th>target</th><th>log p(target)</th><th>loss</th></tr></thead><tbody>${rows.map(([i, lp]) => `<tr${i === S.t ? ' class="on"' : ""}><td>${i}</td><td>${esc(piece(R.inp[i]))}</td><td>${esc(piece(R.tg[i]))}</td><td>${f(lp, 4)}</td><td>${f(-lp, 4)}</td></tr>`).join("")}</tbody></table></div>`)}`;
  }
  // ----- backward
  function stB0() {
    const t = S.t, G = R.G, d = G.dlogits[t], top = topk(R.C.logits[t], 4), y = R.tg[t];
    const worst = R.tg.map((y2, i) => [i, -R.C.logp[i][y2]]).sort((a2, b2) => b2[1] - a2[1])[0];
    const note = S.wt === "trained" && !S.P ? `<p class="small">These weights are trained, so most positions are already almost certain and send back slopes near 0. The biggest loss is at position ${worst[0]} (“${esc(piece(R.inp[worst[0]]))}” → “${esc(piece(R.tg[worst[0]]))}”, loss ${f(worst[1], 3)}): <button type="button" class="btn press" data-t="${worst[0]}">follow position ${worst[0]}</button> or switch to <b>untrained</b> weights to see slopes everywhere.</p>` : "";
    return `<p>Now backwards, from the loss to every weight: the chain rule, one step at a time, in the reverse order of the forward pass. The first step is the same as in the network lesson: the slope of the loss with respect to each logit is the chance minus the target, divided by T because the loss is an average.</p>${note}
      ${M.tex(String.raw`\frac{\partial L}{\partial \ell_{t,v}} = \frac{p_t(v) - [v = \text{target}_t]}{T}`)}
      ${card(`Position ${t}`, `<div class="tbl-wrap" tabindex="0" role="group" aria-label="Table; scroll sideways if it is cut off"><table class="tbl"><thead><tr><th>token</th><th>chance</th><th>target</th><th>slope</th></tr></thead><tbody>${[...new Set([y, ...top])].map(v => `<tr${v === y ? ' class="on"' : ""}><td>${esc(piece(v))}</td><td>${f(Math.exp(R.C.logp[t][v]), 4)}</td><td>${v === y ? 1 : 0}</td><td>${f(d[v], 5)}</td></tr>`).join("")}</tbody></table></div><p class="small">The right token's slope is negative (raise it); every other token's is positive (lower it).</p>`)}
      ${M.tex(String.raw`\frac{\partial L}{\partial E} \mathrel{+}= \Big(\frac{\partial L}{\partial \boldsymbol{\ell}}\Big)^{\!\top} H, \qquad \frac{\partial L}{\partial H} = \frac{\partial L}{\partial \boldsymbol{\ell}}\, E`)}
      ${mx("∂L/∂logits (T × V)", G.dlogits, Object.assign(tRow(d.length), { colLabels: vocabLabels(), max: 8, rowNums: false }))}
      ${mx("∂L/∂h (T × 16)", G.dhf, tRow(16))}`;
  }
  function lnBackTex(dy, c, g, dx, name) {
    const t = S.t, dxh = dy[t].map((v, j) => v * g[j]), m1 = dxh.reduce((s, v) => s + v, 0) / 16, m2 = dxh.reduce((s, v, j) => s + v * c.xhat[t][j], 0) / 16;
    return card(`Row ${t}, every number`, M.tex(String.raw`\frac{\partial L}{\partial \hat{\mathbf{x}}} = \frac{\partial L}{\partial ${name}} \odot \mathbf{g} = ${pm(dxh, 4)}`) +
      M.tex(String.raw`\text{mean} = ${tn(m1, 5)}, \quad \text{mean}(\cdot \odot \hat{\mathbf{x}}) = ${tn(m2, 5)}, \quad \sigma = ${tn(c.sd[t], 4)}`) +
      M.tex(String.raw`\frac{\partial L}{\partial \mathbf{x}} = \frac{1}{\sigma}\Big(\frac{\partial L}{\partial \hat{\mathbf{x}}} - \text{mean} - \hat{\mathbf{x}} \cdot \text{mean}(\cdot \odot \hat{\mathbf{x}})\Big) = ${pm(dx[t], 4)}`));
  }
  function stBLN() {
    const D1 = R.G.blocks[1];
    return `<p>Back through the final layer norm. Every number of a row affected the mean and the spread, so the slope of each input mixes in the whole row:</p>
      ${M.tex(String.raw`\frac{\partial L}{\partial \mathbf{x}} = \frac{1}{\sigma}\left(\frac{\partial L}{\partial \hat{\mathbf{x}}} - \overline{\frac{\partial L}{\partial \hat{\mathbf{x}}}} - \hat{\mathbf{x}}\;\overline{\frac{\partial L}{\partial \hat{\mathbf{x}}} \odot \hat{\mathbf{x}}}\right), \qquad \frac{\partial L}{\partial \mathbf{g}} = \sum_t \frac{\partial L}{\partial \mathbf{h}_t} \odot \hat{\mathbf{x}}_t`)}
      ${lnBackTex(R.G.dhf, R.C.lnf, R.P["ln_f.g"], D1.x_out, "\\mathbf{h}")}
      ${mx("∂L/∂(stream out of block 2) (T × 16)", D1.x_out, tRow(16))}
      ${card("Slopes of the final gain g", M.tex(pm(R.G["ln_f.g"], 4)))}`;
  }
  function stBMLP(l) {
    const B = R.C.blocks[l], D = R.G.blocks[l], p = `block${l}.`, t = S.t, c = S.c % 64, Wd = R.P[p + "mlp.down.W"], z = B.pre[t][c], sl = SLM.geluSlope(z);
    return `<p>Into block ${l + 1} from the top. The residual addition copies the slope straight through to the stream below <i>and</i> into the MLP branch. Through W_down (read transposed), then times GELU's slope at each neuron, then through W_up and layer norm 2.</p>
      ${M.tex(String.raw`\frac{\partial L}{\partial \mathbf{g}} = \frac{\partial L}{\partial \mathbf{x}_{\text{out}}} W_{\text{down}}^{\top}, \quad \frac{\partial L}{\partial \mathbf{u}} = \frac{\partial L}{\partial \mathbf{g}} \odot \mathrm{GELU}'(\mathbf{u}), \quad \frac{\partial L}{\partial W_{\text{up}}} = N_2^{\top} \frac{\partial L}{\partial U}`)}
      ${card(`Row ${t}, neuron ${c + 1}`, M.tex(M.dotTex(D.x_out[t], Wd[c], { lhs: `\\partial g_{${t},${c + 1}}`, out: D.up[t][c], d: 4 })) +
        M.tex(String.raw`\mathrm{GELU}'(${tn(z)}) = ${tn(sl, 4)}, \qquad \partial u_{${t},${c + 1}} = ${tf(D.up[t][c], 5)} \times ${tf(sl, 4)} = ${tn(D.pre[t][c], 5)}`))}
      <div class="ns-two">${mx("∂L/∂(MLP neurons, before GELU) (T × 64)", D.pre, tRow(64))}${mx("∂L/∂W_up (16 × 64)", R.G[p + "mlp.up.W"], { rowLabels: dimLabels(16), colLabels: dimLabels(64), max: 14 })}</div>
      ${mx(`∂L/∂(stream after attention), block ${l + 1}: the copy from above plus the MLP branch`, D.x_mid, tRow(16))}`;
  }
  function stBAtt(l) {
    const B = R.C.blocks[l], D = R.G.blocks[l], p = `block${l}.`, h = S.head, t = S.t, j = Math.min(S.c, t), A = B.att[h], dA = D.att[h], dS = D.scores[h];
    const r = dA[t].slice(0, t + 1).reduce((s, v, m) => s + v * A[t][m], 0);
    return `<p>Back through attention. The slope reaches each head's output, then splits: to the values (weighted by attention), and to the attention weights. Through softmax it becomes slopes of the scores, and from there of the queries and keys. Then W_qkv and layer norm 1, and the residual copy again.</p>
      ${headPick()}
      ${M.tex(String.raw`\frac{\partial L}{\partial A} = \frac{\partial L}{\partial Y} V^{\top}, \quad \frac{\partial L}{\partial S_{tj}} = A_{tj}\Big(\frac{\partial L}{\partial A_{tj}} - \sum_m A_{tm}\frac{\partial L}{\partial A_{tm}}\Big), \quad \frac{\partial L}{\partial Q} = \frac{1}{\sqrt{8}}\frac{\partial L}{\partial S} K, \quad \frac{\partial L}{\partial K} = \frac{1}{\sqrt{8}}\frac{\partial L}{\partial S}^{\!\top} Q`)}
      ${card(`Head ${h + 1}, row ${t}, column ${j}: through the softmax`, M.tex(String.raw`\textstyle\sum_m A_{${t},m}\,\partial A_{${t},m} = ${tn(r, 5)}, \qquad \partial S_{${t},${j}} = ${tn(A[t][j], 4)} \times \big(${tn(dA[t][j], 5)} - ${tf(r, 5)}\big) = ${tn(dS[t][j], 6)}`))}
      <div class="ns-two">${mx(`∂L/∂A, head ${h + 1}`, dA.map((row, i) => row.map((v, m) => (m > i ? NaN : v))), Object.assign(tRow(R.T), { colLabels: R.labels, sel: [t, j] }))}${mx(`∂L/∂S, head ${h + 1}`, dS.map((row, i) => row.map((v, m) => (m > i ? NaN : v))), Object.assign(tRow(R.T), { colLabels: R.labels, sel: [t, j] }))}</div>
      ${mx("∂L/∂[Q | K | V] (T × 48)", D.qkv, tRow(48))}
      ${mx(`∂L/∂(stream into block ${l + 1})`, D.x_in, tRow(16))}`;
  }
  function stBEmb() {
    const G = R.G, t = S.t, id = R.inp[t], uses = R.inp.map((v, i) => [v, i]).filter(([v]) => v === id).map(([, i]) => i);
    const names = Object.keys(R.P), sizes = names.map(k => [k, Array.isArray(R.P[k][0]) ? R.P[k].length * R.P[k][0].length : R.P[k].length, norm(G[k])]);
    return `<p>Finally the slope of the stream at the very bottom lands on the embeddings. A token's row of E collects the slope of every position where that token appears (and, because E is tied, its slope from the output scores as well). Each position row of P gets its own position's slope. Every one of the model's ${sizes.reduce((s, x) => s + x[1], 0).toLocaleString("en")} weights now has a slope.</p>
      ${M.tex(String.raw`\frac{\partial L}{\partial E[\text{id}]} \mathrel{+}= \sum_{t:\ \text{id}_t = \text{id}} \frac{\partial L}{\partial \mathbf{x}^{(0)}_t}, \qquad \frac{\partial L}{\partial P[t]} = \frac{\partial L}{\partial \mathbf{x}^{(0)}_t}`)}
      ${card(`Token “${esc(piece(id))}” (id ${id}) appears at position${uses.length > 1 ? "s" : ""} ${uses.join(", ")}`, M.tex(String.raw`\frac{\partial L}{\partial \mathbf{x}^{(0)}_{${t}}} = ${pm(G.dx0[t], 4)}`))}
      ${mx("∂L/∂x₀ (T × 16)", G.dx0, tRow(16))}
      ${card("The size of every weight matrix's slope", `<div class="tbl-wrap" tabindex="0" role="group" aria-label="Table; scroll sideways if it is cut off"><table class="tbl"><thead><tr><th>weights</th><th>numbers</th><th>slope size ‖∂L/∂W‖</th></tr></thead><tbody>${sizes.map(([k, n, g]) => `<tr><td>${k}</td><td>${n}</td><td>${f(g, 5)}</td></tr>`).join("")}</tbody></table></div>`)}`;
  }
  function stStep() {
    const before = R.loss, others = R.m.lines.map(l => { const ids = R.tok.encode(l); return SLM.loss(SLM.forward(R.P, ids.slice(0, -1), R.cfg), ids.slice(1)); });
    const k = "block1.attn.qkv.W", w = R.P[k][0][0], g = R.G[k][0][0];
    return `<p>Every weight moves against its slope, scaled by the learning rate η: <b>gradient descent</b>. Take a step and watch the loss on this line fall. Steps on one line at a time, picked in turn, are <b>stochastic gradient descent</b>; the shipped model was trained on all eight lines together with Adam, a gradient descent that adapts each weight's step size.</p>
      ${M.tex(String.raw`W \leftarrow W - \eta\,\frac{\partial L}{\partial W}, \qquad \text{e.g. } W_{qkv}[0,0] = ${tn(w, 4)} - ${S.lr} \times ${tf(g, 5)} = ${tn(w - S.lr * g, 4)}`)}
      <div class="seg wrap" role="group" aria-label="Learning rate"><span class="seg-l">η</span>${[0.1, 0.5, 1, 2].map(v => `<button type="button" data-lr="${v}" aria-pressed="${S.lr === v}">${v}</button>`).join("")}</div>
      <div class="row-btns"><button type="button" class="btn primary press" id="lm-step1">Step on this line</button><button type="button" class="btn press" id="lm-sgd">20 steps, a random line each (SGD)</button><button type="button" class="btn press" id="lm-reset">Back to the ${S.wt} weights</button></div>
      ${card(`${S.steps} step${S.steps === 1 ? "" : "s"} taken`, `<p>Loss on this line: <b>${f(before, 4)}</b>. On all eight lines: ${others.map(v => f(v, 3)).join(", ")} (mean ${f(others.reduce((s, v) => s + v, 0) / 8, 4)}).</p>`)}
      ${card(`Recorded: how the shipped ${ENC_NAME[S.enc]} model was trained (Adam, ${X.steps} steps on all 8 lines)`, `<canvas id="lm-curve" role="img" aria-label="Recorded training loss of the shipped model"></canvas><p class="small">Loss ${f(X.enc[S.enc].loss_untrained, 3)} → ${f(X.enc[S.enc].loss_trained, 4)}; afterwards it answers ${X.enc[S.enc].answers.filter(a => a.right).length} of 8 questions exactly. Training took ${X.enc[S.enc].seconds} s in Python.</p>`)}`;
  }
  let decT = null, decAnim = false;
  function stDecode() {
    const q = R.line.slice(0, R.q + 1);
    return `<p>To <b>use</b> the model, give it only the question and let it write. At each step it runs forward, reads the log-probabilities at the last position, takes the most likely token (greedy decoding), turns the id back into its bytes, and appends it. It stops at the line break. Press Play.</p>
      ${M.tex(String.raw`\text{next} = \arg\max_v \log p_T(v), \qquad \text{text} = \mathrm{UTF8\,decode}\big(\mathrm{bytes}(\text{id}_1) \,\|\, \mathrm{bytes}(\text{id}_2) \,\|\, \cdots\big)`)}
      <div class="row-btns"><button type="button" class="btn primary press" id="lm-dec">Play the decoding</button></div>
      ${card(`The prompt: “${esc(vis(q))}”`, `<div id="lm-dec-out" aria-live="polite"></div>`)}`;
  }
  let decRun = null;
  function decodeView(n) {
    const q = R.line.slice(0, R.q + 1), run = decRun || (decRun = SLM.generate(R.P, R.tok, q, R.cfg)), steps = run.steps.slice(0, n);
    const ids = run.ids.slice(0, run.start + steps.length), outIds = ids.slice(run.start);
    const bytes = S.enc === "char" ? null : outIds.flatMap(i => R.tok.bytesOf(i));
    $("#lm-dec-out").innerHTML = `${steps.map((s, i) => `<div class="lm-dstep"><span class="n">step ${i + 1}</span><span class="mx-chips">${s.top.map(([v, lp]) => `<span class="mx-chip${v === s.id ? " on" : ""}"><small>${(100 * Math.exp(lp)).toFixed(1)}%</small>${esc(piece(v))}</span>`).join("")}</span><span class="pick">→ id ${s.id} “${esc(piece(s.id))}”${S.enc !== "char" ? ` = bytes ${R.tok.bytesOf(s.id).map(hex).join(" ")}` : ""}</span></div>`).join("")}
      <p class="lm-text"><span class="q">${esc(q)}</span><b>${esc(R.tok.decode(outIds))}</b></p>
      ${bytes ? `<p class="small">The answer's bytes: ${bytes.map(hex).join(" ")} → UTF-8 → the text above.</p>` : ""}
      ${steps.length === run.steps.length ? `<p class="small">${run.steps.length} tokens. ${R.tok.decode(outIds) === R.line.slice(R.q + 1) ? "Exactly the training line." : "Not the training line" + (S.wt === "untrained" && !S.P ? ": these weights are still random." : ".")}</p>` : ""}`;
    if (decAnim && window.MO && steps.length) {                        // the newest step's top five fan in, the pick last
      const last = $("#lm-dec-out").querySelectorAll(".lm-dstep"), row = last[last.length - 1];
      if (row) window.MO.reveal(Array.from(row.querySelectorAll(".mx-chip, .pick")), { y: 8, gap: 40, scale: 0.9 });
    }
    return run.steps.length;
  }

  // ------------------------------------------------------------------ drawing a step
  const box = $("#lm-step");
  let lastK = -1;
  function show(k, keepFocus) {
    const fresh = k !== lastK && !keepFocus; lastK = k;
    const st = STEPS[k], active = document.activeElement, focusIdx = keepFocus && active && active.closest(".lm-mx") ? active.closest(".lm-mx").dataset.mx : null;
    clearInterval(decT);
    strip(st);
    mats.length = 0;
    box.innerHTML = `<h3 class="ns-t"><span class="ns-g" data-g="${st.kind}">${st.group}</span> ${st.title}</h3>` + st.fn();
    box.querySelectorAll(".lm-mx").forEach((el, i) => { const m = mats[+el.dataset.mx]; M.matrix(el, m.A, Object.assign({ title: m.title, sweep: fresh, sweepDelay: 160 + 120 * i }, m.o)); });
    M.texAll(box);
    if (fresh && window.MO) {                                           // motion.js: title word by word, then the cards
      const MO = window.MO;
      MO.words(box.querySelector(".ns-t"), { gap: 30 });
      MO.reveal(Array.from(box.children).filter(el => !el.classList.contains("ns-t")), { start: 60, gap: 45, y: 14 });
      const on = $("#lm-strip li.on");
      if (on && MO.on()) MO.anime.animate(on, { scale: [0.82, 1], ease: MO.spring({ bounce: 0.5, duration: 620 }) });
      if (on && MO.on() && st.kind === "back") MO.reveal(Array.from($$("#lm-strip li.back")).reverse(), { y: 0, scale: 0.9, gap: 45 });
    }
    if (focusIdx !== null) { const c = box.querySelector(`.lm-mx[data-mx="${focusIdx}"] canvas`); if (c) c.focus(); }
    box.querySelectorAll("[data-t]").forEach(b => b.dataset.t !== "" && b.addEventListener("click", () => { S.t = +b.dataset.t; show(walk.k); }));
    box.querySelectorAll("[data-head]").forEach(b => b.addEventListener("click", () => { S.head = +b.dataset.head; show(walk.k); }));
    box.querySelectorAll("[data-lr]").forEach(b => b.addEventListener("click", () => { S.lr = +b.dataset.lr; show(walk.k); }));
    const s1 = $("#lm-step1");
    if (s1) {
      s1.addEventListener("click", () => { S.P = SLM.sgdStep(R.P, R.G, S.lr); S.steps++; compute(); show(walk.k); });
      $("#lm-sgd").addEventListener("click", () => {
        let P = R.P, a = (S.steps + 1) >>> 0; const rnd = () => { a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
        for (let i = 0; i < 20; i++) { const ids = R.tok.encode(R.m.lines[Math.floor(rnd() * 8)]), C = SLM.forward(P, ids.slice(0, -1), R.cfg); P = SLM.sgdStep(P, SLM.backward(P, C, ids.slice(1), R.cfg), S.lr); }
        S.P = P; S.steps += 20; compute(); show(walk.k);
      });
      $("#lm-reset").addEventListener("click", () => { S.P = null; S.steps = 0; compute(); show(walk.k); });
      M.chart($("#lm-curve"), [{ v: X.enc[S.enc].curve, colour: M.css("--accent") }], { xlabel: `step (every 25th of ${X.steps})`, h: 170 });
    }
    const dec = $("#lm-dec");
    if (dec) {
      decRun = null;
      const n = decodeView(99);
      dec.addEventListener("click", () => {
        if (M.reduce()) { decodeView(n); return; }
        let i = 0; clearInterval(decT); decAnim = true; decT = setInterval(() => { decodeView(++i); if (i >= n) { clearInterval(decT); decAnim = false; } }, 650);
      });
    }
  }

  // ------------------------------------------------------------------ controls
  const lineSel = $("#lm-line");
  lineSel.innerHTML = X.lines.map((l, i) => `<option value="${i}">${esc(l.replace("\n", ""))}</option>`).join("");
  lineSel.addEventListener("change", () => { S.line = +lineSel.value; S.t = null; S.P = null; S.steps = 0; compute(); show(walk.k); });
  const seg = (attr, key, after) => $$(`[data-${attr}]`).forEach(b => {
    b.setAttribute("aria-pressed", String(S[key]) === b.dataset[attr]);
    b.addEventListener("click", () => { S[key] = b.dataset[attr]; $$(`[data-${attr}]`).forEach(x => x.setAttribute("aria-pressed", x === b)); if (after) after(); compute(); show(walk.k); });
  });
  seg("enc", "enc", () => { S.t = null; S.P = null; S.steps = 0; });
  seg("wt", "wt", () => { S.P = null; S.steps = 0; });
  seg("view", "view");
  compute();
  const walk = M.walker($("#lm-walk"), STEPS, k => show(k), { ms: 3600 });
  window.TT && window.TT.onTheme && window.TT.onTheme.push(() => show(walk.k));
  let rt; addEventListener("resize", () => { clearTimeout(rt); rt = setTimeout(() => show(walk.k), 150); });
})();
