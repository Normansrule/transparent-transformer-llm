/*
 * tb.js - shared helpers for the Track D lessons in the living textbook's format (docs/learn/*.html built from
 * web/src/layouts/Textbook.astro). The pages' own scripts build on these.
 *
 *   TB.load(prompt)            -> { tr, check }  one real forward pass (concepts/trace.js) and its independent check
 *   TB.inspect(id, opener)     opens a tensor of the current pass in the shared Tensor Inspector
 *   TB.hand(box, ids, opts)    the worked steps from Every step (concepts/steps.js) for just these step ids
 *   TB.forward(ids, opts)      the lesson model again, in float64, with parts switched off on request:
 *                                offHeads: ["0.2", ...]  (block.head)   offNeurons: { 0: Set([...]) }
 *                                act: "gelu" | "relu" | "none"         noResidual: true   noNorm: true
 *                                model: "aligned" (default) | "tools" ...   kv: [] receives each block's q|k|v rows
 *                                weights: { name: Float32Array } overrides (a model being trained)   allLogits: true
 *                                blocks: [0, 1] which blocks to run, in order (repeats allowed)   att: [] receives each run's
 *                                attention weights, att[k][h][i] = row i of head h (length i + 1)
 *                                acts: [] receives each run's MLP neuron outputs after the activation (T × d_ff)
 *                                patch: {kind: "resid"|"attn"|"mlp", layer, pos, vec} pastes one vector in (causal tracing);
 *                                cache: {} receives resid (entering each block, then the output), attn and mlp outputs
 *                              returns { logits, probs, top, streams } and is checked against engine.js (TB.selfCheck)
 *   TB.own(onLoad)             wires the "your own sentence" form (#own, #own-in, #own-status)
 *   TB.bars(box, rows)         label | bar | number rows
 *   TB.K(tex, el, display)     KaTeX, when it has loaded
 */
(function (root) {
  "use strict";
  const doc = document, $ = s => doc.querySelector(s);
  const E = () => root.Engine, I = () => root.Inspector;
  const SENTENCE = "What is the weather in Los Angeles?";
  const K = (t, el, display) => root.katex ? root.katex.render(t, el, { throwOnError: false, strict: "ignore", displayMode: !!display }) : (el.textContent = t);
  const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
  const show = s => (I() ? I().show(s) : esc(s));
  const fmt = (v, d = 3) => (Math.abs(v) >= 1000 ? v.toExponential(2) : v.toFixed(d)).replace(/^-(0\.0+)$/, "$1");
  const pct = (p, d = 1) => (p * 100).toFixed(d) + "%";

  const TB = { SENTENCE, K, esc, show, fmt, pct, tr: null, check: null };

  TB.load = function (prompt = SENTENCE) {
    TB.tr = root.Trace.run(prompt);
    TB.check = root.Trace.verify(TB.tr);
    return TB;
  };
  TB.inspect = (id, opener) => root.TT && root.TT.inspect(TB.tr, id, opener, { verify: TB.check });

  TB.hand = function (box, ids, opts = {}) {
    const all = root.Steps.build(TB.tr, opts), keep = all.filter(s => ids.includes(s.id));
    const n = root.Steps.render(box, keep, TB.tr, { open: (id, opener) => TB.inspect(id, opener) });
    // an equation wider than its column scrolls sideways; then it must be reachable by keyboard (WCAG 2.1.1)
    const mark = () => box.querySelectorAll(".tex").forEach(t => {
      if (t.scrollWidth > t.clientWidth + 1) { t.tabIndex = 0; t.setAttribute("role", "group"); t.setAttribute("aria-label", "Equation; scroll sideways to read it all"); }
      else { t.removeAttribute("tabindex"); t.removeAttribute("role"); t.removeAttribute("aria-label"); }
    });
    mark(); requestAnimationFrame(mark); if (doc.fonts) doc.fonts.ready.then(mark);
    if (!box.dataset.marked) { box.dataset.marked = 1; addEventListener("resize", () => box.querySelectorAll(".tex").length && mark()); }
    const gaps = keep.filter(s => s.model !== null && s.model !== undefined).map(s => Math.abs(s.value - s.model));
    return { n, worst: gaps.length ? Math.max(...gaps) : 0, steps: keep };
  };

  // ------------------------------------------------------------------ the model again, with parts switched off
  function forward(ids, o = {}) {
    const Eng = E(), w = o.weights || Eng.weights(o.model || "aligned"), c = Eng.config, D = c.d_model, H = c.n_heads, HD = D / H, FF = c.d_ff, V = c.vocab_size, L = c.n_layers;
    const T = ids.length, off = new Set(o.offHeads || []), act = o.act || "gelu";
    const lin = (x, n, W, b, nin, nout) => { const y = new Float64Array(n * nout); for (let t = 0; t < n; t++) for (let j = 0; j < nout; j++) { let s = b[j]; for (let i = 0; i < nin; i++) s += x[t * nin + i] * W[i * nout + j]; y[t * nout + j] = s; } return y; };
    const ln = (x, n, g, b) => { const y = new Float64Array(n * D); for (let t = 0; t < n; t++) { let mu = 0; for (let i = 0; i < D; i++) mu += x[t * D + i]; mu /= D; let va = 0; for (let i = 0; i < D; i++) va += (x[t * D + i] - mu) ** 2; const sd = Math.sqrt(va / D + 1e-5); for (let i = 0; i < D; i++) y[t * D + i] = (x[t * D + i] - mu) / sd * g[i] + b[i]; } return y; };
    const f = { gelu: v => 0.5 * v * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (v + 0.044715 * v ** 3))), relu: v => (v > 0 ? v : 0), none: v => v }[act];
    let x = new Float64Array(T * D);
    for (let t = 0; t < T; t++) for (let i = 0; i < D; i++) x[t * D + i] = w["embed.tok"][ids[t] * D + i] + w["embed.pos"][t * D + i];
    const streams = [{ name: "embedding", x: x.slice() }], order = o.blocks || Array.from({ length: L }, (_, l) => l);
    const P = o.patch, C = o.cache;                                       // activation patching: {kind, layer, pos, vec}
    const put = (kind, l, a) => { if (P && P.kind === kind && P.layer === l) for (let i = 0; i < D; i++) a[P.pos * D + i] = P.vec[i]; };
    if (C) { C.resid = []; C.attn = []; C.mlp = []; }
    for (const l of order) {
      const p = `block${l}.`, A = o.att ? Array.from({ length: H }, () => []) : null;
      put("resid", l, x); if (C) C.resid.push(x.slice());                // the stream entering block l
      if (A) o.att.push(A);
      const n1 = o.noNorm ? x.slice() : ln(x, T, w[p + "ln1.g"], w[p + "ln1.b"]);
      const qkv = lin(n1, T, w[p + "attn.qkv.W"], w[p + "attn.qkv.b"], D, 3 * D), Z = new Float64Array(T * D);
      if (o.kv) o.kv.push(qkv);                                        // rows t: [q | k | v] of block l, for the key/value cache check
      for (let h = 0; h < H; h++) {
        if (off.has(`${l}.${h}`)) continue;
        for (let i = 0; i < T; i++) {
          const sc = new Float64Array(i + 1);
          for (let j = 0; j <= i; j++) { let d = 0; for (let k = 0; k < HD; k++) d += qkv[i * 3 * D + h * HD + k] * qkv[j * 3 * D + D + h * HD + k]; sc[j] = d / Math.sqrt(HD); }
          let m = -Infinity; for (const v of sc) m = Math.max(m, v);
          let z = 0; const e = sc.map(v => { const q = Math.exp(v - m); z += q; return q; });
          if (A) A[h].push(e.map(v => v / z));
          for (let j = 0; j <= i; j++) for (let k = 0; k < HD; k++) Z[i * D + h * HD + k] += (e[j] / z) * qkv[j * 3 * D + 2 * D + h * HD + k];
        }
      }
      const O = lin(Z, T, w[p + "attn.proj.W"], w[p + "attn.proj.b"], D, D);
      put("attn", l, O); if (C) C.attn.push(O.slice());
      x = o.noResidual ? O : x.map((v, k) => v + O[k]);
      streams.push({ name: `block ${l} attention`, x: x.slice() });
      const n2 = o.noNorm ? x.slice() : ln(x, T, w[p + "ln2.g"], w[p + "ln2.b"]);
      const u = lin(n2, T, w[p + "mlp.up.W"], w[p + "mlp.up.b"], D, FF), g = u.map(f), dead = o.offNeurons && o.offNeurons[l];
      if (dead) for (let t = 0; t < T; t++) for (const j of dead) g[t * FF + j] = 0;
      if (o.acts) o.acts.push(g);                                      // T × FF neuron outputs (after the activation) of this run
      const m = lin(g, T, w[p + "mlp.down.W"], w[p + "mlp.down.b"], FF, D);
      put("mlp", l, m); if (C) C.mlp.push(m.slice());
      x = o.noResidual ? m : x.map((v, k) => v + m[k]);
      streams.push({ name: `block ${l} MLP`, x: x.slice() });
    }
    put("resid", L, x); if (C) C.resid.push(x.slice());                 // the stream entering the output
    if (o.allLogits) {                                                   // every position's scores (for a whole-sequence loss)
      const hA = ln(x, T, w["ln_f.g"], w["ln_f.b"]), all = new Float64Array(T * V);
      for (let t = 0; t < T; t++) for (let v = 0; v < V; v++) { let s = 0; for (let i = 0; i < D; i++) s += hA[t * D + i] * w["embed.tok"][v * D + i]; all[t * V + v] = s; }
      return { all, T, V };
    }
    const hf = ln(x.subarray((T - 1) * D), 1, w["ln_f.g"], w["ln_f.b"]), logits = new Float64Array(V);
    for (let v = 0; v < V; v++) { let s = 0; for (let i = 0; i < D; i++) s += hf[i] * w["embed.tok"][v * D + i]; logits[v] = s; }
    const probs = softmax(logits);
    return { logits, probs, top: top(probs, 10), streams, T, D };
  }
  function softmax(z, tau = 1) { let m = -Infinity; for (const v of z) m = Math.max(m, v / tau); let s = 0; const e = Array.from(z, v => { const q = Math.exp(v / tau - m); s += q; return q; }); return e.map(v => v / s); }
  function top(p, n) { return Array.from(p.keys()).sort((a, b) => p[b] - p[a]).slice(0, n).map(id => ({ id, piece: E().piece(id), p: p[id] })); }
  TB.forward = forward; TB.softmax = softmax; TB.top = top;
  /** greedy answer with TB.forward's options (a different stack of blocks, say): the text, and the first token's top guesses */
  TB.greedy = function (prompt, o = {}, max = 24) {
    const Eng = E(), ids = Eng.encode(Eng.formatPrompt(prompt)), stop = Eng.encode("<|end|>")[0], out = []; let first = null;
    for (let k = 0; k < max && ids.length < Eng.config.context_length; k++) {
      const r = forward(ids, o); if (!first) first = r.top.slice(0, 3);
      const id = r.top[0].id; if (id === stop) break; out.push(id); ids.push(id);
    }
    return { text: Eng.decode(out).trim(), first };
  };
  /** cross-entropy over positions from..T-1 only (the answer), as loss.cross_entropy with a mask: { loss, d, p }
      lg: logits (T × V, Float32Array), y: targets; d = (softmax − one-hot) / n on counted rows, 0 elsewhere */
  TB.ce = function (lg, y, from, V) {
    const T = y.length, n = T - from, d = new Float32Array(T * V), p = []; let L = 0;
    for (let t = from; t < T; t++) {
      const r = lg.subarray(t * V, (t + 1) * V); let mx = -Infinity; for (const v of r) mx = Math.max(mx, v);
      let z = 0; for (const v of r) z += Math.exp(v - mx);
      L -= r[y[t]] - mx - Math.log(z); p.push(Math.exp(r[y[t]] - mx) / z);
      for (let v = 0; v < V; v++) d[t * V + v] = Math.exp(r[v] - mx) / z / n;
      d[t * V + y[t]] -= 1 / n;
    }
    return { loss: L / n, d, p };
  };
  /** largest gap between TB.forward with nothing switched off and engine.js's own logits for the same ids */
  TB.selfCheck = function (ids) {
    const a = forward(ids).logits, b = E().logitsFor("aligned", ids); let m = 0;
    for (let v = 0; v < a.length; v++) m = Math.max(m, Math.abs(a[v] - b[v]));
    return m;
  };

  // ------------------------------------------------------------------ small view helpers
  TB.bars = function (box, rows, o = {}) {
    const max = o.max ?? Math.max(1e-12, ...rows.map(r => Math.abs(r.v)));
    box.innerHTML = rows.map(r => {
      const s = Math.min(1, Math.abs(r.v) / max), g = r.ghost !== undefined ? `<i class="ghost" style="transform:scaleX(${Math.min(1, Math.abs(r.ghost) / max).toFixed(4)})"></i>` : "";
      return `<div class="r${r.cls ? " " + r.cls : ""}"><span>${r.label}</span><span class="t">${g}<i class="${r.v < 0 ? "neg" : r.bar || ""}" style="transform:scaleX(${s.toFixed(4)})"></i></span><span class="v">${r.text ?? fmt(r.v)}</span></div>`;
    }).join("");
  };
  TB.own = function (onLoad) {
    const form = $("#own"), input = $("#own-in"), status = $("#own-status");
    if (!form) return;
    form.addEventListener("submit", e => {
      e.preventDefault();
      const p = input.value.trim();
      if (!p) { status.textContent = "Type a sentence first."; return; }
      TB.load(p); onLoad();
      status.textContent = `${TB.tr.T} tokens. Every picture, table and try-it on this page now uses your sentence; largest gap between the two independent implementations ${TB.check.worst.toExponential(1)}.`;
    });
  };
  TB.onTheme = f => root.TT && root.TT.onTheme.push(() => { if (I()) I().resetPalette(); if (TB.tr) TB.tr.ops.forEach(op => { delete op._scale; }); f(); });
  TB.tick = '<svg class="icon" viewBox="0 0 24 24" aria-hidden="true"><path d="M4 12.5l5 5L20 6.5"/></svg>';

  root.TB = TB;
})(window);
