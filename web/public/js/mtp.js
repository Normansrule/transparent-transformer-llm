/* Multi-token prediction on the lamp task (window.MTP): the second head of transparent_transformer/mtp.py on top of
   trainer.js's Model, and self-speculative greedy writing. The page build and the browser both use this file. */
(function (root) {
  "use strict";
  const R = () => root.REASON;
  const A = Math.sqrt(2 / Math.PI), gelu = x => 0.5 * x * (1 + Math.tanh(A * (x + 0.044715 * x * x * x)));
  // both heads at every position: next-token logits and two-ahead logits (rows of V numbers)
  function heads(model, ids) {
    const T = ids.length, c = model.cfg, D = c.d_model, V = c.vocab_size, F = c.d_ff, P = model.p;
    const l1 = model.forward(Int32Array.from(ids), 1, T, false), h = model.cache.lnf.y, E = P["embed.tok"];
    const g = P["mtp.ln.g"], bb = P["mtp.ln.b"], U = P["mtp.mlp.up.W"], bu = P["mtp.mlp.up.b"], Dn = P["mtp.mlp.down.W"], bd = P["mtp.mlp.down.b"];
    // the second head, computed only for the positions asked for
    function ahead(t) {
      const x = Array.from(h.subarray(t * D, t * D + D)), mu = x.reduce((a, v) => a + v, 0) / D, va = x.reduce((a, v) => a + (v - mu) ** 2, 0) / D;
      const n = x.map((v, i) => (v - mu) / Math.sqrt(va + 1e-5) * g[i] + bb[i]);
      const u = new Float64Array(F); for (let j = 0; j < F; j++) { let s = bu[j]; for (let i = 0; i < D; i++) s += n[i] * U[i * F + j]; u[j] = gelu(s); }
      const z = x.slice(); for (let i = 0; i < D; i++) { let s = bd[i]; for (let j = 0; j < F; j++) s += u[j] * Dn[j * D + i]; z[i] += s; }
      return Array.from({ length: V }, (_, v) => { let s = 0; for (let i = 0; i < D; i++) s += z[i] * E[v * D + i]; return s; });
    }
    return { next: t => Array.from(l1.subarray(t * V, t * V + V)), ahead };
  }
  const arg = r => r.reduce((b, v, i) => (v > r[b] ? i : b), 0);
  // self-speculative writing, as mtp.py's speculate: returns the text and every pass (what it checked and drafted)
  function speculate(model, presses, maxNew = 30) {
    const ids = R().enc(R().prompt(presses, "working")), END = R().VOCAB.indexOf("."), C = model.cfg.context_length, out = [], passes = [];
    let h = heads(model, ids), a = arg(h.next(ids.length - 1)), b = arg(h.ahead(ids.length - 1));
    passes.push({ wrote: [a], draft: b, kept: null });
    for (;;) {
      out.push(a);
      if (a === END || out.length >= maxNew || ids.length + out.length >= C) break;
      const seq = ids.concat(out, [b]), T = seq.length;
      h = heads(model, seq);
      const check = arg(h.next(T - 2));
      if (check === b) {
        out.push(b);
        const p = { wrote: [b], draft: null, kept: true };
        passes.push(p);
        if (b === END || out.length >= maxNew || T >= C) break;
        a = arg(h.next(T - 1)); b = arg(h.ahead(T - 1)); p.wrote.push(a); p.draft = b;
      } else {
        a = check; b = arg(h.ahead(T - 2));
        passes.push({ wrote: [a], draft: b, kept: false, rejected: seq[T - 1] });
      }
    }
    return { text: R().dec(out), passes };
  }
  // a model from trainer.js's file format, with the second head's mtp.* weights (trainer.js keeps only its own)
  function load(json) {
    const model = root.Trainer.importJSON(json).model;
    for (const [k, v] of Object.entries(json.params)) if (k.startsWith("mtp.")) {
      const bin = typeof atob === "function" ? atob(v.data) : Buffer.from(v.data, "base64").toString("binary"), u = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i);
      model.p[k] = new Float32Array(u.buffer);
    }
    return model;
  }
  root.MTP = { heads, speculate, load };
})(typeof window !== "undefined" ? window : globalThis);
