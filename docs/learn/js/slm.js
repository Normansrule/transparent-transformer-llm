/* The tiny language model, every value kept: the browser twin of transparent_transformer/tiny_lm.py.
   window.SLM.load(kind) gives a tokenizer and the untrained and trained weights for one encoding (char, byte, bpe);
   SLM.forward(P, ids) keeps every intermediate value, SLM.backward(P, C, targets) returns the gradient of every
   weight and every intermediate value. Matrices are arrays of rows (float64). tests/test_tiny_lm.py checks this file
   against the Python reference. */
(function (root) {
  "use strict";
  const EPS = 1e-5, GA = Math.sqrt(2 / Math.PI);
  const WORD = / ?[A-Za-zÀ-ɏ]+| ?[0-9]+| ?[^\sA-Za-z0-9À-ɏ]+|\s+/g;
  const enc = new TextEncoder(), dec = new TextDecoder("utf-8");

  // ------------------------------------------------------------------------------- matrix helpers
  const zeros = (n, m) => Array.from({ length: n }, () => new Array(m).fill(0));
  const T = A => (A.length ? A[0].map((_, j) => A.map(r => r[j])) : []);
  function mm(A, B) {
    const n = A.length, k = B.length, m = B[0].length, C = zeros(n, m);
    for (let i = 0; i < n; i++) { const a = A[i], c = C[i]; for (let t = 0; t < k; t++) { const v = a[t], b = B[t]; if (v === 0) continue; for (let j = 0; j < m; j++) c[j] += v * b[j]; } }
    return C;
  }
  // the sums above run in the order t = 0, 1, 2 ... for every cell, which is the order NumPy's matmul does not promise;
  // results agree to about 1e-15, and the tests allow 1e-9
  const addb = (A, b) => A.map(r => r.map((v, j) => v + b[j]));
  const add = (A, B) => A.map((r, i) => r.map((v, j) => v + B[i][j]));
  const colSum = A => A[0].map((_, j) => A.reduce((s, r) => s + r[j], 0));
  const cols = (A, a, b) => A.map(r => r.slice(a, b));

  // ------------------------------------------------------------------------------- weights
  function unpack(Q) {
    const out = {};
    for (const k in Q) {
      const [shape, b64] = Q[k], bin = atob(b64), u8 = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
      const f = new Float32Array(u8.buffer), v = Array.from(f);
      out[k] = shape.length === 1 ? v : Array.from({ length: shape[0] }, (_, i) => v.slice(i * shape[1], (i + 1) * shape[1]));
    }
    return out;
  }

  // ------------------------------------------------------------------------------- tokenizers
  function tokenizer(kind, m) {
    const merges = m.merges || [], rank = new Map(merges.map(([a, b], k) => [a * 100000 + b, k]));
    const bytesOf = i => (i < 256 ? [i] : bytesOf(merges[i - 256][0]).concat(bytesOf(merges[i - 256][1])));
    function mergeSteps(word) {      // every state while one word is merged, lowest-ranked pair first
      let t = Array.from(enc.encode(word)); const steps = [{ ids: t.slice() }];
      while (t.length > 1) {
        let best = -1, br = Infinity;
        for (let i = 0; i < t.length - 1; i++) { const r = rank.get(t[i] * 100000 + t[i + 1]); if (r !== undefined && r < br) { br = r; best = i; } }
        if (best < 0) break;
        const a = t[best], b = t[best + 1], out = [];
        for (let i = 0; i < t.length; i++) { if (i < t.length - 1 && t[i] === a && t[i + 1] === b) { out.push(256 + br); i++; } else out.push(t[i]); }
        t = out; steps.push({ ids: t.slice(), merge: br, pair: [a, b] });
      }
      return steps;
    }
    const known = c => kind !== "char" || m.chars.includes(c);
    function encode(text) {
      if (kind === "char") return Array.from(text).map(c => m.chars.indexOf(c));
      if (kind === "byte") return Array.from(enc.encode(text));
      const ids = []; for (const w of text.match(WORD) || []) { const s = mergeSteps(w); ids.push(...s[s.length - 1].ids); } return ids;
    }
    const decode = ids => (kind === "char" ? ids.map(i => m.chars[i]).join("") : dec.decode(new Uint8Array(ids.flatMap(bytesOf))));
    const words = text => text.match(WORD) || [];
    return { kind, size: m.vocab, pieces: m.pieces, encode, decode, bytesOf, mergeSteps, merges, words, known, chars: m.chars };
  }

  // ------------------------------------------------------------------------------- layers
  const gelu = v => 0.5 * v * (1 + Math.tanh(GA * (v + 0.044715 * v * v * v)));
  function geluSlope(v) { const t = Math.tanh(GA * (v + 0.044715 * v * v * v)); return 0.5 * (1 + t) + 0.5 * v * (1 - t * t) * GA * (1 + 3 * 0.044715 * v * v); }
  function lnFwd(x, g, b) {
    const n = g.length, mu = [], sd = [], xhat = [], y = [];
    for (const r of x) {
      const m = r.reduce((s, v) => s + v, 0) / n, va = r.reduce((s, v) => s + (v - m) ** 2, 0) / n, s = Math.sqrt(va + EPS);
      const h = r.map(v => (v - m) / s); mu.push(m); sd.push(s); xhat.push(h); y.push(h.map((v, j) => v * g[j] + b[j]));
    }
    return [y, { mu, sd, xhat }];
  }
  function lnBwd(dy, c, g) {
    const n = g.length, dx = [], dg = new Array(n).fill(0), db = new Array(n).fill(0);
    dy.forEach((r, i) => {
      const xh = c.xhat[i], dxh = r.map((v, j) => v * g[j]);
      const m1 = dxh.reduce((s, v) => s + v, 0) / n, m2 = dxh.reduce((s, v, j) => s + v * xh[j], 0) / n;
      dx.push(dxh.map((v, j) => (v - m1 - xh[j] * m2) / c.sd[i]));
      r.forEach((v, j) => { dg[j] += v * xh[j]; db[j] += v; });
    });
    return [dx, dg, db];
  }

  // ------------------------------------------------------------------------------- forward
  function forward(P, ids, cfg) {
    const Tn = ids.length, d = cfg.d, H = cfg.heads, hd = d / H;
    const C = { ids: ids.slice(), tok: ids.map(i => P["embed.tok"][i].slice()), pos: P["embed.pos"].slice(0, Tn).map(r => r.slice()), blocks: [] };
    let x = add(C.tok, C.pos); C.x0 = x;
    for (let l = 0; l < cfg.layers; l++) {
      const p = `block${l}.`, B = { x_in: x };
      [B.n1, B.ln1] = lnFwd(x, P[p + "ln1.g"], P[p + "ln1.b"]);
      B.qkv = addb(mm(B.n1, P[p + "attn.qkv.W"]), P[p + "attn.qkv.b"]);
      B.q = cols(B.qkv, 0, d); B.k = cols(B.qkv, d, 2 * d); B.v = cols(B.qkv, 2 * d, 3 * d);
      B.scores = []; B.att = []; B.mix = zeros(Tn, d);
      for (let h = 0; h < H; h++) {
        const a = h * hd, S = zeros(Tn, Tn), A = zeros(Tn, Tn);
        for (let i = 0; i < Tn; i++) {
          let mx = -Infinity;
          for (let j = 0; j < Tn; j++) {
            if (j > i) { S[i][j] = -Infinity; continue; }            // the causal mask
            let s = 0; for (let k = 0; k < hd; k++) s += B.q[i][a + k] * B.k[j][a + k];
            S[i][j] = s / Math.sqrt(hd); if (S[i][j] > mx) mx = S[i][j];
          }
          let z = 0; for (let j = 0; j <= i; j++) { A[i][j] = Math.exp(S[i][j] - mx); z += A[i][j]; }
          for (let j = 0; j <= i; j++) A[i][j] /= z;
          for (let k = 0; k < hd; k++) { let s = 0; for (let j = 0; j <= i; j++) s += A[i][j] * B.v[j][a + k]; B.mix[i][a + k] = s; }
        }
        B.scores.push(S); B.att.push(A);
      }
      B.proj = addb(mm(B.mix, P[p + "attn.proj.W"]), P[p + "attn.proj.b"]);
      B.x_mid = add(x, B.proj);
      [B.n2, B.ln2] = lnFwd(B.x_mid, P[p + "ln2.g"], P[p + "ln2.b"]);
      B.pre = addb(mm(B.n2, P[p + "mlp.up.W"]), P[p + "mlp.up.b"]);
      B.up = B.pre.map(r => r.map(gelu));
      B.down = addb(mm(B.up, P[p + "mlp.down.W"]), P[p + "mlp.down.b"]);
      B.x_out = add(B.x_mid, B.down);
      x = B.x_out; C.blocks.push(B);
    }
    [C.hf, C.lnf] = lnFwd(x, P["ln_f.g"], P["ln_f.b"]);
    C.logits = mm(C.hf, T(P["embed.tok"]));
    C.lse = C.logits.map(r => { const m = Math.max(...r); return m + Math.log(r.reduce((s, v) => s + Math.exp(v - m), 0)); });
    C.logp = C.logits.map((r, i) => r.map(v => v - C.lse[i]));
    return C;
  }
  const loss = (C, tg) => -tg.reduce((s, t, i) => s + C.logp[i][t], 0) / tg.length;

  // ------------------------------------------------------------------------------- backward
  function backward(P, C, tg, cfg, scale) {
    const Tn = C.ids.length, d = cfg.d, H = cfg.heads, hd = d / H, n = scale || tg.length, G = {};
    for (const k in P) G[k] = Array.isArray(P[k][0]) ? P[k].map(r => r.map(() => 0)) : P[k].map(() => 0);
    const dlog = C.logp.map((r, i) => r.map((v, j) => (Math.exp(v) - (j === tg[i] ? 1 : 0)) / n));
    G.dlogits = dlog;
    const gE = mm(T(dlog), C.hf); gE.forEach((r, i) => r.forEach((v, j) => (G["embed.tok"][i][j] += v)));
    const dhf = mm(dlog, P["embed.tok"]); G.dhf = dhf;
    let dx; [dx, G["ln_f.g"], G["ln_f.b"]] = lnBwd(dhf, C.lnf, P["ln_f.g"]);
    G.blocks = [];
    for (let l = cfg.layers - 1; l >= 0; l--) {
      const p = `block${l}.`, B = C.blocks[l], D = {};
      D.x_out = dx; D.down = dx;
      G[p + "mlp.down.W"] = mm(T(B.up), dx); G[p + "mlp.down.b"] = colSum(dx);
      D.up = mm(dx, T(P[p + "mlp.down.W"]));
      D.pre = D.up.map((r, i) => r.map((v, j) => v * geluSlope(B.pre[i][j])));
      G[p + "mlp.up.W"] = mm(T(B.n2), D.pre); G[p + "mlp.up.b"] = colSum(D.pre);
      D.n2 = mm(D.pre, T(P[p + "mlp.up.W"]));
      let dln; [dln, G[p + "ln2.g"], G[p + "ln2.b"]] = lnBwd(D.n2, B.ln2, P[p + "ln2.g"]);
      D.x_mid = add(dx, dln); D.proj = D.x_mid;
      G[p + "attn.proj.W"] = mm(T(B.mix), D.proj); G[p + "attn.proj.b"] = colSum(D.proj);
      D.mix = mm(D.proj, T(P[p + "attn.proj.W"]));
      const dq = zeros(Tn, d), dk = zeros(Tn, d), dv = zeros(Tn, d); D.att = []; D.scores = [];
      for (let h = 0; h < H; h++) {
        const a = h * hd, A = B.att[h], dA = zeros(Tn, Tn), dS = zeros(Tn, Tn);
        for (let i = 0; i < Tn; i++) for (let j = 0; j <= i; j++) { let s = 0; for (let k = 0; k < hd; k++) s += D.mix[i][a + k] * B.v[j][a + k]; dA[i][j] = s; }
        for (let j = 0; j < Tn; j++) for (let k = 0; k < hd; k++) { let s = 0; for (let i = j; i < Tn; i++) s += A[i][j] * D.mix[i][a + k]; dv[j][a + k] = s; }
        for (let i = 0; i < Tn; i++) { let r = 0; for (let j = 0; j <= i; j++) r += dA[i][j] * A[i][j]; for (let j = 0; j <= i; j++) dS[i][j] = A[i][j] * (dA[i][j] - r); }
        for (let i = 0; i < Tn; i++) for (let k = 0; k < hd; k++) { let s = 0; for (let j = 0; j <= i; j++) s += dS[i][j] * B.k[j][a + k]; dq[i][a + k] = s / Math.sqrt(hd); }
        for (let j = 0; j < Tn; j++) for (let k = 0; k < hd; k++) { let s = 0; for (let i = j; i < Tn; i++) s += dS[i][j] * B.q[i][a + k]; dk[j][a + k] = s / Math.sqrt(hd); }
        D.att.push(dA); D.scores.push(dS);
      }
      D.qkv = dq.map((r, i) => r.concat(dk[i], dv[i]));
      G[p + "attn.qkv.W"] = mm(T(B.n1), D.qkv); G[p + "attn.qkv.b"] = colSum(D.qkv);
      D.n1 = mm(D.qkv, T(P[p + "attn.qkv.W"]));
      [dln, G[p + "ln1.g"], G[p + "ln1.b"]] = lnBwd(D.n1, B.ln1, P[p + "ln1.g"]);
      dx = add(D.x_mid, dln); D.x_in = dx;
      G.blocks[l] = D;
    }
    G.dx0 = dx;
    C.ids.forEach((id, t) => dx[t].forEach((v, j) => (G["embed.tok"][id][j] += v)));
    dx.forEach((r, t) => r.forEach((v, j) => (G["embed.pos"][t][j] += v)));
    return G;
  }
  function sgdStep(P, G, lr) {
    const Q = {};
    for (const k in P) Q[k] = Array.isArray(P[k][0]) ? P[k].map((r, i) => r.map((v, j) => v - lr * G[k][i][j])) : P[k].map((v, j) => v - lr * G[k][j]);
    return Q;
  }
  function generate(P, tok, prompt, cfg, maxNew = 30) {
    const start = tok.encode(prompt), ids = start.slice(), steps = [];
    while (steps.length < maxNew && ids.length < cfg.ctx) {
      const C = forward(P, ids, cfg), lp = C.logp[C.logp.length - 1];
      let nxt = 0; for (let v = 1; v < lp.length; v++) if (lp[v] > lp[nxt]) nxt = v;
      const order = lp.map((v, i) => i).sort((a, b) => lp[b] - lp[a]).slice(0, 5);
      steps.push({ id: nxt, logp: lp[nxt], top: order.map(i => [i, lp[i]]), C });
      ids.push(nxt);
      if (tok.decode(ids.slice(start.length)).includes("\n")) break;
    }
    return { ids, start: start.length, steps };
  }

  const cache = {};
  function load(kind) {
    if (cache[kind]) return cache[kind];
    const S = root.SLM_MODELS, m = S.models[kind];
    return (cache[kind] = { cfg: S.cfg, lines: S.lines, tok: tokenizer(kind, m), untrained: unpack(m.untrained), trained: unpack(m.trained) });
  }
  root.SLM = { load, tokenizer, unpack, forward, backward, loss, sgdStep, generate, gelu, geluSlope, lnFwd, mm, T };
})(typeof window !== "undefined" ? window : globalThis);
