/*
 * trainer.js - train a transformer from scratch, in your browser, with the SAME math as the Python package.
 *
 * Python file (transparent_transformer/)   what it becomes here
 *   tokenizer.py    BPETokenizer.train / encode     -> BPE.train(), bpe.encode(), bpe.decode()
 *   embedding.py    Embedding.forward / backward    -> Model.forward() first lines, Model.backward() last lines
 *   layers.py       Linear, LayerNorm, GELU         -> linF/linB, lnF/lnB, geluF/geluB
 *   attention.py    CausalSelfAttention             -> attnF / attnB
 *   transformer.py  GPT (pre-norm, tied embeddings) -> Model
 *   loss.py         cross_entropy                   -> crossEntropy()
 *   optimizer.py    AdamW, clip_gradients, cosine_schedule -> AdamW, clipGradients(), cosineSchedule()
 *   sampling.py     sample_next, generate           -> sampleNext(), Model.generate()
 *
 * tests/test_trainer_js.py runs this file under Node and checks it against the Python code: same tokenizer merges,
 * same loss, same gradients and the same weights after AdamW steps, to float32 rounding.
 */
(function (root, factory) {
  const api = factory();
  if (typeof module === "object" && module.exports) module.exports = api; else root.Trainer = api;
})(typeof self !== "undefined" ? self : this, function TrainerFactory() {
  "use strict";

  // ------------------------------------------------------------------------------------------ random numbers
  function rng(seed) {                                          // mulberry32: small, fast, reproducible
    let a = seed >>> 0;
    const next = () => { a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
    next.normal = () => { let u = 0; while (u === 0) u = next(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * next()); };
    next.int = n => Math.floor(next() * n);
    return next;
  }

  // ------------------------------------------------------------------------------------------ tokenizer (tokenizer.py)
  const SPECIAL = ["<|user|>", "<|assistant|>", "<|end|>"];
  const WORD = / ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+/g;
  const enc = new TextEncoder(), dec = new TextDecoder();
  function mergeIds(ids, a, b, id) {
    const out = [];
    for (let i = 0; i < ids.length; i++) { if (i < ids.length - 1 && ids[i] === a && ids[i + 1] === b) { out.push(id); i++; } else out.push(ids[i]); }
    return out;
  }
  class BPE {
    constructor(merges = []) {
      this.merges = merges.map(m => [m[0], m[1]]);
      this.vocab = []; for (let i = 0; i < 256; i++) this.vocab.push(Uint8Array.of(i));
      this.ranks = new Map();
      this.merges.forEach(([a, b], i) => { const v = new Uint8Array(this.vocab[a].length + this.vocab[b].length); v.set(this.vocab[a]); v.set(this.vocab[b], this.vocab[a].length); this.vocab.push(v); this.ranks.set(a * 65536 + b, i); });
      this.special = {}; SPECIAL.forEach((s, i) => { this.special[s] = 256 + this.merges.length + i; this.vocab.push(enc.encode(s)); });
      this.cache = new Map();
    }
    get vocabSize() { return this.vocab.length; }
    // Learn merges from text. onMerge(step, entry) lets a page animate it. Same tie-break as Python: count, then smaller ids.
    static train(text, vocabSize, onMerge) {
      const n = vocabSize - 256 - SPECIAL.length, counts = new Map();
      for (const w of text.match(WORD) || []) counts.set(w, (counts.get(w) || 0) + 1);
      const words = [...counts.keys()], freq = words.map(w => counts.get(w)), ids = words.map(w => Array.from(enc.encode(w)));
      const merges = [], bytesOf = []; for (let i = 0; i < 256; i++) bytesOf.push([i]);
      for (let step = 0; step < n; step++) {
        const pc = new Map();
        for (let w = 0; w < ids.length; w++) { const a = ids[w], c = freq[w]; for (let i = 0; i < a.length - 1; i++) { const key = a[i] * 65536 + a[i + 1]; pc.set(key, (pc.get(key) || 0) + c); } }
        if (!pc.size) break;
        let best = -1, bc = -1;
        for (const [key, c] of pc) if (c > bc || (c === bc && key < best)) { best = key; bc = c; }
        const a = Math.floor(best / 65536), b = best % 65536, id = 256 + step;
        merges.push([a, b]); bytesOf.push(bytesOf[a].concat(bytesOf[b]));
        for (let w = 0; w < ids.length; w++) if (ids[w].length > 1) ids[w] = mergeIds(ids[w], a, b, id);
        if (onMerge) onMerge(step, { left: dec.decode(Uint8Array.from(bytesOf[a])), right: dec.decode(Uint8Array.from(bytesOf[b])), count: bc });
      }
      return new BPE(merges);
    }
    encodeWord(w) {
      let r = this.cache.get(w); if (r) return r;
      let ids = Array.from(enc.encode(w));
      while (ids.length > 1) {
        let best = -1, br = Infinity;
        for (let i = 0; i < ids.length - 1; i++) { const rk = this.ranks.get(ids[i] * 65536 + ids[i + 1]); if (rk !== undefined && rk < br) { br = rk; best = i; } }
        if (best < 0) break;
        ids = mergeIds(ids, ids[best], ids[best + 1], 256 + br);
      }
      this.cache.set(w, ids); return ids;
    }
    encode(text) {
      const out = [], re = new RegExp("(" + SPECIAL.map(s => s.replace(/[|]/g, "\\|")).join("|") + ")");
      for (const chunk of text.split(re)) {
        if (this.special[chunk] !== undefined) out.push(this.special[chunk]);
        else if (chunk) for (const w of chunk.match(WORD) || []) out.push(...this.encodeWord(w));
      }
      return out;
    }
    decode(ids) { const parts = ids.map(i => this.vocab[i]), n = parts.reduce((s, p) => s + p.length, 0), b = new Uint8Array(n); let o = 0; for (const p of parts) { b.set(p, o); o += p.length; } return dec.decode(b); }
    tokenStr(i) { return dec.decode(this.vocab[i]); }
  }

  // ------------------------------------------------------------------------------------------ layers (layers.py, attention.py)
  // Every activation is a flat Float32Array of N rows (N = batch x time). W is (nin x nout), row-major, like numpy.
  // All matrix products go through one kernel, C = A·Bᵀ, written as dot products of rows (fast in JavaScript).
  function tr(A, r, c) { const o = new Float32Array(r * c); for (let i = 0; i < r; i++) { const io = i * c; for (let j = 0; j < c; j++) o[j * r + i] = A[io + j]; } return o; }
  function mmABt(A, Bt, n, m, k, C, acc) {                    // C[i,j] (+)= Σ_p A[i,p]·Bt[j,p]     A:(n×k)  Bt:(m×k)  C:(n×m)
    C = C || new Float32Array(n * m);
    for (let i = 0; i < n; i++) {
      const ao = i * k, co = i * m;
      for (let j = 0; j < m; j++) {
        const bo = j * k; let s0 = 0, s1 = 0, s2 = 0, s3 = 0, p = 0;
        for (; p + 3 < k; p += 4) { s0 += A[ao + p] * Bt[bo + p]; s1 += A[ao + p + 1] * Bt[bo + p + 1]; s2 += A[ao + p + 2] * Bt[bo + p + 2]; s3 += A[ao + p + 3] * Bt[bo + p + 3]; }
        for (; p < k; p++) s0 += A[ao + p] * Bt[bo + p];
        const s = s0 + s1 + s2 + s3; if (acc) C[co + j] += s; else C[co + j] = s;
      }
    }
    return C;
  }
  function linF(x, N, nin, W, b, nout) {                       // y = x·W + b
    const y = mmABt(x, tr(W, nin, nout), N, nout, nin);
    for (let n = 0; n < N; n++) { const o = n * nout; for (let j = 0; j < nout; j++) y[o + j] += b[j]; }
    return y;
  }
  function linB(dy, x, N, nin, nout, W, gW, gb) {             // dW = xᵀ·dy, db = Σ dy, dx = dy·Wᵀ
    for (let n = 0; n < N; n++) { const o = n * nout; for (let j = 0; j < nout; j++) gb[j] += dy[o + j]; }
    mmABt(tr(x, N, nin), tr(dy, N, nout), nin, nout, N, gW, true);
    return mmABt(dy, W, N, nin, nout);
  }
  function lnF(x, N, d, g, b) {                               // y = g·(x − μ)/√(σ² + ε) + b
    const y = new Float32Array(N * d), xhat = new Float32Array(N * d), std = new Float32Array(N);
    for (let n = 0; n < N; n++) {
      const o = n * d; let mu = 0; for (let i = 0; i < d; i++) mu += x[o + i]; mu /= d;
      let v = 0; for (let i = 0; i < d; i++) { const c = x[o + i] - mu; v += c * c; } v /= d;
      const s = Math.sqrt(v + 1e-5); std[n] = s;
      for (let i = 0; i < d; i++) { const h = (x[o + i] - mu) / s; xhat[o + i] = h; y[o + i] = h * g[i] + b[i]; }
    }
    return { y, xhat, std };
  }
  function lnB(dy, c, N, d, g, gg, gb) {
    const dx = new Float32Array(N * d), xh = c.xhat;
    for (let n = 0; n < N; n++) {
      const o = n * d; let m1 = 0, m2 = 0;
      for (let i = 0; i < d; i++) { gg[i] += dy[o + i] * xh[o + i]; gb[i] += dy[o + i]; const dh = dy[o + i] * g[i]; m1 += dh; m2 += dh * xh[o + i]; }
      m1 /= d; m2 /= d;
      for (let i = 0; i < d; i++) dx[o + i] = (dy[o + i] * g[i] - m1 - xh[o + i] * m2) / c.std[n];
    }
    return dx;
  }
  const GA = Math.sqrt(2 / Math.PI), GB = 0.044715;
  function geluF(x) { const t = new Float32Array(x.length), y = new Float32Array(x.length); for (let i = 0; i < x.length; i++) { const v = x[i]; t[i] = Math.tanh(GA * (v + GB * v * v * v)); y[i] = 0.5 * v * (1 + t[i]); } return { y, t }; }
  function geluB(dy, x, t) { const dx = new Float32Array(x.length); for (let i = 0; i < x.length; i++) { const v = x[i], ti = t[i]; dx[i] = dy[i] * (0.5 * (1 + ti) + 0.5 * v * (1 - ti * ti) * GA * (1 + 3 * GB * v * v)); } return dx; }

  function attnF(qkv, B, T, D, H) {                           // softmax(QKᵀ/√hd + causal mask)·V, head by head
    const hd = D / H, sc = 1 / Math.sqrt(hd), out = new Float32Array(B * T * D), w = new Float32Array(B * H * T * T);
    for (let b = 0; b < B; b++) for (let h = 0; h < H; h++) {
      const wo = (b * H + h) * T * T;
      for (let t = 0; t < T; t++) {
        const qo = (b * T + t) * 3 * D + h * hd; let mx = -Infinity;
        for (let s = 0; s <= t; s++) { const ko = (b * T + s) * 3 * D + D + h * hd; let dot = 0; for (let j = 0; j < hd; j++) dot += qkv[qo + j] * qkv[ko + j]; dot *= sc; w[wo + t * T + s] = dot; if (dot > mx) mx = dot; }
        let z = 0; for (let s = 0; s <= t; s++) { const e = Math.exp(w[wo + t * T + s] - mx); w[wo + t * T + s] = e; z += e; }
        const oo = (b * T + t) * D + h * hd;
        for (let s = 0; s <= t; s++) { const a = w[wo + t * T + s] /= z, vo = (b * T + s) * 3 * D + 2 * D + h * hd; for (let j = 0; j < hd; j++) out[oo + j] += a * qkv[vo + j]; }
      }
    }
    return { out, w };
  }
  function attnB(dout, qkv, w, B, T, D, H) {
    const hd = D / H, sc = 1 / Math.sqrt(hd), dqkv = new Float32Array(B * T * 3 * D), dW = new Float64Array(T);
    for (let b = 0; b < B; b++) for (let h = 0; h < H; h++) {
      const wo = (b * H + h) * T * T;
      for (let t = 0; t < T; t++) {
        const doo = (b * T + t) * D + h * hd; let dot = 0;
        for (let s = 0; s <= t; s++) {                           // dweights = dout·Vᵀ ; dV += weightsᵀ·dout
          const vo = (b * T + s) * 3 * D + 2 * D + h * hd, a = w[wo + t * T + s]; let g = 0;
          for (let j = 0; j < hd; j++) { g += dout[doo + j] * qkv[vo + j]; dqkv[vo + j] += a * dout[doo + j]; }
          dW[s] = g; dot += g * a;
        }
        const qo = (b * T + t) * 3 * D + h * hd;
        for (let s = 0; s <= t; s++) {                           // softmax backward, then the 1/√hd, then dQ and dK
          const ds = w[wo + t * T + s] * (dW[s] - dot) * sc, ko = (b * T + s) * 3 * D + D + h * hd;
          if (ds === 0) continue;
          for (let j = 0; j < hd; j++) { dqkv[qo + j] += ds * qkv[ko + j]; dqkv[ko + j] += ds * qkv[qo + j]; }
        }
      }
    }
    return dqkv;
  }

  // ------------------------------------------------------------------------------------------ the model (transformer.py)
  function paramShapes(c) {
    const s = { "embed.tok": [c.vocab_size, c.d_model], "embed.pos": [c.context_length, c.d_model] }, D = c.d_model, F = c.d_ff;
    for (let l = 0; l < c.n_layers; l++) {
      const p = `block${l}.`;
      Object.assign(s, { [p + "ln1.g"]: [D], [p + "ln1.b"]: [D], [p + "attn.qkv.W"]: [D, 3 * D], [p + "attn.qkv.b"]: [3 * D], [p + "attn.proj.W"]: [D, D], [p + "attn.proj.b"]: [D],
        [p + "ln2.g"]: [D], [p + "ln2.b"]: [D], [p + "mlp.up.W"]: [D, F], [p + "mlp.up.b"]: [F], [p + "mlp.down.W"]: [F, D], [p + "mlp.down.b"]: [D] });
    }
    s["ln_f.g"] = [D]; s["ln_f.b"] = [D];
    return s;
  }
  function paramCount(c) { return Object.values(paramShapes(c)).reduce((a, sh) => a + sh.reduce((x, y) => x * y, 1), 0); }

  class Model {
    constructor(cfg, params) {
      this.cfg = cfg; this.shapes = paramShapes(cfg); this.p = {};
      const r = rng(cfg.seed || 1337), outStd = 0.02 / Math.sqrt(2 * cfg.n_layers);
      for (const [k, sh] of Object.entries(this.shapes)) {
        const n = sh.reduce((a, b) => a * b, 1);
        if (params && params[k]) { this.p[k] = Float32Array.from(params[k]); continue; }
        const a = new Float32Array(n);
        if (k.endsWith(".g")) a.fill(1);
        else if (sh.length === 2) { const sd = (k.endsWith("attn.proj.W") || k.endsWith("mlp.down.W")) ? outStd : 0.02; for (let i = 0; i < n; i++) a[i] = r.normal() * sd; }
        this.p[k] = a;
      }
    }
    get nParams() { return paramCount(this.cfg); }
    zeroGrads() { this.g = {}; for (const [k, v] of Object.entries(this.p)) this.g[k] = new Float32Array(v.length); return this.g; }

    forward(ids, B, T, capture) {                            // ids: Int32Array(B·T) -> logits Float32Array(B·T·V)
      const c = this.cfg, D = c.d_model, V = c.vocab_size, F = c.d_ff, H = c.n_heads, N = B * T, P = this.p, tok = P["embed.tok"], pos = P["embed.pos"];
      let x = new Float32Array(N * D);
      for (let n = 0; n < N; n++) { const t = n % T, io = ids[n] * D, po = t * D, o = n * D; for (let i = 0; i < D; i++) x[o + i] = tok[io + i] + pos[po + i]; }
      const cache = { ids, B, T, blocks: [] }, stream = capture ? [x] : null, attn = capture ? [] : null;
      for (let l = 0; l < c.n_layers; l++) {
        const p = `block${l}.`, k = {};
        k.x0 = x; k.ln1 = lnF(x, N, D, P[p + "ln1.g"], P[p + "ln1.b"]);
        k.qkv = linF(k.ln1.y, N, D, P[p + "attn.qkv.W"], P[p + "attn.qkv.b"], 3 * D);
        k.att = attnF(k.qkv, B, T, D, H);
        const a = linF(k.att.out, N, D, P[p + "attn.proj.W"], P[p + "attn.proj.b"], D);
        const x1 = new Float32Array(N * D); for (let i = 0; i < x1.length; i++) x1[i] = x[i] + a[i];
        k.x1 = x1; k.ln2 = lnF(x1, N, D, P[p + "ln2.g"], P[p + "ln2.b"]);
        k.up = linF(k.ln2.y, N, D, P[p + "mlp.up.W"], P[p + "mlp.up.b"], F);
        k.gelu = geluF(k.up);
        const m = linF(k.gelu.y, N, F, P[p + "mlp.down.W"], P[p + "mlp.down.b"], D);
        x = new Float32Array(N * D); for (let i = 0; i < x.length; i++) x[i] = x1[i] + m[i];
        cache.blocks.push(k);
        if (capture) { stream.push(x); attn.push(k.att.w); }
      }
      cache.lnf = lnF(x, N, D, P["ln_f.g"], P["ln_f.b"]);
      const h = cache.lnf.y, logits = mmABt(h, tok, N, V, D);     // logits = h·Eᵀ (weight tying)
      this.cache = cache; if (capture) this.captured = { stream, attn };
      return logits;
    }

    backward(dlogits) {                                         // fills this.g with dLoss/dθ for every θ
      const c = this.cfg, D = c.d_model, V = c.vocab_size, F = c.d_ff, H = c.n_heads, { ids, B, T, blocks, lnf } = this.cache, N = B * T, P = this.p, G = this.zeroGrads();
      const tok = P["embed.tok"], gtok = G["embed.tok"], h = lnf.y;
      const dh = mmABt(dlogits, tr(tok, V, D), N, D, V);          // weight tying: the output layer is the embedding table,
      mmABt(tr(dlogits, N, V), tr(h, N, D), V, D, N, gtok, true); // so it receives dlogitsᵀ·h on top of the embedding gradient
      let dx = lnB(dh, lnf, N, D, P["ln_f.g"], G["ln_f.g"], G["ln_f.b"]);
      const gs = this.keepStreamGrads ? [dx] : null;            // optional: dLoss/dstream at every residual point, last first
      for (let l = c.n_layers - 1; l >= 0; l--) {               // walk the blocks in reverse
        const p = `block${l}.`, k = blocks[l];
        const dg = linB(dx, k.gelu.y, N, F, D, P[p + "mlp.down.W"], G[p + "mlp.down.W"], G[p + "mlp.down.b"]);
        const du = geluB(dg, k.up, k.gelu.t);
        const dl2 = linB(du, k.ln2.y, N, D, F, P[p + "mlp.up.W"], G[p + "mlp.up.W"], G[p + "mlp.up.b"]);
        const dx1 = lnB(dl2, k.ln2, N, D, P[p + "ln2.g"], G[p + "ln2.g"], G[p + "ln2.b"]);
        for (let i = 0; i < dx1.length; i++) dx1[i] += dx[i];   // residual: the gradient is copied to both branches
        const da = linB(dx1, k.att.out, N, D, D, P[p + "attn.proj.W"], G[p + "attn.proj.W"], G[p + "attn.proj.b"]);
        const dqkv = attnB(da, k.qkv, k.att.w, B, T, D, H);
        const dl1 = linB(dqkv, k.ln1.y, N, D, 3 * D, P[p + "attn.qkv.W"], G[p + "attn.qkv.W"], G[p + "attn.qkv.b"]);
        const dx0 = lnB(dl1, k.ln1, N, D, P[p + "ln1.g"], G[p + "ln1.g"], G[p + "ln1.b"]);
        for (let i = 0; i < dx0.length; i++) dx0[i] += dx1[i];
        if (gs) gs.push(dx1, dx0);
        dx = dx0;
      }
      const gpos = G["embed.pos"];                              // embedding: scatter-add into the rows that were looked up
      for (let n = 0; n < N; n++) { const io = ids[n] * D, po = (n % T) * D, o = n * D; for (let i = 0; i < D; i++) { gtok[io + i] += dx[o + i]; gpos[po + i] += dx[o + i]; } }
      if (gs) this.streamGrads = gs.reverse();                  // [embedding, after attention 0, after MLP 0, ...] like the forward stream
      return G;
    }

    lastLogits(ids) {                                           // next-token scores for one sequence
      const T = Math.min(ids.length, this.cfg.context_length), w = Int32Array.from(ids.slice(-T));
      const lg = this.forward(w, 1, T, false), V = this.cfg.vocab_size; return lg.slice((T - 1) * V, T * V);
    }
    generate(ids, n, opt = {}, r = rng(opt.seed || 1)) {
      const out = [], all = ids.slice();
      for (let i = 0; i < n; i++) { const t = sampleNext(this.lastLogits(all), opt, r); if (t === opt.stop) break; out.push(t); all.push(t); }
      return out;
    }
  }

  // ------------------------------------------------------------------------------------------ loss (loss.py) and sampling (sampling.py)
  function crossEntropy(logits, targets, N, V) {               // mean over N positions; dlogits = (softmax − one-hot)/N
    const d = new Float32Array(N * V); let loss = 0;
    for (let n = 0; n < N; n++) {
      const o = n * V; let mx = -Infinity; for (let v = 0; v < V; v++) if (logits[o + v] > mx) mx = logits[o + v];
      let z = 0; for (let v = 0; v < V; v++) z += Math.exp(logits[o + v] - mx);
      const lz = Math.log(z), y = targets[n];
      loss -= logits[o + y] - mx - lz;
      for (let v = 0; v < V; v++) d[o + v] = Math.exp(logits[o + v] - mx - lz) / N;
      d[o + y] -= 1 / N;
    }
    return { loss: loss / N, dlogits: d };
  }
  function softmax(l, T = 1) { let m = -Infinity; for (const v of l) if (v > m) m = v; const e = Array.from(l, v => Math.exp((v - m) / T)), z = e.reduce((a, b) => a + b, 0); return e.map(v => v / z); }
  function sampleNext(logits, o = {}, r = Math.random) {
    const T = o.temperature ?? 0.8; if (T <= 0) { let b = 0; for (let i = 1; i < logits.length; i++) if (logits[i] > logits[b]) b = i; return b; }
    let p = softmax(logits, T), keep = p.map(() => true);
    if (o.top_k && o.top_k < p.length) { const kth = [...p].sort((a, b) => b - a)[o.top_k - 1]; keep = p.map(v => v >= kth); }
    if (o.top_p && o.top_p < 1) { const idx = p.map((v, i) => i).filter(i => keep[i]).sort((a, b) => p[b] - p[a]), z = idx.reduce((a, i) => a + p[i], 0); let c = 0; const nk = new Set(); for (const i of idx) { nk.add(i); c += p[i] / z; if (c >= o.top_p) break; } keep = keep.map((k, i) => k && nk.has(i)); }
    const z = p.reduce((a, v, i) => a + (keep[i] ? v : 0), 0); let u = r() * z;
    for (let i = 0; i < p.length; i++) if (keep[i]) { u -= p[i]; if (u <= 0) return i; }
    return p.length - 1;
  }

  // ------------------------------------------------------------------------------------------ optimizer (optimizer.py)
  function clipGradients(G, maxNorm = 1) {
    let s = 0; for (const g of Object.values(G)) for (let i = 0; i < g.length; i++) s += g[i] * g[i];
    const total = Math.sqrt(s);
    if (total > maxNorm) { const f = maxNorm / (total + 1e-6); for (const g of Object.values(G)) for (let i = 0; i < g.length; i++) g[i] *= f; }
    return total;
  }
  function cosineSchedule(step, total, peak, warmup = 50, floor = 0.1) {
    if (step < warmup) return peak * (step + 1) / warmup;
    const pr = (step - warmup) / Math.max(1, total - warmup);
    return peak * (floor + (1 - floor) * 0.5 * (1 + Math.cos(Math.PI * pr)));
  }
  class AdamW {
    constructor(model, b1 = 0.9, b2 = 0.95, eps = 1e-8, wd = 0.01) {
      this.model = model; this.b1 = b1; this.b2 = b2; this.eps = eps; this.wd = wd; this.t = 0; this.m = {}; this.v = {};
      for (const [k, p] of Object.entries(model.p)) { this.m[k] = new Float32Array(p.length); this.v[k] = new Float32Array(p.length); }
    }
    // watch = {name, index}: returns every number in that one weight's update, for the step inspector
    step(G, lr, watch) {
      const { b1, b2, eps, wd } = this; this.t++; const c1 = 1 - b1 ** this.t, c2 = 1 - b2 ** this.t; let rec = null;
      for (const [k, p] of Object.entries(this.model.p)) {
        const g = G[k], m = this.m[k], v = this.v[k], decay = this.model.shapes[k].length > 1;
        for (let i = 0; i < p.length; i++) {
          const w0 = p[i];
          m[i] = b1 * m[i] + (1 - b1) * g[i]; v[i] = b2 * v[i] + (1 - b2) * g[i] * g[i];
          const mh = m[i] / c1, vh = v[i] / c2;
          if (decay) p[i] *= 1 - lr * wd;
          p[i] -= lr * mh / (Math.sqrt(vh) + eps);
          if (watch && watch.name === k && watch.index === i) rec = { name: k, index: i, g: g[i], m: m[i], v: v[i], mh, vh, lr, decay, before: w0, after: p[i], t: this.t };
        }
      }
      return rec;
    }
  }

  // ------------------------------------------------------------------------------------------ a whole training run
  // A Run owns data, model and optimizer and advances one step at a time, so a page (or worker) can draw between steps.
  class Run {
    constructor(o) {
      this.o = o; this.bpe = o.bpe; this.cfg = Object.assign({ seed: 1337 }, o.cfg, { vocab_size: o.bpe.vocabSize });
      const all = this.bpe.encode(o.text), split = Math.floor(all.length * 0.95);
      this.train = Int32Array.from(all.slice(0, split)); this.val = Int32Array.from(all.slice(split));
      this.model = new Model(this.cfg); this.opt = new AdamW(this.model); this.r = rng(this.cfg.seed); this.step = 0;
      const vr = rng(0), T = this.cfg.context_length, VB = Math.min(16, Math.max(1, Math.floor((this.val.length - T - 1) / T)));
      this.valBatch = this.batch(this.val.length > T + 1 ? this.val : this.train, VB, vr);
    }
    batch(data, B, r) {
      const T = this.cfg.context_length, x = new Int32Array(B * T), y = new Int32Array(B * T);
      for (let b = 0; b < B; b++) { const s = r.int(data.length - T - 1); for (let t = 0; t < T; t++) { x[b * T + t] = data[s + t]; y[b * T + t] = data[s + t + 1]; } }
      return { x, y, B };
    }
    valLoss() { const { x, y, B } = this.valBatch, T = this.cfg.context_length, V = this.cfg.vocab_size; return crossEntropy(this.model.forward(x, B, T), y, B * T, V).loss; }
    // forward -> loss -> backward on some windows, with any copy of the model (the main one, or a helper thread's)
    static gradOn(model, x, y, B, T, V) {
      const logits = model.forward(x, B, T), ce = crossEntropy(logits, y, B * T, V);
      return { loss: ce.loss, G: model.backward(ce.dlogits), logits, dlogits: ce.dlogits };
    }
    trainStep(inspect) {                                       // one thread: forward -> loss -> backward -> clip -> AdamW
      const B = this.o.batch, T = this.cfg.context_length, V = this.cfg.vocab_size, { x, y } = this.batch(this.train, B, this.r);
      const r = Run.gradOn(this.model, x, y, B, T, V);
      return this.finish(r.G, r.loss, inspect ? { x, y, B, logits: r.logits, dlogits: r.dlogits } : null);
    }
    // Several threads: split the batch's windows, compute each share's mean gradient in parallel, then average them
    // weighted by share size. That is exactly the full-batch gradient: the loss is a mean over windows.
    // remotes[i](x, y, B) -> Promise<{loss, G}> runs gradOn on a helper's copy of the current weights.
    async trainStepParallel(remotes, inspect) {
      const B = this.o.batch, T = this.cfg.context_length, V = this.cfg.vocab_size, { x, y } = this.batch(this.train, B, this.r);
      const k = Math.min(remotes.length + 1, B), sizes = [...Array(k)].map((_, i) => Math.floor(B / k) + (i < B % k ? 1 : 0));
      const shares = []; let off = 0;
      for (const n of sizes) { shares.push([x.slice(off * T, (off + n) * T), y.slice(off * T, (off + n) * T), n]); off += n; }
      const own = shares.pop(), jobs = shares.map(([xs, ys, n], i) => remotes[i](xs, ys, n));
      const mine = Run.gradOn(this.model, own[0], own[1], own[2], T, V), res = await Promise.all(jobs);
      const G = mine.G, w0 = own[2] / B; let loss = mine.loss * w0;
      for (const g of Object.values(G)) for (let i = 0; i < g.length; i++) g[i] *= w0;
      res.forEach((r, j) => { const w = shares[j][2] / B; loss += r.loss * w; for (const [key, g] of Object.entries(r.G)) { const t = G[key]; for (let i = 0; i < g.length; i++) t[i] += w * g[i]; } });
      return this.finish(G, loss, inspect ? { x: own[0], y: own[1], B: own[2], logits: mine.logits, dlogits: mine.dlogits } : null);
    }
    finish(G, loss, ins) {                                     // clip -> learning rate -> AdamW (and record one step for the page)
      const gnorm = clipGradients(G, 1), lr = cosineSchedule(this.step, this.o.steps, this.o.lr), T = this.cfg.context_length, V = this.cfg.vocab_size;
      let watch = null, look = null;
      if (ins) {                                              // the weight with the biggest (clipped) gradient this step
        let best = 0; for (const [k, g] of Object.entries(G)) for (let i = 0; i < g.length; i++) if (Math.abs(g[i]) > best) { best = Math.abs(g[i]); watch = { name: k, index: i }; }
        const { x, y, B, logits, dlogits } = ins, n = (B - 1) * T + (T - 1), o = n * V, p = softmax(logits.slice(o, o + V)), top = p.map((v, i) => [i, v]).sort((a, b) => b[1] - a[1]).slice(0, 6);
        look = { context: Array.from(x.slice((B - 1) * T, B * T)), target: y[n], p_target: p[y[n]], top, dl: top.map(([i]) => (dlogits[o + i] * B * T)), dl_target: dlogits[o + y[n]] * B * T };
      }
      const rec = this.opt.step(G, lr, watch);
      this.step++;
      return { step: this.step, loss, lr, gnorm, rec, look };
    }
    sample(prompt, n = 24, opt = { temperature: 0.7, top_k: 20, seed: 1 }) { const ids = this.bpe.encode(prompt); return prompt + this.bpe.decode(this.model.generate(ids, n, opt)); }
    exportJSON(log) { return exportModel(this.model, this.bpe, { steps: this.step, log: log || null }); }
  }
  function b64(f32) { const u = new Uint8Array(f32.buffer, f32.byteOffset, f32.byteLength); let s = ""; for (let i = 0; i < u.length; i += 0x8000) s += String.fromCharCode.apply(null, u.subarray(i, i + 0x8000)); return (typeof btoa === "function" ? btoa(s) : Buffer.from(s, "binary").toString("base64")); }
  function unb64(s) { const bin = typeof atob === "function" ? atob(s) : Buffer.from(s, "base64").toString("binary"), u = new Uint8Array(bin.length); for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i); return new Float32Array(u.buffer); }
  // One file format for both engines: config, tokenizer merges, and every weight as base64 float32 (little-endian).
  // tools/import_browser_model.py turns it into base.npz + tokenizer.json for the Python package.
  function exportModel(model, bpe, extra) {
    const params = {}; for (const [k, v] of Object.entries(model.p)) params[k] = { shape: model.shapes[k], data: b64(v) };
    return Object.assign({ format: "transparent-transformer/v1", config: model.cfg, merges: bpe.merges, params }, extra || {});
  }
  function importJSON(j) { const params = {}; for (const [k, v] of Object.entries(j.params)) params[k] = unb64(v.data); return { bpe: new BPE(j.merges), model: new Model(j.config, params) }; }

  return { rng, BPE, Model, AdamW, Run, crossEntropy, softmax, sampleNext, clipGradients, cosineSchedule, paramShapes, paramCount, importJSON, exportModel, SPECIAL,
           source: "(" + TrainerFactory.toString() + ")()" };
});
