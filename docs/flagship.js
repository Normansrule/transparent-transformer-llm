// The flagship of advanced 9, running in the browser: 4.7 million parameters, 8-bit weights, one token at a time.
// Attention blocks keep a sliding window of the last 64 keys and values (the KV cache, advanced 3); recurrence
// blocks keep one fixed state (advanced 8). So memory stops growing after 64 tokens, however long the text.
// Same maths as transparent_transformer/hybrid.py; tests/test_flagship_js.py checks the numbers match Python.
(function (root) {
  "use strict";
  // Let the page redraw now and then, without the ~1-4 ms that setTimeout(0) costs each time: yield through a
  // message channel, and only when 16 ms (one screen frame) have passed since the last yield.
  let lastYield = 0;
  function breathe() {
    const now = typeof performance !== "undefined" ? performance.now() : Date.now();
    if (now - lastYield < 16) return null;
    lastYield = now;
    return new Promise(r => { const c = new MessageChannel(); c.port1.onmessage = () => { c.port1.close(); r(); }; c.port2.postMessage(0); });
  }
  function half(h) {                                // a 16-bit float, decoded by hand (sign, 5-bit exponent, 10-bit fraction)
    const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, f = h & 1023;
    return e === 0 ? s * f * 2 ** -24 : e === 31 ? (f ? NaN : s * Infinity) : s * (1 + f / 1024) * 2 ** (e - 15);
  }
  function kernel() {                               // a fresh instance of tools/flagship_kernel.c, or null
    const b64 = root.FLAGSHIP_KERNEL;
    if (!b64 || typeof WebAssembly === "undefined") return null;
    try {
      const bytes = typeof atob === "function" ? Uint8Array.from(atob(b64), c => c.charCodeAt(0)) : Uint8Array.from(Buffer.from(b64, "base64"));
      return new WebAssembly.Instance(new WebAssembly.Module(bytes), {}).exports;
    } catch (e) { return null; }
  }
  function applyLora(W, L, buffer, useKernel) {
    const lut = new Float32Array(65536); for (let h = 0; h < 65536; h++) lut[h] = half(h);   // every 16-bit float, decoded once
    const u16 = new Uint16Array(buffer), get = (at, n) => { const o = new Float32Array(n); for (let i = 0; i < n; i++) o[i] = lut[u16[at / 2 + i]]; return o; };
    const r = L.rank, ex = useKernel ? kernel() : null;
    let K = null;
    if (ex) {                                        // scratch in the kernel's memory, sized for the largest matrix
      const big = Math.max(...L.layout.map(e => e.in * e.out)), wide = Math.max(...L.layout.map(e => e.out)), tall = Math.max(...L.layout.map(e => e.in));
      const at = Math.ceil(ex.__heap_base.value / 16) * 16, need = at + 4 * big + big + 4 * wide + 4 * r * (wide + tall) + 256;
      const grow = Math.ceil(need / 65536) - ex.memory.buffer.byteLength / 65536;
      if (grow > 0) ex.memory.grow(grow);
      const m = ex.memory.buffer, al = n => Math.ceil(n / 16) * 16;
      K = { F: at, q: at + 4 * big, s: at + al(5 * big), A: at + al(5 * big) + al(4 * wide), m };
      K.B = K.A + al(4 * r * tall);
    }
    for (const e of L.layout) {
      const w = W[e.name], ni = e.in, no = e.out, A = get(e.A, ni * r), B = get(e.B, r * no);
      if (K && w.q) {                                // in the kernel: about 30 times faster than the loop below
        const m = K.m;
        new Int8Array(m, K.q, ni * no).set(w.q); new Float32Array(m, K.s, no).set(w.s);
        new Float32Array(m, K.A, ni * r).set(A); new Float32Array(m, K.B, r * no).set(B);
        ex.lora_q8(K.q, K.s, K.A, K.B, K.F, ni, no, r, L.scale);
        W[e.name] = { q: new Int8Array(m, K.q, ni * no).slice(), s: new Float32Array(m, K.s, no).slice(), shape: w.shape };
        continue;
      }
      const f = new Float32Array(ni * no);
      for (let i = 0; i < ni; i++) for (let j = 0; j < no; j++) {
        let d = 0; for (let k = 0; k < r; k++) d += A[i * r + k] * B[k * no + j];
        f[i * no + j] = (w.f32 ? w.f32[i * no + j] : w.q[i * no + j] * w.s[j]) + L.scale * d;
      }
      if (w.f32) { w.f32 = f; continue; }
      const q = new Int8Array(ni * no), s = new Float32Array(no);            // round to 8 bits again, one scale per column
      for (let j = 0; j < no; j++) { let m = 0; for (let i = 0; i < ni; i++) m = Math.max(m, Math.abs(f[i * no + j])); s[j] = m / 127 || 1; }
      for (let k = 0; k < ni * no; k++) q[k] = Math.max(-127, Math.min(127, Math.round(f[k] / s[k % no])));
      W[e.name] = { q, s, shape: w.shape };
    }
    const t = W["embed.tok"], D = t.shape[1], rows = get(L.rows.at, L.rows.ids.length * D);
    if (t.f32) { L.rows.ids.forEach((id, n) => t.f32.set(rows.subarray(n * D, (n + 1) * D), id * D)); return; }
    const q = new Int8Array(t.q), s = new Float32Array(t.s);                 // copies: the base model's arrays stay as they were
    L.rows.ids.forEach((id, n) => {
      const row = rows.subarray(n * D, (n + 1) * D); let m = 0; for (const v of row) m = Math.max(m, Math.abs(v));
      s[id] = m / 127 || 1; for (let i = 0; i < D; i++) q[id * D + i] = Math.max(-127, Math.min(127, Math.round(row[i] / s[id])));
    });
    W["embed.tok"] = { q, s, shape: t.shape };
  }
  function createFlagship(meta, buffer, variant = "8", opts = {}) {
    const C = meta.config, D = C.d_model, H = C.n_heads, HKV = C.n_kv_heads || C.n_heads, HD = D / H, G = H / HKV;
    const WINDOW = C.context_length, V = C.vocab_size, CHUNK = 128;     // stepMany takes at most CHUNK tokens per pass
    // ------------------------------------------------------------------ weights
    // 8 bits: whole numbers -127..127 with one scale per column, used as they are.
    // 4 bits: two numbers per byte (-7..7, stored +8), one scale per group of 32; turned into 32-bit floats on load.
    const W = {}, V8 = meta.variants[variant];
    for (const t of V8.layout) {
      const [r, c] = t.shape, n = t.shape.reduce((a, b) => a * b, 1);
      if (t.f !== undefined) { W[t.name] = { f: new Float32Array(buffer, t.f, n), shape: t.shape }; continue; }
      const ng = Math.ceil(t.shape[t.along] / t.group), s = new Float32Array(buffer, t.s, ng * t.shape[1 - t.along]);
      if (t.bits === 8 && t.group === t.shape[t.along]) { W[t.name] = { q: new Int8Array(buffer, t.q, n), s, shape: t.shape }; continue; }
      const f = new Float32Array(n), u = new Uint8Array(buffer, t.q, Math.ceil(n * t.bits / 8));
      for (let k = 0; k < n; k++) {
        const q = t.bits === 4 ? ((u[k >> 1] >> ((k & 1) * 4)) & 15) - 8 : (u[k] << 24 >> 24);
        const i = Math.floor(k / c), j = k % c;          // row i, column j
        f[k] = q * (t.along === 0 ? s[Math.floor(i / t.group) * c + j] : s[i * ng + Math.floor(j / t.group)]);
      }
      W[t.name] = { f32: f, shape: t.shape };
    }
    // ------------------------------------------------------------------ optional: a LoRA add-on (advanced 9, chat)
    // opts.lora = { meta, buffer }: for every matrix, W + scale * A @ B (A, B stored as 16-bit floats), rounded to
    // 8 bits again with a fresh scale per column; and the chat tokens' rows of the token table, replaced.
    if (opts.lora) applyLora(W, opts.lora.meta, opts.lora.buffer, opts.simd !== false);
    // ------------------------------------------------------------------ optional: WebAssembly SIMD (tools/flagship_kernel.c)
    // Every weight matrix is copied once into the kernel's memory, one output after another (padded to a multiple of
    // 8 inputs), with its scales and bias; the kernel returns finished outputs. Plain JavaScript stays as the fallback
    // and as the reference. 8-bit weights use integer dot products; the 4-bit file (unpacked to floats) uses floats.
    let simd = null;
    const b64 = root.FLAGSHIP_KERNEL;
    if (opts.simd !== false && b64 && typeof WebAssembly !== "undefined") {
      try {
        const bytes = typeof atob === "function" ? Uint8Array.from(atob(b64), c => c.charCodeAt(0)) : Uint8Array.from(Buffer.from(b64, "base64"));
        const ex = new WebAssembly.Instance(new WebAssembly.Module(bytes), {}).exports;
        const mats = Object.entries(W).filter(([n]) => n.endsWith(".W") || n === "embed.tok");
        const RMAX = 16, pad = (n, k) => Math.ceil(n / k) * k;
        let need = 0, maxIn = 0, maxOut = 0;
        for (const [n, w] of mats) {
          const [ni, no] = n === "embed.tok" ? [w.shape[1], w.shape[0]] : w.shape;
          need += no * pad(ni, 8) * (w.q ? 1 : 4) + 8 * no + 64;
          maxIn = Math.max(maxIn, ni); maxOut = Math.max(maxOut, no);
        }
        let off = pad(ex.__heap_base.value, 16);
        const KVD = HKV * HD, CAP = WINDOW + 32 + CHUNK + 8;                         // scratch for attention and the gates
        need += off + 4 * RMAX * (maxIn + maxOut) + 64 + 4 * (2 * CAP * KVD + CAP + 4 * D + 2 * C.d_ff + 6 * D) + 256;
        const grow = Math.ceil(need / 65536) - ex.memory.buffer.byteLength / 65536;
        if (grow > 0) ex.memory.grow(grow);
        const mem = ex.memory.buffer, alloc = bytes => { const at = off; off = pad(off + bytes, 16); return at; };
        const K = {};
        for (const [n, w] of mats) {
          const tok = n === "embed.tok", [ni, no] = tok ? [w.shape[1], w.shape[0]] : w.shape, ni8 = pad(ni, w.q ? 8 : 4);
          const at = alloc(no * ni8 * (w.q ? 1 : 4)), dst = w.q ? new Int8Array(mem, at, no * ni8) : new Float32Array(mem, at, no * ni8);
          const src = w.q || w.f32;                     // stored (inputs, outputs) except the token table (tokens, width)
          for (let j = 0; j < no; j++) for (let i = 0; i < ni; i++) dst[j * ni8 + i] = tok ? src[j * ni + i] : src[i * no + j];
          const k = { w: at, nin: ni, nin8: ni8, nout: no, q8: !!w.q, scale: 0, bias: 0 };
          if (w.q) { k.scale = alloc(4 * no); new Float32Array(mem, k.scale, no).set(w.s); }
          const b = W[n.replace(/\.W$/, ".b")];
          if (!tok && b) { k.bias = alloc(4 * no); new Float32Array(mem, k.bias, no).set(b.f); }
          K[n] = k;
        }
        const xPtr = alloc(4 * RMAX * maxIn), yPtr = alloc(4 * RMAX * maxOut);
        const f32 = (n) => new Float32Array(mem, alloc(4 * n), n);
        const S = { K: f32(CAP * KVD), V: f32(CAP * KVD), w: f32(CAP), q: f32(D), o: f32(D), g: f32(C.d_ff), u: f32(C.d_ff),
                    h: f32(D), a: f32(D), v: f32(D), gp: f32(D), hg: f32(D) };
        simd = { ex, K, xPtr, yPtr, RMAX, mem, S, KVD };
      } catch (e) { simd = null; }
    }
    function simdMany(X, name) {                     // finished outputs (scales and bias applied) for every row of X
      const k = simd.K[name], out = [];
      for (let s = 0; s < X.length; s += simd.RMAX) {
        const part = X.slice(s, s + simd.RMAX), R = part.length;
        const xf = new Float32Array(simd.mem, simd.xPtr, R * k.nin), yf = new Float32Array(simd.mem, simd.yPtr, R * k.nout);
        part.forEach((x, r) => xf.set(x, r * k.nin));
        if (k.q8) simd.ex.matmul_q8(simd.xPtr, R, k.nin, k.nin8, k.nout, k.w, k.scale, k.bias, simd.yPtr);
        else simd.ex.matmul_f32(simd.xPtr, R, k.nin, k.nin8, k.nout, k.w, k.bias, simd.yPtr);
        for (let r = 0; r < R; r++) out.push(yf.slice(r * k.nout, (r + 1) * k.nout));
      }
      return out;
    }
    const tokRow = (id, i) => { const t = W["embed.tok"]; return t.f32 ? t.f32[id * D + i] : t.q[id * D + i] * t.s[id]; };
    function dense(x, name) {                       // y = x W (+ b); W is (in, out)
      const w = W[name + ".W"], nin = w.shape[0], nout = w.shape[1], q = w.f32 || w.q, y = new Float32Array(nout);
      for (let i = 0; i < nin; i++) { const xi = x[i]; if (xi === 0) continue; const r = i * nout; for (let j = 0; j < nout; j++) y[j] += xi * q[r + j]; }
      if (!w.f32) for (let j = 0; j < nout; j++) y[j] *= w.s[j];
      const b = W[name + ".b"]; if (b) for (let j = 0; j < nout; j++) y[j] += b.f[j];
      return y;
    }
    function rms(x, name) {
      let s = 0; for (let i = 0; i < D; i++) s += x[i] * x[i];
      const r = 1 / Math.sqrt(s / D + 1e-5), g = W[name + ".g"].f, y = new Float32Array(D);
      for (let i = 0; i < D; i++) y[i] = x[i] * r * g[i];
      return y;
    }
    const sig = v => 1 / (1 + Math.exp(-v));
    const freqs = Float64Array.from({ length: HD / 2 }, (_, i) => Math.pow(C.rope_base, -(2 * i) / HD));
    function rope(v, heads, pos) {                    // rotate each pair (first half, second half) of every head
      const h2 = HD / 2;
      for (let h = 0; h < heads; h++) for (let i = 0; i < h2; i++) {
        const a = pos * freqs[i] * C.rope_scale, c = Math.cos(a), s = Math.sin(a), o = h * HD;
        const x1 = v[o + i], x2 = v[o + h2 + i];
        v[o + i] = x1 * c - x2 * s; v[o + h2 + i] = x1 * s + x2 * c;
      }
    }
    // ------------------------------------------------------------------ tokenizer (the novels' own, 768 tokens)
    const vocab = []; for (let i = 0; i < 256; i++) vocab.push([i]);
    const ranks = new Map();
    meta.merges.forEach(([a, b], i) => { vocab.push(vocab[a].concat(vocab[b])); ranks.set(a * 100000 + b, i); });
    for (const [s, id] of Object.entries(meta.special)) vocab[id] = Array.from(new TextEncoder().encode(s));
    const WORD = / ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+/g, dec = new TextDecoder("utf-8");
    function encodeWord(word) {
      let ids = Array.from(new TextEncoder().encode(word));
      while (ids.length > 1) {
        let best = -1, bestRank = Infinity;
        for (let i = 0; i < ids.length - 1; i++) { const r = ranks.get(ids[i] * 100000 + ids[i + 1]); if (r !== undefined && r < bestRank) { bestRank = r; best = i; } }
        if (best < 0) break;
        const a = ids[best], b = ids[best + 1], out = [];
        for (let i = 0; i < ids.length; i++) { if (i < ids.length - 1 && ids[i] === a && ids[i + 1] === b) { out.push(256 + bestRank); i++; } else out.push(ids[i]); }
        ids = out;
      }
      return ids;
    }
    const encode = text => (text.match(WORD) || []).flatMap(encodeWord);
    const decode = ids => dec.decode(new Uint8Array(ids.flatMap(i => vocab[i])));
    // ------------------------------------------------------------------ tokens through the network
    // stepMany runs several tokens at once (one pass over the weights for all of them: that is what makes checking
    // a draft's guesses cheap). Attention caches keep a little more than the window, so rejected guesses can be
    // undone; recurrence states are saved after every token for the same reason (rollback).
    function newState() {
      return { pos: 0, snaps: [], blocks: C.pattern.split("").map(k => k === "a" ? { k: [], v: [], p: [] } : { h: new Float32Array(D) }) };
    }
    function denseMany(X, name) {                    // the same as dense, for several inputs: each weight is read once
      const w = W[name + ".W"], nin = w.shape[0], nout = w.shape[1], q = w.f32 || w.q, R = X.length;
      if (simd) return simdMany(X, name + ".W");
      const Y = X.map(() => new Float32Array(nout));
      for (let i = 0; i < nin; i++) {
        const r0 = i * nout;
        for (let r = 0; r < R; r++) { const xi = X[r][i]; if (xi === 0) continue; const y = Y[r]; for (let j = 0; j < nout; j++) y[j] += xi * q[r0 + j]; }
      }
      const b = W[name + ".b"];
      for (const y of Y) { if (!w.f32) for (let j = 0; j < nout; j++) y[j] *= w.s[j]; if (b) for (let j = 0; j < nout; j++) y[j] += b.f[j]; }
      return Y;
    }
    const addr = v => v.byteOffset;                     // a view's address in the kernel's memory
    function simdAttend(S, Q, pos0, R) {                 // all queries of a batch, against one copy of the cached rows
      const k = simd.S, KVD = simd.KVD, t1s = Q.map((_, r) => S.p.indexOf(pos0 + r));
      let first = S.p.length - 1; while (first > 0 && S.p[first - 1] > pos0 - WINDOW) first--;
      const last = t1s[R - 1], n = last - first + 1;
      for (let t = 0; t < n; t++) { k.K.set(S.k[first + t], t * KVD); k.V.set(S.v[first + t], t * KVD); }
      return Q.map((q, r) => {
        const pos = pos0 + r; let t0 = first; while (S.p[t0] <= pos - WINDOW) t0++;     // this query's window
        k.q.set(q);
        simd.ex.attend(addr(k.q), addr(k.K) + 4 * (t0 - first) * KVD, addr(k.V) + 4 * (t0 - first) * KVD, t1s[r] - t0 + 1, H, G, HD, KVD, 1 / Math.sqrt(HD), addr(k.o), addr(k.w));
        return k.o.slice();
      });
    }
    function stepMany(st, ids) {
      if (ids.length > CHUNK) { const out = []; for (let s = 0; s < ids.length; s += CHUNK) out.push(...stepMany(st, ids.slice(s, s + CHUNK))); return out; }
      const T8 = W["embed.tok"], R = ids.length, pos0 = st.pos, X = ids.map(id => {
        const x = new Float32Array(D), r = id * D;
        if (T8.f32) x.set(T8.f32.subarray(r, r + D)); else { const s = T8.s[id]; for (let i = 0; i < D; i++) x[i] = T8.q[r + i] * s; }
        return x;
      });
      const snaps = ids.map(() => []);
      st.pos += R;
      C.pattern.split("").forEach((kind, b) => {
        const P = "block" + b, N = X.map(x => rms(x, P + ".n1")), S = st.blocks[b];
        let out;
        if (kind === "a") {
          const Q = denseMany(N, P + ".attn.wq"), K = denseMany(N, P + ".attn.wk"), Vv = denseMany(N, P + ".attn.wv");
          for (let r = 0; r < R; r++) { rope(Q[r], H, pos0 + r); rope(K[r], HKV, pos0 + r); S.k.push(K[r]); S.v.push(Vv[r]); S.p.push(pos0 + r); }
          const sc2 = 1 / Math.sqrt(HD);
          out = denseMany(simd ? simdAttend(S, Q, pos0, R) : Q.map((q, r) => {
            const pos = pos0 + r, o = new Float32Array(D);
            let t0 = S.p.length - 1; while (t0 > 0 && S.p[t0 - 1] > pos - WINDOW) t0--;     // sliding window: the last 64 tokens
            const t1 = S.p.indexOf(pos), T = t1 - t0 + 1;                                     // causal: up to this token
            for (let h = 0; h < H; h++) {
              const g = Math.floor(h / G), w = new Float64Array(T);
              let m = -Infinity;
              for (let t = 0; t < T; t++) { let s = 0; const kt = S.k[t0 + t]; for (let i = 0; i < HD; i++) s += q[h * HD + i] * kt[g * HD + i]; w[t] = s * sc2; if (w[t] > m) m = w[t]; }
              let z = 0; for (let t = 0; t < T; t++) { w[t] = Math.exp(w[t] - m); z += w[t]; }
              for (let t = 0; t < T; t++) { const a = w[t] / z, vt = S.v[t0 + t]; for (let i = 0; i < HD; i++) o[h * HD + i] += a * vt[g * HD + i]; }
            }
            return o;
          }), P + ".attn.wo");
          if (S.k.length > WINDOW + 32) { const cut = S.k.length - WINDOW - 16; S.k.splice(0, cut); S.v.splice(0, cut); S.p.splice(0, cut); }
        } else {
          const Vv = denseMany(N, P + ".mix.wv"), A = denseMany(N, P + ".mix.wa"), Gp = denseMany(N, P + ".mix.wg");
          out = denseMany(N.map((_, r) => {
            if (simd) {                                  // the same gates in the kernel, 4 numbers at a time
              const k = simd.S; k.h.set(S.h); k.a.set(A[r]); k.v.set(Vv[r]); k.gp.set(Gp[r]);
              simd.ex.mixgate(addr(k.h), addr(k.a), addr(k.v), addr(k.gp), addr(k.hg), D);
              S.h.set(k.h); snaps[r][b] = S.h.slice();
              return k.hg.slice();
            }
            const hg = new Float32Array(D), a = A[r], v = Vv[r], gp = Gp[r];
            for (let i = 0; i < D; i++) { const ai = sig(a[i]); S.h[i] = ai * S.h[i] + (1 - ai) * v[i]; hg[i] = S.h[i] * gp[i] * sig(gp[i]); }
            snaps[r][b] = S.h.slice();
            return hg;
          }), P + ".mix.wo");
        }
        for (let r = 0; r < R; r++) for (let i = 0; i < D; i++) X[r][i] += out[r][i];
        const N2 = X.map(x => rms(x, P + ".n2")), Gt = denseMany(N2, P + ".mlp.gate"), Up = denseMany(N2, P + ".mlp.up");
        for (let r = 0; r < R; r++) {
          const gt = Gt[r], up = Up[r];
          if (simd) { const k = simd.S; k.g.set(gt); k.u.set(up); simd.ex.swiglu(addr(k.g), addr(k.u), gt.length); gt.set(k.g); }
          else for (let i = 0; i < gt.length; i++) gt[i] = gt[i] * sig(gt[i]) * up[i];
        }
        const Dn = denseMany(Gt, P + ".mlp.down");
        for (let r = 0; r < R; r++) for (let i = 0; i < D; i++) X[r][i] += Dn[r][i];
      });
      st.snaps.push(...snaps); if (st.snaps.length > 64) st.snaps.splice(0, st.snaps.length - 64);
      if (simd) return simdMany(X.map(x => rms(x, "norm_f")), "embed.tok");   // the output layer: one more batched multiply
      return X.map(x => {
        const hf = rms(x, "norm_f"), logits = new Float32Array(V);
        if (T8.f32) for (let t = 0; t < V; t++) { let s = 0; const r = t * D; for (let i = 0; i < D; i++) s += hf[i] * T8.f32[r + i]; logits[t] = s; }
        else for (let t = 0; t < V; t++) { let s = 0; const r = t * D; for (let i = 0; i < D; i++) s += hf[i] * T8.q[r + i]; logits[t] = s * T8.s[t]; }
        return logits;
      });
    }
    const step = (st, id) => stepMany(st, [id])[0];
    function rollback(st, n) {                       // forget the last n tokens (rejected guesses)
      if (!n) return;
      st.pos -= n; st.snaps.splice(st.snaps.length - n, n);
      const last = st.snaps[st.snaps.length - 1];
      st.blocks.forEach((S, b) => {
        if (S.h) S.h = last ? last[b].slice() : new Float32Array(D);
        else { S.k.splice(-n, n); S.v.splice(-n, n); S.p.splice(-n, n); }
      });
    }
    // memory carried between tokens, at 16 bits per number (as advanced 3 and 8 count it)
    function memoryBytes(st) {
      return 2 * st.blocks.reduce((a, S) => a + (S.h ? D : 2 * Math.min(S.k.length, WINDOW) * HKV * HD), 0);
    }
    function rng(seed) { let a = seed >>> 0; return () => { a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }
    function sample(logits, o, rand) {
      if (!o.temperature) { let b = 0; for (let i = 1; i < logits.length; i++) if (logits[i] > logits[b]) b = i; return b; }
      const idx = Array.from(logits.keys()).sort((a, b) => logits[b] - logits[a]).slice(0, o.top_k || 20);
      const m = logits[idx[0]], p = idx.map(i => Math.exp((logits[i] - m) / o.temperature)), z = p.reduce((a, b) => a + b, 0);
      let r = rand() * z; for (let i = 0; i < idx.length; i++) { r -= p[i]; if (r <= 0) return idx[i]; }
      return idx[idx.length - 1];
    }
    // write: feed the prompt, then sample; calls onToken(text piece, info) after each new token (async so the page stays live)
    async function write(prompt, o = {}, onToken) {
      const st = newState(), rand = rng(o.seed || 0), ids = encode(prompt);
      let logits = null;
      for (const id of ids) logits = step(st, id);
      const out = [];
      for (let i = 0; i < (o.tokens || 80); i++) {
        const t0 = performance.now(), id = sample(logits, o, rand);
        out.push(id);
        logits = step(st, id);
        if (onToken && onToken(decode([id]), { ms: performance.now() - t0, bytes: memoryBytes(st), pos: st.pos }) === false) break;
        const pause = breathe(); if (pause) await pause;
      }
      return decode(out);
    }
    function check() {                               // the numbers Python computed with the same 8-bit weights
      const st = newState(); let first = null, last = null;
      meta.ids.forEach((id, i) => { const l = step(st, id); if (i === 0) first = l; last = l; });
      return { top: Array.from(last.keys()).sort((a, b) => last[b] - last[a]).slice(0, 5), top_logits: V8.check.top.map(i => last[i]),
               first_logits: Array.from(first.slice(0, 8)) };
    }
    return { meta, variant, simd: !!simd, encode, decode, newState, step, stepMany, rollback, sample, rng, write, memoryBytes, check, window: WINDOW, params: meta.params };
  }
  // ------------------------------------------------------------------ speculative decoding (advanced 4) with the flagship
  // A small draft model guesses k tokens; the flagship checks all of them in ONE batched pass and keeps the guesses it
  // agrees with, plus one token of its own. Greedy: the text is exactly the flagship's own greedy text. With sampling:
  // keep a guess with probability min(1, p/q), else draw from the leftover max(0, p - q): exactly the flagship's odds.
  const argmax = l => { let b = 0; for (let i = 1; i < l.length; i++) if (l[i] > l[b]) b = i; return b; };
  function probs(logits, o) {                      // the same top-k and temperature rule as sample()
    const idx = Array.from(logits.keys()).sort((a, b) => logits[b] - logits[a]).slice(0, o.top_k || 20);
    const m = logits[idx[0]], e = idx.map(i => Math.exp((logits[i] - m) / o.temperature)), z = e.reduce((a, b) => a + b, 0);
    return new Map(idx.map((i, k) => [i, e[k] / z]));
  }
  function draw(p, rand) { let r = rand(), last = -1; for (const [i, v] of p) { r -= v; last = i; if (r <= 0) return i; } return last; }
  async function writeFast(target, draft, prompt, o = {}, onToken) {
    const k = o.k || 4, rand = target.rng(o.seed || 0), ids = target.encode(prompt), ts = target.newState(), ds = draft.newState();
    if (ids.length > 1) { target.stepMany(ts, ids.slice(0, -1)); draft.stepMany(ds, ids.slice(0, -1)); }
    let pending = ids[ids.length - 1];
    const out = [], stats = { rounds: 0, proposed: 0, accepted: 0 };
    while (out.length < (o.tokens || 80)) {
      const t0 = performance.now(), guesses = [], qs = [];
      let dl = draft.step(ds, pending);
      for (let i = 0; i < k; i++) {
        let y;
        if (o.temperature) { const q = probs(dl, o); qs.push(q); y = draw(q, rand); } else y = argmax(dl);
        guesses.push(y); dl = draft.step(ds, y);
      }
      const L = target.stepMany(ts, [pending, ...guesses]);        // one pass checks every guess
      let n = 0, next;
      for (; n < k; n++) {
        if (!o.temperature) { if (argmax(L[n]) !== guesses[n]) break; continue; }
        const p = probs(L[n], o), y = guesses[n], pv = p.get(y) || 0, qv = qs[n].get(y) || 1e-12;
        if (rand() < Math.min(1, pv / qv)) continue;
        const left = new Map(); let z = 0;
        for (const [i, v] of p) { const r = Math.max(0, v - (qs[n].get(i) || 0)); if (r > 0) { left.set(i, r); z += r; } }
        if (z > 0) { for (const [i, v] of left) left.set(i, v / z); next = draw(left, rand); } else next = draw(p, rand);
        break;
      }
      if (next === undefined) next = o.temperature ? draw(probs(L[n], o), rand) : argmax(L[n]);
      target.rollback(ts, k - n); draft.rollback(ds, k - n);       // keep pending + the n accepted guesses
      const emitted = [...guesses.slice(0, n), next], ms = (performance.now() - t0) / emitted.length;
      stats.rounds++; stats.proposed += k; stats.accepted += n;
      for (const id of emitted) {
        if (out.length >= (o.tokens || 80)) break;
        out.push(id);
        if (onToken && onToken(target.decode([id]), { ms, bytes: target.memoryBytes(ts) + draft.memoryBytes(ds), pos: ts.pos, accepted: stats.accepted, proposed: stats.proposed, drafted: id !== next }) === false) return { text: target.decode(out), ids: out, ...stats };
      }
      pending = next;
      const pause = breathe(); if (pause) await pause;
    }
    return { text: target.decode(out), ids: out, ...stats };
  }
  async function loadFlagship(variant = "8", opts = {}) {
    const meta = root.FLAGSHIP_META;
    if (!meta) throw new Error("flagship_meta.js is not loaded");
    const url = meta.variants[variant].file, r = await fetch(url);
    if (!r.ok) throw new Error("could not download " + url);
    return createFlagship(meta, await r.arrayBuffer(), variant, opts);
  }
  async function loadDraft(opts = {}) {                      // the lesson-size hybrid, same tokenizer
    const meta = root.FLAGSHIP_META, d = meta.draft, r = await fetch(d.variants["8"].file);
    if (!r.ok) throw new Error("could not download " + d.variants["8"].file);
    return createFlagship({ ...meta, ...d }, await r.arrayBuffer(), "8", opts);
  }
  function chatModel(meta, L, chatBuffer, baseBuffer, opts = {}) {   // a whole fine-tuned model (4-bit), or base + LoRA add-on
    return L.kind === "full" ? createFlagship({ ...meta, variants: L.variants }, chatBuffer, "4", opts)
      : createFlagship(meta, baseBuffer, "8", { ...opts, lora: { meta: L, buffer: chatBuffer } });
  }
  async function loadChat(opts = {}) {                       // the chat-tuned flagship ("who is speaking?")
    const meta = root.FLAGSHIP_META, L = root.FLAGSHIP_CHAT;
    if (!L) throw new Error("flagship_chat_meta.js is not loaded");
    const get = async url => { const r = await fetch(url); if (!r.ok) throw new Error("could not download " + url); return r.arrayBuffer(); };
    const F = chatModel(meta, L, await get(L.file), L.kind === "full" ? null : await get(meta.variants["8"].file), opts);
    return { ...F, ask: async passage => askWith(F, L, meta, passage) };
  }
  async function askWith(F, L, meta, passage) {             // "<|user|> passage Who is speaking? <|assistant|>", greedy, until <|end|>
    const sp = meta.special, ids = [sp["<|user|>"], ...F.encode(passage).slice(-L.passage_tokens), ...F.encode(L.question), sp["<|assistant|>"]];
    const st = F.newState(); let logits = F.stepMany(st, ids).pop(); const out = [];
    for (let n = 0; n < 16; n++) {
      let best = 0; for (let i = 1; i < logits.length; i++) if (logits[i] > logits[best]) best = i;
      if (best === sp["<|end|>"]) break;
      out.push(best); logits = F.step(st, best);
    }
    return F.decode(out).trim();
  }
  root.Flagship = { createFlagship, loadFlagship, loadDraft, loadChat, writeFast };
  if (typeof module !== "undefined") module.exports = { createFlagship, writeFast, askWith, chatModel };
})(typeof window !== "undefined" ? window : globalThis);
