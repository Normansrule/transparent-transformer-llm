/* State-space hybrids (window.HYBRID): run a grad.js Net one token at a time, the way a model writes, keeping only
   what each block carries forward: a state-space block keeps a fixed grid h (d x N numbers), a (gated) delta-rule block
   a fixed d_h x d_h memory S per head (linear attention adds a d_h normaliser z), and records the fade a and write strength beta it used for every token; an attention block keeps
   every earlier key and value (its cache grows by 2d numbers a token). The page build checks that this recurrent run
   gives the same logits as grad.js's parallel forward pass over the whole text. */
(function (root) {
  "use strict";
  const silu = z => z / (1 + Math.exp(-z)), softplus = z => (z > 20 ? z : Math.log1p(Math.exp(z)));
  function rms(x, g) { let s = 0; for (const v of x) s += v * v; const inv = 1 / Math.sqrt(s / x.length + 1e-5); return x.map((v, j) => g.data[j] * v * inv); }
  function mm(x, W) {                       // x (length a) times W (a x b)
    const [a, b] = W.shape, y = new Float64Array(b);
    for (let p = 0; p < a; p++) { const v = x[p], o = p * b; if (v) for (let j = 0; j < b; j++) y[j] += v * W.data[o + j]; }
    return y;
  }
  // A runner: feed(key, value) reads one token and returns its logits; mem lists what every block holds now.
  function runner(net, G) {
    const { d, H, N, V } = net.cfg, dh = d / H, W = G ? G.WINDOW : 16, P = net.p;
    const mem = net.blocks.map(b => (b.mixer === "ssm" ? { kind: "ssm", h: new Float64Array(d * N), A: Float64Array.from(b.Alog.data, v => -Math.exp(v)) }
      : b.mixer === "gdn" || b.mixer === "delta" ? { kind: b.mixer, S: new Float64Array(H * dh * dh), a: [], b: [] }
      : b.mixer === "linear" ? { kind: "linear", S: new Float64Array(H * dh * dh), z: new Float64Array(H * dh) } : { kind: b.mixer, K: [], V: [] }));
    let t = 0;
    function feed(key, val) {
      let x = new Float64Array(d);
      for (let j = 0; j < d; j++) x[j] = P.E.data[key * d + j] + P.Ev.data[val * d + j] + P.P.data[t * d + j];
      net.blocks.forEach((b, l) => {
        const hn = rms(x, b.g1), m = mem[l];
        let out;
        if (b.mixer === "ssm") {
          const z = mm(hn, b.in), y = new Float64Array(d);
          for (let c = 0; c < d; c++) {
            const u = silu(z[c]), gate = silu(z[d + c]), dt = softplus(z[2 * d + c] + b.dtb.data[c]);
            let s = b.D.data[c] * u;
            for (let n = 0; n < N; n++) {
              const i = c * N + n;
              m.h[i] = Math.exp(dt * m.A[i]) * m.h[i] + dt * z[3 * d + n] * u;      // h_t = exp(dt A) h_{t-1} + dt B u
              s += z[3 * d + N + n] * m.h[i];                                        // y_t = C h_t + D u
            }
            y[c] = s * gate;
          }
          out = mm(y, b.o);
        } else if (b.mixer === "gdn" || b.mixer === "delta") {
          // the gated delta rule, one token: per head p = S k, S = a S + beta (v - a p) k^T, o = S q (grad.js deltaRule)
          const z = mm(hn, b.in), gd = b.mixer === "gdn", y = new Float64Array(d), aa = [], bb = [];
          const unit = o => { let s = 0; for (let c = 0; c < dh; c++) s += z[o + c] ** 2; const r = Math.sqrt(s + 1e-6); return Array.from({ length: dh }, (_, c) => z[o + c] / r); };
          for (let h = 0; h < H; h++) {
            const q = unit(h * dh), k = unit(d + h * dh), so = h * dh * dh;
            const a = gd ? Math.exp(-Math.exp(b.Alog.data[h]) * softplus(z[4 * d + h] + b.dtb.data[h])) : 1, be = 1 / (1 + Math.exp(-z[(gd ? 4 * d + H : 4 * d) + h]));
            aa.push(a); bb.push(be);
            for (let i = 0; i < dh; i++) {
              let p = 0; for (let j = 0; j < dh; j++) p += m.S[so + i * dh + j] * k[j];
              const w = be * (z[2 * d + h * dh + i] - a * p); let o = 0;
              for (let j = 0; j < dh; j++) { m.S[so + i * dh + j] = a * m.S[so + i * dh + j] + w * k[j]; o += m.S[so + i * dh + j] * q[j]; }
              y[h * dh + i] = o * silu(z[3 * d + h * dh + i]);
            }
          }
          m.a.push(aa); m.b.push(bb);
          out = mm(y, b.o);
        } else if (b.mixer === "linear") {
          // linear attention, one token: per head S += v phi(k)^T, z += phi(k), o = S phi(q) / (z . phi(q)) (grad.js mix)
          const zz = mm(hn, b.qkv), phi = v => (v > 0 ? v + 1 : Math.exp(v)), o = new Float64Array(d);
          for (let h = 0; h < H; h++) {
            const so = h * dh * dh, zo = h * dh, fq = [], fk = [];
            for (let c = 0; c < dh; c++) { fq.push(phi(zz[h * dh + c])); fk.push(phi(zz[d + h * dh + c])); m.z[zo + c] += fk[c]; }
            let den = 0; for (let c = 0; c < dh; c++) den += m.z[zo + c] * fq[c];
            for (let i = 0; i < dh; i++) {
              let s = 0; const vi = zz[2 * d + h * dh + i];
              for (let j = 0; j < dh; j++) { m.S[so + i * dh + j] += vi * fk[j]; s += m.S[so + i * dh + j] * fq[j]; }
              o[h * dh + i] = s / den;
            }
          }
          out = mm(o, b.o);
        } else {
          const z = mm(hn, b.qkv), q = z.subarray(0, d);
          m.K.push(z.slice(d, 2 * d)); m.V.push(z.slice(2 * d, 3 * d));
          const j0 = b.mixer === "window" ? Math.max(0, m.K.length - W) : 0, o = new Float64Array(d);
          m.last = [];   // this token's attention weights, per head, over the tokens it can see
          for (let h = 0; h < H; h++) {
            const a = [];
            for (let j = j0; j < m.K.length; j++) { let s = 0; for (let c = 0; c < dh; c++) s += q[h * dh + c] * m.K[j][h * dh + c]; a.push(s / Math.sqrt(dh)); }
            const mx = Math.max(...a), e = a.map(v => Math.exp(v - mx)), zs = e.reduce((p, v) => p + v, 0);
            e.forEach((w, i) => { for (let c = 0; c < dh; c++) o[h * dh + c] += (w / zs) * m.V[j0 + i][h * dh + c]; });
            m.last.push(e.map(w => w / zs));
          }
          if (b.mixer === "gattn") {   // gated attention: each output number times sigmoid of its gate score
            const g = Float64Array.from(z.subarray(3 * d, 4 * d), v => 1 / (1 + Math.exp(-v)));
            m.gate = g; m.ungated = o.slice();
            for (let c = 0; c < d; c++) o[c] *= g[c];
          }
          out = mm(o, b.o);
        }
        for (let j = 0; j < d; j++) x[j] += out[j];
        const f = mm(mm(rms(x, b.g2), b.up).map(silu), b.down);
        for (let j = 0; j < d; j++) x[j] += f[j];
      });
      t++;
      return Array.from(mm(rms(x, P.gf), P.out));
    }
    // numbers each block carries forward now (a window block keeps only its last W tokens)
    const size = () => mem.map(m => (m.kind === "ssm" ? m.h.length : m.kind === "linear" ? m.S.length + m.z.length : m.S ? m.S.length : 2 * d * (m.kind === "window" ? Math.min(m.K.length, W) : m.K.length)));
    return { feed, mem, size, get t() { return t; } };
  }
  // numbers kept per token of text for a real model's attention layers (keys and values, every KV head)
  const kvPerToken = (attnLayers, kvHeads, headDim) => 2 * attnLayers * kvHeads * headDim;
  root.HYBRID = { runner, kvPerToken };
})(typeof window !== "undefined" ? window : globalThis);
