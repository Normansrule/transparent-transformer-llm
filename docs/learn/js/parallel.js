/* How bigger AIs run: the browser twin of transparent_transformer/parallel.py. window.PAR.
   The lesson model's forward pass rewritten with the same loops and the same float32 storage as docs/engine.js, so
   PAR.forward(w, ids) gives engine.js's logits bit for bit. Then the same pass split across workers:
     forwardTP(w, ids, n)        n workers, heads and MLP neurons split; two all-reduce sums per block
     forwardPP(w, ids, cut)      two workers, blocks split at `cut`; the (T, d) activations handed on
     decodePaged(w, ids, ...)    greedy decoding with a key/value cache kept in pages of 16 tokens
     gpipe, memory, batching     the schedules and counts, the same arithmetic as parallel.py
   Loaded by the lesson in the page and by its build (Node), which checks every number against artifacts/parallel.json. */
(function (root) {
  "use strict";

  function make(cfg) {
    const D = cfg.d_model, H = cfg.n_heads, HD = D / H, V = cfg.vocab_size, F = cfg.d_ff, L = cfg.n_layers;
    const A = Math.sqrt(2 / Math.PI), gelu = v => 0.5 * v * (1 + Math.tanh(A * (v + 0.044715 * v * v * v)));

    function lnRow(x, o, g, b, y) {                               // engine.js layerNorm, one row
      let mu = 0, va = 0;
      for (let i = 0; i < D; i++) mu += x[o + i];
      mu /= D;
      for (let i = 0; i < D; i++) va += (x[o + i] - mu) ** 2;
      const sd = Math.sqrt(va / D + 1e-5);
      for (let i = 0; i < D; i++) y[o + i] = (x[o + i] - mu) / sd * g[i] + b[i];
    }
    const layerNorm = (x, T, g, b) => { const y = new Float32Array(T * D); for (let t = 0; t < T; t++) lnRow(x, t * D, g, b, y); return y; };
    // y[:, cols] = x W[:, cols] + b[cols]: each output column is the same sum as engine.js's linear (column parallel)
    function linearCols(x, T, W, b, nin, nout, cols, y) {
      for (let t = 0; t < T; t++) for (const j of cols) { let s = b[j]; for (let i = 0; i < nin; i++) s += x[t * nin + i] * W[i * nout + j]; y[t * nout + j] = s; }
      return y;
    }
    // a worker's share of x W over the input rows it holds: a partial sum, no bias (row parallel)
    function linearRows(x, T, W, nin, nout, rows) {
      const y = new Float32Array(T * nout);
      for (let t = 0; t < T; t++) for (let j = 0; j < nout; j++) { let s = 0; for (const i of rows) s += x[t * nin + i] * W[i * nout + j]; y[t * nout + j] = s; }
      return y;
    }
    const range = (a, b) => Array.from({ length: b - a }, (_, i) => a + i);
    function attendHeads(qkv, T, heads, mixed) {                   // engine.js attention, for the listed heads
      for (const h of heads) for (let i = 0; i < T; i++) {
        const sc = new Float64Array(i + 1); let mx = -Infinity;
        for (let j = 0; j <= i; j++) { let s = 0; for (let k = 0; k < HD; k++) s += qkv[i * 3 * D + h * HD + k] * qkv[j * 3 * D + D + h * HD + k]; sc[j] = s / Math.sqrt(HD); if (sc[j] > mx) mx = sc[j]; }
        let z = 0; for (let j = 0; j <= i; j++) { sc[j] = Math.exp(sc[j] - mx); z += sc[j]; }
        for (let j = 0; j <= i; j++) { const a = sc[j] / z; for (let k = 0; k < HD; k++) mixed[i * D + h * HD + k] += a * qkv[j * 3 * D + 2 * D + h * HD + k]; }
      }
    }
    function embed(w, ids) {
      const T = ids.length, x = new Float32Array(T * D);
      for (let t = 0; t < T; t++) for (let i = 0; i < D; i++) x[t * D + i] = w["embed.tok"][ids[t] * D + i] + w["embed.pos"][t * D + i];
      return x;
    }
    function head(w, x, T) {
      const h = layerNorm(x, T, w["ln_f.g"], w["ln_f.b"]), l = new Float64Array(V), o = (T - 1) * D;
      for (let v = 0; v < V; v++) { let s = 0; for (let i = 0; i < D; i++) s += h[o + i] * w["embed.tok"][v * D + i]; l[v] = s; }
      return l;
    }
    /* One block on n workers (n = 1 is the plain block). Worker k: heads k·H/n.., neurons k·F/n... Its columns of
       W_qkv and W_up are computed exactly as before; its rows of W_proj and W_down give a partial sum, and the
       all-reduce adds the n partial sums and the bias. With n = 1 this is engine.js's block, operation for operation. */
    function block(w, l, x, T, n, rec) {
      const p = `block${l}.`, n1 = layerNorm(x, T, w[p + "ln1.g"], w[p + "ln1.b"]), hp = H / n, fp = F / n;
      const qkv = new Float32Array(T * 3 * D), mixed = new Float32Array(T * D), parts = [];
      for (let k = 0; k < n; k++) {
        const heads = range(k * hp, (k + 1) * hp), cols = [0, 1, 2].flatMap(j => heads.flatMap(h => range(j * D + h * HD, j * D + (h + 1) * HD)));
        linearCols(n1, T, w[p + "attn.qkv.W"], w[p + "attn.qkv.b"], D, 3 * D, cols, qkv);
        attendHeads(qkv, T, heads, mixed);
        if (n > 1) parts.push(linearRows(mixed, T, w[p + "attn.proj.W"], D, D, heads.flatMap(h => range(h * HD, (h + 1) * HD))));
      }
      const att = n === 1 ? linearCols(mixed, T, w[p + "attn.proj.W"], w[p + "attn.proj.b"], D, D, range(0, D), new Float32Array(T * D)) : allReduce(parts, w[p + "attn.proj.b"], T, D);
      for (let i = 0; i < x.length; i++) x[i] += att[i];
      const n2 = layerNorm(x, T, w[p + "ln2.g"], w[p + "ln2.b"]), pre = new Float32Array(T * F);
      const up = [], mparts = [];
      for (let k = 0; k < n; k++) {
        const cols = range(k * fp, (k + 1) * fp);
        linearCols(n2, T, w[p + "mlp.up.W"], w[p + "mlp.up.b"], D, F, cols, pre);
      }
      const act = pre.map(gelu);
      for (let k = 0; k < n && n > 1; k++) mparts.push(linearRows(act, T, w[p + "mlp.down.W"], F, D, range(k * fp, (k + 1) * fp)));
      const mlp = n === 1 ? linearCols(act, T, w[p + "mlp.down.W"], w[p + "mlp.down.b"], F, D, range(0, D), new Float32Array(T * D)) : allReduce(mparts, w[p + "mlp.down.b"], T, D);
      for (let i = 0; i < x.length; i++) x[i] += mlp[i];
      if (rec) rec.push({ block: l, attnParts: parts, mlpParts: mparts });
      return x;
    }
    function allReduce(parts, b, T, nout) {                       // every worker ends with bias + the sum of all partial sums
      const y = new Float32Array(T * nout);
      for (let t = 0; t < T; t++) for (let j = 0; j < nout; j++) { let s = b[j]; for (const q of parts) s += q[t * nout + j]; y[t * nout + j] = s; }
      return y;
    }
    function forward(w, ids, n = 1, rec) { let x = embed(w, ids); for (let l = 0; l < L; l++) x = block(w, l, x, ids.length, n, rec); return head(w, x, ids.length); }
    function forwardPP(w, ids, cut) {
      const T = ids.length; let x = embed(w, ids);
      for (let l = 0; l < cut; l++) x = block(w, l, x, T, 1);
      const handoff = Float32Array.from(x);                       // worker 1 sends this (T, d) block to worker 2
      for (let l = cut; l < L; l++) x = block(w, l, x, T, 1);
      return { logits: head(w, x, T), handoff };
    }
    const argmax = l => { let b = 0; for (let i = 1; i < l.length; i++) if (l[i] > l[b]) b = i; return b; };
    function greedy(w, ids, end, maxNew, n = 1) {
      const seq = ids.slice(), out = [];
      for (let s = 0; s < maxNew; s++) { const t = argmax(forward(w, seq.slice(-cfg.context_length), n)); out.push(t); if (t === end) break; seq.push(t); }
      return out;
    }

    /* Greedy decoding with a paged key/value cache. Each step computes one new position, with the same arithmetic as
       engine.js computes that row of the full pass; its key and value go into the request's last page (a new page
       when it is full), and attention reads all earlier keys and values back through the page table. */
    function decodePaged(w, ids, end, maxNew, page = 16, onStep) {
      const pool = [], table = [], seq = ids.slice(), out = [], logits = [];
      const slot = (l, pos) => { const pg = pool[table[Math.floor(pos / page)]]; return [pg[l], (pos % page) * 2 * D]; };
      function step(pos, tid) {
        if (pos % page === 0) { table.push(pool.length); pool.push(Array.from({ length: L }, () => new Float32Array(page * 2 * D))); }
        const x = new Float32Array(D);
        for (let i = 0; i < D; i++) x[i] = w["embed.tok"][tid * D + i] + w["embed.pos"][pos * D + i];
        for (let l = 0; l < L; l++) {
          const p = `block${l}.`, n1 = new Float32Array(D); lnRow(x, 0, w[p + "ln1.g"], w[p + "ln1.b"], n1);
          const qkv = linearCols(n1, 1, w[p + "attn.qkv.W"], w[p + "attn.qkv.b"], D, 3 * D, range(0, 3 * D), new Float32Array(3 * D));
          const [buf, o] = slot(l, pos); buf.set(qkv.subarray(D, 3 * D), o);          // store this position's key and value
          const mixed = new Float32Array(D);
          for (let h = 0; h < H; h++) {
            const sc = new Float64Array(pos + 1); let mx = -Infinity;
            for (let j = 0; j <= pos; j++) { const [kb, ko] = slot(l, j); let s = 0; for (let k = 0; k < HD; k++) s += qkv[h * HD + k] * kb[ko + h * HD + k]; sc[j] = s / Math.sqrt(HD); if (sc[j] > mx) mx = sc[j]; }
            let z = 0; for (let j = 0; j <= pos; j++) { sc[j] = Math.exp(sc[j] - mx); z += sc[j]; }
            for (let j = 0; j <= pos; j++) { const [vb, vo] = slot(l, j), a = sc[j] / z; for (let k = 0; k < HD; k++) mixed[h * HD + k] += a * vb[vo + D + h * HD + k]; }
          }
          const att = linearCols(mixed, 1, w[p + "attn.proj.W"], w[p + "attn.proj.b"], D, D, range(0, D), new Float32Array(D));
          for (let i = 0; i < D; i++) x[i] += att[i];
          const n2 = new Float32Array(D); lnRow(x, 0, w[p + "ln2.g"], w[p + "ln2.b"], n2);
          const act = linearCols(n2, 1, w[p + "mlp.up.W"], w[p + "mlp.up.b"], D, F, range(0, F), new Float32Array(F)).map(gelu);
          const mlp = linearCols(act, 1, w[p + "mlp.down.W"], w[p + "mlp.down.b"], F, D, range(0, D), new Float32Array(D));
          for (let i = 0; i < D; i++) x[i] += mlp[i];
        }
        return head(w, x, 1);
      }
      let lg;
      seq.forEach((t, pos) => { lg = step(pos, t); });
      for (let s = 0; s < maxNew && seq.length < cfg.context_length; s++) {
        logits.push(lg); const t = argmax(lg); out.push(t);
        if (onStep) onStep({ pos: seq.length, tok: t, table: table.slice() });
        if (t === end) break;
        seq.push(t); lg = step(seq.length - 1, t);
      }
      return { ids: out, logits, table, pages: pool.length };
    }
    return { forward, forwardPP, greedy, decodePaged, argmax, D, H, F, L, V };
  }

  // ------------------------------------------------------------------ counts and schedules (parallel.py's arithmetic)
  function stageMacs(cfg, T) {
    const d = cfg.d_model, F = cfg.d_ff, V = cfg.vocab_size, H = cfg.n_heads;
    const att = T * (T + 1) / 2 * (d / H) * 2 * H;
    return { embed: 0, block: T * (d * 3 * d + d * d + 2 * d * F) + att, head: T * d * V };
  }
  function gpipe(costs, m) {
    const p = costs.length, end = costs.map(() => new Array(m).fill(0)), cells = [];
    for (let j = 0; j < m; j++) for (let s = 0; s < p; s++) {
      const start = Math.max(s ? end[s - 1][j] : 0, j ? end[s][j - 1] : 0);
      end[s][j] = start + costs[s] / m; cells.push({ stage: s, micro: j, start, end: end[s][j] });
    }
    const total = end[p - 1][m - 1], work = costs.reduce((a, b) => a + b, 0);
    return { m, total, cells, busy: work / (p * total), bubble: 1 - work / (p * total), formula: (p - 1) / (m + p - 1) };
  }
  const kvPerToken = cfg => 2 * cfg.n_layers * cfg.d_model;
  function memory(lengths, cfg, page = 16) {
    const per = kvPerToken(cfg), ctx = cfg.context_length, used = lengths.reduce((a, b) => a + b, 0) * per;
    const contiguous = lengths.length * ctx * per, paged = lengths.reduce((a, n) => a + Math.ceil(n / page) * page, 0) * per;
    return { per_token: per, used, contiguous, paged, page, pages: lengths.map(n => Math.ceil(n / page)), waste_contiguous: 1 - used / contiguous, waste_paged: 1 - used / paged };
  }
  function batching(gen, slots = 4) {
    let staticSteps = 0; const groups = [];
    for (let i = 0; i < gen.length; i += slots) { const g = gen.slice(i, i + slots); groups.push({ requests: g.map((_, k) => i + k), steps: Math.max(...g) }); staticSteps += Math.max(...g); }
    const left = gen.map((_, i) => i), active = new Map(), timeline = []; let step = 0;
    while (left.length || active.size) {
      while (left.length && active.size < slots) { const r = left.shift(); active.set(r, gen[r]); timeline.push({ request: r, start: step }); }
      step++;
      for (const [r, n] of Array.from(active)) { if (n - 1 === 0) { active.delete(r); timeline.find(t => t.request === r).end = step; } else active.set(r, n - 1); }
    }
    const useful = gen.reduce((a, b) => a + b, 0);
    return { slots, gen, useful, static_steps: staticSteps, static_slot_steps: staticSteps * slots, static_groups: groups, continuous_steps: step, continuous_slot_steps: step * slots, timeline,
             static_busy: useful / (staticSteps * slots), continuous_busy: useful / (step * slots) };
  }

  root.PAR = { make, stageMacs, gpipe, kvPerToken, memory, batching };
})(typeof window !== "undefined" ? window : globalThis);
