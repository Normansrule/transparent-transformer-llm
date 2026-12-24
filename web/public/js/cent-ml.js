/* cent-ml.js - the machine learning section: one real training step on a copy of the twin (loss terms, gradient
   size per layer with and without the taps' deep supervision), Muon's orthogonalised update against the raw gradient
   (singular values), the warmup-stable-decay schedule from Run itself, a PCA map of the learned character vectors,
   and two applications of the twin's features: linear probes for the kind of sentence, and semantic search. */
(function () {
  "use strict";
  const X = window.CX, { C, $, f, esc, css, col } = X, G = C.G, tw = X.data.twinCfg, L = tw.L;
  let lastGrad = null;

  // ------------------------------------------------------------------------------------------ eigenvalues (Jacobi)
  function eigSym(A, n) {                                            // symmetric n x n (Float64Array), returns eigenvalues and vectors
    const a = Float64Array.from(A), v = new Float64Array(n * n); for (let i = 0; i < n; i++) v[i * n + i] = 1;
    for (let sweep = 0; sweep < 60; sweep++) {
      let off = 0; for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) off += a[i * n + j] ** 2; if (off < 1e-20) break;
      for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) {
        const apq = a[p * n + q]; if (Math.abs(apq) < 1e-30) continue;
        const th = (a[q * n + q] - a[p * n + p]) / (2 * apq), t = Math.sign(th || 1) / (Math.abs(th) + Math.sqrt(th * th + 1)), c = 1 / Math.sqrt(t * t + 1), s = t * c;
        for (let k = 0; k < n; k++) { const akp = a[k * n + p], akq = a[k * n + q]; a[k * n + p] = c * akp - s * akq; a[k * n + q] = s * akp + c * akq; }
        for (let k = 0; k < n; k++) { const apk = a[p * n + k], aqk = a[q * n + k]; a[p * n + k] = c * apk - s * aqk; a[q * n + k] = s * apk + c * aqk; }
        for (let k = 0; k < n; k++) { const vkp = v[k * n + p], vkq = v[k * n + q]; v[k * n + p] = c * vkp - s * vkq; v[k * n + q] = s * vkp + c * vkq; }
      }
    }
    const idx = Array.from({ length: n }, (_, i) => i).sort((i, j) => a[j * n + j] - a[i * n + i]);
    return { val: idx.map(i => a[i * n + i]), vec: idx.map(i => Array.from({ length: n }, (_, k) => v[k * n + i])) };
  }
  function singular(M, m, n) {                                       // singular values of an m x n matrix
    const k = Math.min(m, n), A = new Float64Array(k * k);
    for (let i = 0; i < k; i++) for (let j = 0; j <= i; j++) { let s = 0; if (m <= n) for (let c = 0; c < n; c++) s += M[i * n + c] * M[j * n + c]; else for (let r = 0; r < m; r++) s += M[r * n + i] * M[r * n + j]; A[i * k + j] = A[j * k + i] = s; }
    return eigSym(A, k).val.map(v => Math.sqrt(Math.max(0, v)));
  }

  // ------------------------------------------------------------------------------------------ one real step
  const win = (() => { const r = G.rng(99), len = tw.T + 1 + (tw.f.mtp ? tw.mtpN : 0); return C.batch(X.D.val, r, 4, len); })();
  function oneStep(taps) {
    const m = C.clone(X.model("c100_0")), t0 = performance.now();
    const loss = G.record(() => m.loss(win, 4, { passes: 1, tapScale: taps ? 1 : 0 })); G.backward(loss);
    const per = [];
    for (let l = 1; l <= L; l++) { let s = 0; for (const p of m.named) if (p.grad && p.name.startsWith(`L${l}.`)) for (const g of p.grad) s += g * g; per.push(Math.sqrt(s)); }
    const W = m.named.find(p => p.name === "L1.att.in");
    return { per, parts: loss.parts, total: loss.data[0], ms: performance.now() - t0, W: W && W.grad ? { g: Float32Array.from(W.grad), shape: W.shape } : null };
  }
  function drawGrad() {
    if (!lastGrad) return; const kinds = X.S.kinds(Object.assign({}, X.S.TWIN, { L }));
    const ser = [{ v: lastGrad.on.per, colour: css("--k-tap"), label: "with taps", w: 2 }];
    if (lastGrad.off) ser.push({ v: lastGrad.off.per, colour: css("--k-verifier"), dash: [5, 4], label: "final head only", w: 2 });
    X.chart($("ml-grad"), ser.map(s => Object.assign(s, { x: s.v.map((_, i) => i + 1) })), { log: true, xlabel: "layer", h: 240 });
    const P = lastGrad.on.parts, rows = Object.entries(P).filter(([k]) => k !== "acc").map(([k, v]) => `<tr><td>${esc(k)}</td><td>${f(v, 4)}</td></tr>`).join("");
    const ratio = lastGrad.off ? lastGrad.on.per.slice(0, 25).reduce((a, b) => a + b, 0) / lastGrad.off.per.slice(0, 25).reduce((a, b) => a + b, 0) : null;
    $("ml-parts").innerHTML = `<h4>Loss terms on this batch</h4><table class="tbl mini"><tbody>${rows}<tr><td><b>weighted total</b></td><td><b>${f(lastGrad.on.total, 4)}</b></td></tr></tbody></table>` +
      `<p class="note">${(100 * P.acc).toFixed(1)}% of the ${4 * tw.T} next characters right. ${ratio ? `In layers 1 to 25 the slopes are ${ratio.toFixed(1)} times bigger with the taps' losses than without.` : "Untick deep supervision and run again to compare."}</p>`;
  }
  function drawSV() {
    if (!lastGrad || !lastGrad.on.W) return; const { g, shape } = lastGrad.on.W, [m, n] = shape;
    const raw = singular(g, m, n), mx = raw[0], O = C.ns5(g, m, n), orth = singular(O, m, n);
    X.chart($("ml-sv"), [{ v: raw.map(v => v / mx), colour: css("--ink-2"), dots: true, label: "raw ÷ largest" }, { v: orth, colour: css("--k-global"), dots: true, label: "after Newton-Schulz" }], { xlabel: "singular value, largest first", h: 220, min: 0 });
  }
  $("ml-step").onclick = () => {
    $("ml-status").textContent = "Running forward, loss and backward through 100 layers…";
    setTimeout(() => {
      const on = oneStep(true), off = $("ml-taps").checked ? null : oneStep(false);
      lastGrad = { on, off: off || (lastGrad && lastGrad.off) };
      if (!$("ml-taps").checked) lastGrad.off = off;
      $("ml-status").textContent = `Forward and backward on ${4 * tw.T} characters took ${on.ms.toFixed(0)} ms.`;
      drawGrad(); drawSV();
    }, 20);
  };
  $("ml-taps").onchange = () => $("ml-step").click();

  // ------------------------------------------------------------------------------------------ the schedule
  function wsd() {
    const r = { steps: X.data.c100.steps, lr: X.data.run.lr, warm: 50, decayFrom: 0.8, lrAt: C.Run.prototype.lrAt, tapScale: C.Run.prototype.tapScale }, n = r.steps, s = Array.from({ length: n }, (_, i) => i + 1);
    X.chart($("ml-wsd"), [{ v: s.map(i => r.lrAt(i) / r.lr), x: s, colour: css("--k-global"), label: "learning rate ÷ peak" }, { v: s.map(i => r.tapScale(i)), x: s, colour: css("--k-tap"), dash: [5, 4], label: "tap weight scale" }], { xlabel: "step", h: 200, min: 0, max: 1.05 });
  }

  // ------------------------------------------------------------------------------------------ the character map (PCA)
  function emb() {
    const m = X.model("c100_0"), V = m.cfg.V, d = m.cfg.d, E = m.E.data, mu = new Float64Array(d);
    for (let v = 0; v < V; v++) for (let j = 0; j < d; j++) mu[j] += E[v * d + j] / V;
    const Cv = new Float64Array(d * d); for (let v = 0; v < V; v++) for (let i = 0; i < d; i++) for (let j = 0; j < d; j++) Cv[i * d + j] += (E[v * d + i] - mu[i]) * (E[v * d + j] - mu[j]) / V;
    const { val, vec } = eigSym(Cv, d), tot = val.reduce((a, b) => a + Math.max(0, b), 0);
    const pts = Array.from({ length: V }, (_, v) => [0, 1].map(k => { let s = 0; for (let j = 0; j < d; j++) s += (E[v * d + j] - mu[j]) * vec[k][j]; return s; }));
    const cls = c => /[aeiou]/.test(c) ? ["vowel", "--k-tap"] : /[a-z]/.test(c) ? ["consonant", "--k-sliding"] : /[A-Z]/.test(c) ? ["capital", "--k-global"] : /[0-9]/.test(c) ? ["digit", "--k-moe"] : ["space or punctuation", "--k-linear"];
    function draw() {
      const { g, W, H } = X.fit($("ml-emb"), 380); g.clearRect(0, 0, W, H);
      const xs = pts.map(p => p[0]), ys = pts.map(p => p[1]), x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys), pad = 26;
      const P = p => [pad + (W - 2 * pad) * (p[0] - x0) / (x1 - x0), pad + (H - 2 * pad) * (1 - (p[1] - y0) / (y1 - y0))];
      g.font = `600 14px ${css("--mono")}`; g.textAlign = "center"; g.textBaseline = "middle";
      pts.forEach((p, v) => { const [x, y] = P(p), c = X.D.chars[v], [, k] = cls(c); g.fillStyle = X.mix(css("--surface"), css(k), 0.25); g.beginPath(); g.arc(x, y, 11, 0, 7); g.fill(); g.fillStyle = css(k); g.fillText(X.showChar(c), x, y); });
      g.textAlign = "left"; g.textBaseline = "alphabetic";
      let lx = 10; g.font = `600 12px ${css("--sans")}`; for (const [t, k] of [["vowel", "--k-tap"], ["consonant", "--k-sliding"], ["capital", "--k-global"], ["digit", "--k-moe"], ["space or punctuation", "--k-linear"]]) { g.fillStyle = css(k); g.fillRect(lx, H - 14, 10, 10); g.fillStyle = css("--ink-2"); g.fillText(t, lx + 14, H - 5); lx += g.measureText(t).width + 30; }
    }
    draw(); window.addEventListener("cx-theme", draw);
    // which characters sit closest together (cosine on the full 16-number vectors)
    const cos = (a, b) => { let s = 0, na = 0, nb = 0; for (let j = 0; j < d; j++) { const x = E[a * d + j] - mu[j], y = E[b * d + j] - mu[j]; s += x * y; na += x * x; nb += y * y; } return s / Math.sqrt(na * nb); };
    const id = c => X.D.chars.indexOf(c), pairs = [["a", "e"], ["0", "5"], ["a", "5"]].filter(([a, b]) => id(a) >= 0 && id(b) >= 0);
    $("ml-emb-cap").textContent = `The two axes keep ${(100 * (val[0] + val[1]) / tot).toFixed(0)}% of the spread. Cosine similarity on all ${d} numbers: ${pairs.map(([a, b]) => `“${a}” and “${b}” ${cos(id(a), id(b)).toFixed(2)}`).join(", ")}.`;
  }

  // ------------------------------------------------------------------------------------------ probes and search
  const KINDS = [["q", "Question list", s => s.startsWith("Questions people ask")], ["rep", "Weather report", s => s.startsWith("Weather report for")], ["day", "Normal day", s => / is usually .*A normal day/.test(s)],
    ["clim", "Climate", s => s.startsWith("The climate of")], ["city", "City profile", s => / is a city in /.test(s)], ["visit", "Travel tip", s => s.startsWith("If you visit")], ["sci", "Science fact", () => true]];
  const kindOf = s => KINDS.findIndex(k => k[2](s));
  const A0 = 16, A1 = 40, LAYERS = [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100];
  let feats = null;
  function sentences() {
    const lines = window.CORPUS.split("\n").filter(Boolean), tr = [], va = [], cntT = new Array(7).fill(0), cntV = new Array(7).fill(0);
    lines.forEach((s, i) => { if (s.length < A1) return; const k = kindOf(s); if (i % 10 === 9) { if (cntV[k] < 12) { va.push({ s, k }); cntV[k]++; } } else if (cntT[k] < 12) { tr.push({ s, k }); cntT[k]++; } });
    return { tr, va };
  }
  // mean of the token rows of each recorded layer (0 = the embedding entering layer 1)
  async function features(items, prog) {
    const m = X.model("c100_0"), d = m.cfg.d, T = A1 - A0, Bn = 12, out = items.map(() => LAYERS.map(() => new Float64Array(d)));
    for (let b0 = 0; b0 < items.length; b0 += Bn) {
      const part = items.slice(b0, b0 + Bn), B = part.length, ids = new Int32Array(B * T);
      part.forEach((it, b) => ids.set(X.D.enc(it.s.slice(A0, A1)), b * T));
      G.record(() => null); const o = m.forward(ids, B, T, { trace: true }); G.record(() => null);
      const S = o.S, R = o.R, first = o.rec.find(r => r.hout), add = (li, H) => { for (let b = 0; b < B; b++) for (let t = 0; t < T; t++) for (let j = 0; j < d; j++) out[b0 + b][li][j] += H[(b * S + R + t) * d + j] / T; };
      add(0, first.hin);
      for (const r of o.rec) if (r.hout && r.pass === 0) { const li = LAYERS.indexOf(r.l); if (li > 0) add(li, r.hout); }
      prog(Math.min(items.length, b0 + Bn)); await new Promise(res => setTimeout(res, 0));
    }
    return out;
  }
  function probe(Xtr, ytr, Xva, yva, K) {                           // softmax regression, standardised features, full-batch gradient descent
    const d = Xtr[0].length, mu = new Float64Array(d), sd = new Float64Array(d);
    Xtr.forEach(x => x.forEach((v, j) => (mu[j] += v / Xtr.length))); Xtr.forEach(x => x.forEach((v, j) => (sd[j] += (v - mu[j]) ** 2 / Xtr.length))); for (let j = 0; j < d; j++) sd[j] = Math.sqrt(sd[j]) + 1e-8;
    const z = x => Array.from(x, (v, j) => (v - mu[j]) / sd[j]), A = Xtr.map(z), Bv = Xva.map(z), W = new Float64Array(K * (d + 1));
    const prob = x => { const s = Array.from({ length: K }, (_, k) => { let a = W[k * (d + 1) + d]; for (let j = 0; j < d; j++) a += W[k * (d + 1) + j] * x[j]; return a; }), mx = Math.max(...s), e = s.map(v => Math.exp(v - mx)), t = e.reduce((p, q) => p + q, 0); return e.map(v => v / t); };
    for (let it = 0; it < 300; it++) {
      const gW = new Float64Array(W.length);
      A.forEach((x, n) => { const p = prob(x); for (let k = 0; k < K; k++) { const e = (p[k] - (ytr[n] === k)) / A.length; for (let j = 0; j < d; j++) gW[k * (d + 1) + j] += e * x[j]; gW[k * (d + 1) + d] += e; } });
      for (let i = 0; i < W.length; i++) W[i] -= 0.5 * (gW[i] + 1e-3 * W[i]);
    }
    const acc = (M, y) => M.reduce((a, x, n) => { const p = prob(x); return a + (p.indexOf(Math.max(...p)) === y[n]); }, 0) / M.length;
    return { train: acc(A, ytr), test: acc(Bv, yva) };
  }
  $("ml-probe").onclick = async () => {
    const st = $("ml-probe-s"); if (feats === "busy") return;
    const { tr, va } = sentences(), all = tr.concat(va); feats = "busy"; const t0 = performance.now();
    const F = await features(all, k => (st.textContent = `Reading sentence ${k} of ${all.length} through 100 layers…`));
    feats = { tr, va, F };
    const res = LAYERS.map((_, li) => probe(F.slice(0, tr.length).map(x => x[li]), tr.map(x => x.k), F.slice(tr.length).map(x => x[li]), va.map(x => x.k), 7));
    const best = res.reduce((b, r, i) => (r.test > res[b].test ? i : b), 0);
    X.chart($("ml-probe-c"), [{ v: res.map(r => r.test), x: LAYERS, colour: css("--k-tap"), dots: true, label: "held-out" }, { v: res.map(r => r.train), x: LAYERS, colour: css("--ink-2"), dash: [4, 4], label: "train" }, { v: LAYERS.map(() => 1 / 7), x: LAYERS, colour: css("--k-verifier"), dash: [2, 4], label: "chance" }], { xlabel: "layer", min: 0, max: 1, h: 220, fmtY: v => (100 * v).toFixed(0) + "%" });
    st.textContent = `${tr.length} training and ${va.length} held-out sentences in ${((performance.now() - t0) / 1000).toFixed(1)} s. Best layer: ${LAYERS[best]} with ${(100 * res[best].test).toFixed(1)}% held-out (the embedding alone: ${(100 * res[0].test).toFixed(1)}%).`;
    search();
  };
  async function search() {
    if (!feats || feats === "busy") { $("ml-hits").innerHTML = `<li class="note">Train the probes first: search uses the same sentence vectors.</li>`; return; }
    const q = $("ml-q").value.slice(0, 64) || "cold", m = X.model("c100_0"), d = m.cfg.d, ids = Array.from(X.D.enc(q)), o = m.trace(ids, {}), last = o.rec.filter(r => r.hout && r.l === L).pop(), v = new Float64Array(d);
    for (let t = 0; t < ids.length; t++) for (let j = 0; j < d; j++) v[j] += last.hout[(o.R + t) * d + j] / ids.length;
    const li = LAYERS.length - 1, items = feats.tr.concat(feats.va), cs = items.map((it, i) => { const w = feats.F[i][li]; let s = 0, a = 0, b = 0; for (let j = 0; j < d; j++) { s += v[j] * w[j]; a += v[j] * v[j]; b += w[j] * w[j]; } return [s / Math.sqrt(a * b), i]; }).sort((x, y) => y[0] - x[0]);
    const seen = new Set(), hits = []; for (const [c, i] of cs) { const s = items[i].s.slice(A0, A1); if (seen.has(s)) continue; seen.add(s); hits.push([c, items[i]]); if (hits.length === 5) break; }
    $("ml-hits").innerHTML = hits.map(([c, it]) => `<li><span class="mono">${f(c, 3)}</span> “…${esc(it.s.slice(A0, A1))}…” <span class="chip">${KINDS[it.k][1]}</span></li>`).join("");
  }
  $("ml-search").onclick = search; $("ml-q").addEventListener("keydown", e => { if (e.key === "Enter") search(); });

  wsd(); emb();
  window.addEventListener("cx-theme", () => { drawGrad(); drawSV(); wsd(); });
})();
