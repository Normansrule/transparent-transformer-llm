/* Track A, stage 2: matrices. The lesson model's first multiply, (11 x 64) @ (64 x 192) + b, recomputed here from
   docs/model.js: the picture draws all three matrices as cells, the try angle takes one answer apart. */
(function () {
  "use strict";
  const $ = s => document.querySelector(s);
  const TB = window.TB, E = window.Engine, css = k => getComputedStyle(document.documentElement).getPropertyValue(k).trim();
  const Wt = E.weights("aligned"), D = E.config.d_model, C = 3 * D, HD = D / E.config.n_heads;
  const ids = E.encode(E.formatPrompt("What is the weather in Los Angeles?")), T = ids.length;
  const ln = (x, g, b) => { const mu = x.reduce((s, v) => s + v, 0) / x.length, va = x.reduce((s, v) => s + (v - mu) ** 2, 0) / x.length; return x.map((v, i) => (v - mu) / Math.sqrt(va + 1e-5) * g[i] + b[i]); };
  const X = ids.map((id, t) => ln(Array.from({ length: D }, (_, i) => Wt["embed.tok"][id * D + i] + Wt["embed.pos"][t * D + i]), Wt["block0.ln1.g"], Wt["block0.ln1.b"]));
  const Wq = Wt["block0.attn.qkv.W"], bq = Wt["block0.attn.qkv.b"], w = (k, j) => Wq[k * C + j];
  const Y = X.map(x => Array.from({ length: C }, (_, j) => { let s = 0; for (let k = 0; k < D; k++) s += x[k] * w(k, j); return s + bq[j]; }));
  const piece = i => JSON.stringify(E.piece(ids[i])), f = (v, d = 4) => v.toFixed(d);
  const part = j => `${["query", "key", "value"][Math.floor(j / D)]} number ${(j % HD) + 1} of head ${Math.floor((j % D) / HD) + 1}`;
  const maxOf = a => Math.max(...a.flat().map(Math.abs));
  const mX = maxOf(X), mY = maxOf(Y); let mW = 0; for (const v of Wq) mW = Math.max(mW, Math.abs(v));
  function fit(cv, H) {
    const r = devicePixelRatio || 1, Wd = cv.clientWidth || cv.width;
    cv.width = Wd * r; cv.height = H * r; cv.style.height = H + "px";
    const g = cv.getContext("2d"); g.setTransform(r, 0, 0, r, 0, 0); g.clearRect(0, 0, Wd, H); return { g, W: Wd };
  }
  const cell = (g, v, m, x, y, cw, ch, pos, neg) => { g.fillStyle = v >= 0 ? pos : neg; g.globalAlpha = Math.min(1, 0.08 + 0.92 * Math.abs(v) / m); g.fillRect(x, y, cw, ch); };

  function picture() {
    const r = +$("#m-row").value, j = +$("#m-col").value, cv = $("#mm"), Wd = cv.clientWidth || 720;
    const gap = 10, top = 18, cw = (Wd - gap - 2) / (D + C), rh = Math.max(3 * cw, 7), H = Math.round(top + D * cw + gap + top + T * rh + 4);
    const { g } = fit(cv, H), pos = css("--accent"), neg = css("--a-hand"), x0 = 1, y0 = top + D * cw + gap + top, wx = x0 + D * cw + gap;
    g.font = `12px ${css("--mono")}`; g.fillStyle = css("--ink-2");
    const nar = Wd < 520; g.fillText(`W  ${D} × ${C}`, wx, 13); g.fillText(nar ? "X̂" : `X̂  ${T} × ${D}`, x0, y0 - 6); g.fillText(nar ? `Y  ${T} × ${C}` : `Y = X̂W + b  ${T} × ${C}`, wx, y0 - 6);
    for (let t = 0; t < T; t++) for (let k = 0; k < D; k++) cell(g, X[t][k], mX, x0 + k * cw, y0 + t * rh, cw + 0.3, rh + 0.3, pos, neg);
    for (let k = 0; k < D; k++) for (let c = 0; c < C; c++) cell(g, w(k, c), mW, wx + c * cw, top + k * cw, cw + 0.3, cw + 0.3, pos, neg);
    for (let t = 0; t < T; t++) for (let c = 0; c < C; c++) cell(g, Y[t][c], mY, wx + c * cw, y0 + t * rh, cw + 0.3, rh + 0.3, pos, neg);
    g.globalAlpha = 1; g.strokeStyle = css("--ink"); g.lineWidth = 1.5;
    g.strokeRect(x0, y0 + r * rh, D * cw, rh); g.strokeRect(wx + j * cw - 1, top, cw + 2, D * cw); g.strokeRect(wx + j * cw - 1.5, y0 + r * rh - 1.5, cw + 3, rh + 3);
    g.setLineDash([3, 3]); g.strokeStyle = css("--ink-2"); g.lineWidth = 1;
    g.beginPath(); g.moveTo(x0 + D * cw, y0 + (r + 0.5) * rh); g.lineTo(wx + j * cw - 2, y0 + (r + 0.5) * rh); g.moveTo(wx + (j + 0.5) * cw, top + D * cw); g.lineTo(wx + (j + 0.5) * cw, y0 + r * rh - 2); g.stroke(); g.setLineDash([]);
    $("#v-col").textContent = `${j + 1} of ${C}`;
    $("#mm-cap").textContent = `Row ${r + 1} (${piece(r)}) · column ${j + 1} + b = ${f(Y[r][j])}: the ${part(j)}, for this token. One of ${(T * C).toLocaleString("en-GB")} dot products, ${(T * D * C).toLocaleString("en-GB")} multiply-adds in all.`;
  }

  function terms() {
    const r = +$("#t-row").value, j = +$("#t-col").value, p = X[r].map((v, k) => v * w(k, j)), s = p.reduce((a, v) => a + v, 0);
    $("#v-tcol").textContent = `${j + 1} of ${C}`;
    const cv = $("#terms"), Wd = cv.clientWidth || 720, H = 200, { g } = fit(cv, H), m = Math.max(...p.map(Math.abs)), bw = (Wd - 8) / D, mid = H / 2;
    g.strokeStyle = css("--line"); g.beginPath(); g.moveTo(4, mid); g.lineTo(Wd - 4, mid); g.stroke();
    p.forEach((v, k) => { const h = v / m * (mid - 8); g.fillStyle = css(v >= 0 ? "--accent" : "--a-hand"); g.fillRect(4 + k * bw + 1, h >= 0 ? mid - h : mid, Math.max(1, bw - 2), Math.max(1, Math.abs(h))); });
    const big = p.map((v, k) => [v, k]).sort((a, b) => Math.abs(b[0]) - Math.abs(a[0]))[0];
    $("#t-cap").textContent = `${piece(r)} · column ${j + 1} (the ${part(j)}): ${D} products add to ${f(s)}, plus b = ${f(bq[j])}, gives ${f(s + bq[j])}. The biggest single term is number ${big[1] + 1}, ${f(big[0])}.`;
  }

  $("#hand-ok").innerHTML = `${TB.tick}<span>Recomputed in your browser: all ${(T * C).toLocaleString("en-GB")} entries of Y; entry (6, 1) = ${Y[5][0].toFixed(9)}.</span>`;
  PLAY.bind($("#mm-play"), { n: 64, ms: 90, step: k => { $("#m-col").value = 3 * k; picture(); } });
  ["#m-row", "#m-col"].forEach(s => $(s).addEventListener("input", picture));
  ["#t-row", "#t-col"].forEach(s => $(s).addEventListener("input", terms));
  const all = () => { picture(); terms(); };
  TB.onTheme(all); addEventListener("resize", all); all();
})();
