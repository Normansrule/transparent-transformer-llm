/* Track B: one small canvas plotter for the iris lessons. Species differ by colour and by shape (circle, square,
   triangle), and test flowers are drawn hollow, so nothing depends on colour alone. */
(function (root) {
  "use strict";
  const css = k => getComputedStyle(document.documentElement).getPropertyValue(k).trim();
  const COL = ["--a-picture", "--accent", "--a-hand"];
  function fit(cv, ratio) {
    const r = devicePixelRatio || 1, W = cv.clientWidth || cv.width, H = Math.round(W * ratio);
    cv.width = W * r; cv.height = H * r; cv.style.height = H + "px";
    const g = cv.getContext("2d"); g.setTransform(r, 0, 0, r, 0, 0); g.clearRect(0, 0, W, H); return { g, W, H };
  }
  function mark(g, x, y, k, hollow, s = 4.5) {
    g.beginPath();
    if (k === 0) g.arc(x, y, s, 0, 7);
    else if (k === 1) g.rect(x - s, y - s, 2 * s, 2 * s);
    else { g.moveTo(x, y - s * 1.2); g.lineTo(x + s * 1.1, y + s * 0.8); g.lineTo(x - s * 1.1, y + s * 0.8); g.closePath(); }
    if (hollow) { g.lineWidth = 1.6; g.stroke(); } else { g.globalAlpha = 0.85; g.fill(); g.globalAlpha = 1; }
  }
  /* o: { ratio, xr: [lo, hi], yr: [lo, hi], xlab, ylab, pts: [[x, y, cls, hollow]], fns: [{ f, colour, width, dash }],
     segs: [[x1, y1, x2, y2, colour]], ylog, ystep (decades between y ticks) } -> { X, Y, inv } for callers that draw more */
  function plot(cv, o) {
    const { g, W, H } = fit(cv, o.ratio ?? 0.62), P = { l: 48, r: 12, t: 12, b: 36 };
    const tx = v => o.ylog ? Math.log10(v) : v, [y0, y1] = o.yr.map(tx);
    const X = v => P.l + (v - o.xr[0]) / (o.xr[1] - o.xr[0]) * (W - P.l - P.r), Y = v => P.t + (y1 - tx(v)) / (y1 - y0) * (H - P.t - P.b);
    g.font = `11.5px ${css("--mono")}`; g.lineWidth = 1; g.fillStyle = css("--ink-2");
    const ticks = (lo, hi) => { const st = [0.1, 0.2, 0.5, 1, 2, 5, 10].find(s => (hi - lo) / s <= 8); const out = []; for (let v = Math.ceil(lo / st) * st; v <= hi + 1e-9; v += st) out.push(+v.toFixed(6)); return out; };
    for (const v of ticks(o.xr[0], o.xr[1])) { g.strokeStyle = css("--line"); g.beginPath(); g.moveTo(X(v), P.t); g.lineTo(X(v), H - P.b); g.stroke(); g.textAlign = "center"; g.fillText(String(v), X(v), H - P.b + 14); }
    const ys = o.ystep || 1, yt = o.ylog ? Array.from({ length: Math.floor((Math.floor(y1) - Math.ceil(y0 / ys) * ys) / ys) + 1 }, (_, i) => 10 ** (Math.ceil(y0 / ys) * ys + i * ys)) : ticks(o.yr[0], o.yr[1]);
    for (const v of yt) { g.strokeStyle = css("--line"); g.beginPath(); g.moveTo(P.l, Y(v)); g.lineTo(W - P.r, Y(v)); g.stroke(); g.textAlign = "right"; g.fillText(o.ylog ? (v >= 1e3 || v < 1e-3 ? "1e" + Math.round(Math.log10(v)) : String(v)) : String(v), P.l - 6, Y(v) + 4); }
    g.textAlign = "center"; if (o.xlab) g.fillText(o.xlab, (P.l + W - P.r) / 2, H - 6);
    g.save(); g.translate(12, (P.t + H - P.b) / 2); g.rotate(-Math.PI / 2); if (o.ylab) g.fillText(o.ylab, 0, 0); g.restore(); g.textAlign = "left";
    g.save(); g.beginPath(); g.rect(P.l, P.t, W - P.l - P.r, H - P.t - P.b); g.clip();
    if (o.shade) {                                         // light tint where shade(x, y) is true: the side answering 1
      g.fillStyle = css("--accent"); g.globalAlpha = 0.1; g.beginPath(); const nx = 90, ny = 60, cw = (W - P.l - P.r) / nx, ch = (H - P.t - P.b) / ny;
      for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) { const xv = o.xr[0] + (i + 0.5) / nx * (o.xr[1] - o.xr[0]), yv = y1 - (j + 0.5) / ny * (y1 - y0); if (o.shade(xv, yv)) g.rect(P.l + i * cw, P.t + j * ch, cw + 0.5, ch + 0.5); }
      g.fill(); g.globalAlpha = 1;          // one path, filled once, so overlapping cells do not darken
    }
    for (const [a, b, c, d, col] of o.segs || []) { g.strokeStyle = css(col || "--ink-2"); g.lineWidth = 1; g.setLineDash([3, 3]); g.beginPath(); g.moveTo(X(a), Y(b)); g.lineTo(X(c), Y(d)); g.stroke(); g.setLineDash([]); }
    for (const pl of o.polys || []) {                      // polylines: contours and descent paths
      g.strokeStyle = css(pl.colour || "--ink"); g.lineWidth = pl.width || 1; g.setLineDash(pl.dash || []); g.beginPath();
      pl.pts.forEach(([a, b], i) => (i ? g.lineTo(X(a), Y(b)) : g.moveTo(X(a), Y(b)))); g.stroke(); g.setLineDash([]);
      if (pl.dots) { g.fillStyle = css(pl.colour || "--ink"); for (const [a, b] of pl.pts) { g.beginPath(); g.arc(X(a), Y(b), pl.dots, 0, 7); g.fill(); } }
    }
    for (const [x, y, k, hollow] of o.pts || []) { g.fillStyle = g.strokeStyle = css(COL[k] || "--ink"); mark(g, X(x), Y(y), k, hollow); }
    for (const fn of o.fns || []) {
      g.strokeStyle = css(fn.colour || "--ink"); g.lineWidth = fn.width || 2; g.setLineDash(fn.dash || []); g.beginPath(); let on = false;
      for (let i = 0; i <= 240; i++) { const x = o.xr[0] + (o.xr[1] - o.xr[0]) * i / 240, y = fn.f(x); if (!isFinite(y)) { on = false; continue; } const py = Math.max(-1e4, Math.min(1e4, Y(y))); on ? g.lineTo(X(x), py) : g.moveTo(X(x), py); on = true; }
      g.stroke(); g.setLineDash([]);
    }
    g.restore();
    return { g, W, H, X, Y, P, inv: (px, py) => [o.xr[0] + (px - P.l) / (W - P.l - P.r) * (o.xr[1] - o.xr[0]), y1 - (py - P.t) / (H - P.t - P.b) * (y1 - y0)] };
  }
  const legend = () => `<span class="k s0">setosa</span><span class="k s1">versicolor</span><span class="k s2">virginica</span><span class="k hollow">hollow: test flower</span>`;
  root.PL = { plot, fit, mark, css, legend, COL };
})(window);
