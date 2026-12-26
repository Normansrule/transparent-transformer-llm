/* cent-core.js - shared state for the Centurion page: the build's data, the record, the shipped models (decoded on
   first use), colours per kind of layer, number formats, and the twin's trace of a text (every layer's numbers).
   window.CX. Every number shown comes from window.CENT running the shipped FP8 weights. */
(function (root) {
  "use strict";
  const doc = document, $ = id => doc.getElementById(id);
  const data = JSON.parse($("cx-data").textContent), REC = root.CENT_RECORD, C = root.CENT, S = root.CSPEC;
  const D = C.data(root.CORPUS);
  const css = k => getComputedStyle(doc.documentElement).getPropertyValue(k).trim();
  const KIND = { sliding: "--k-sliding", global: "--k-global", linear: "--k-linear", moe: "--k-moe", router: "--k-moe", dense: "--k-dense", tap: "--k-tap", correct: "--k-correct", verifier: "--k-verifier",
    halt: "--k-loop", pass: "--k-loop", loop: "--k-loop", embed: "--accent", input: "--ink-2", registers: "--k-correct", head: "--accent", mtp: "--k-dense", norm: "--line-strong", gate: "--k-sliding", add: "--accent" };
  const col = k => css(KIND[k] || "--ink-2");
  const reduce = () => matchMedia("(prefers-reduced-motion: reduce)").matches;
  const f = (v, d = 3) => { if (!isFinite(v)) return String(v); const s = Math.abs(v) >= 1e4 ? v.toExponential(2) : v.toFixed(d); return /^-0\.?0*$/.test(s) ? s.slice(1) : s.replace("-", "−"); };
  const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
  const showChar = c => (c === " " ? "␣" : c === "\n" ? "↵" : c);
  // diverging colour for a value: negative cool, positive warm, 0 the panel colour
  function rgb(c) { if (c.startsWith("#")) { const h = c.slice(1); return [0, 2, 4].map(i => parseInt(h.slice(i, i + 2), 16)); } const m = c.match(/[\d.]+/g); return m ? m.slice(0, 3).map(Number) : [128, 128, 128]; }
  const mix = (a, b, t) => { const A = rgb(a), B = rgb(b); return `rgb(${A.map((x, i) => Math.round(x + (B[i] - x) * t)).join(",")})`; };
  function heat(v, scale) { const t = Math.max(-1, Math.min(1, v / (scale || 1))); return t < 0 ? mix(css("--zero"), css("--neg"), -t) : mix(css("--zero"), css("--pos"), t); }
  const models = {};
  function model(key) { if (!models[key]) models[key] = C.unpack(REC.weights[key]); return models[key]; }
  // the twin's full record of a text: one pass and two (for the loop), cached by text
  const traces = new Map();
  function trace(text, passes = 1) {
    const k = passes + "|" + text; if (traces.has(k)) return traces.get(k);
    const m = model("c100_0"), ids = Array.from(D.enc(text)).slice(-m.cfg.T), out = m.trace(ids, { passes });
    const t = { text, ids, out, m, R: out.R, S: out.S };
    traces.set(k, t); if (traces.size > 6) traces.delete(traces.keys().next().value);
    return t;
  }
  /* v84: the twin can be trained live from "Every unit". Its weights then change in place, so every section that reads
     model("c100_0") sees the new weights; changed() drops the cached traces and tells the sections to redraw. */
  let liveSteps = 0;
  function changed(steps) {
    liveSteps = steps; traces.clear();
    let chip = $("cx-live-chip");
    if (!chip && steps > 0) { chip = doc.createElement("a"); chip.id = "cx-live-chip"; chip.className = "live-chip"; chip.href = "#ua-live-box"; $("cx-nav").after(chip); }
    if (chip) { chip.hidden = steps === 0; chip.textContent = `Twin trained live: ${steps} step${steps === 1 ? "" : "s"}`; }
    root.dispatchEvent(new CustomEvent("cx-weights", { detail: { steps } }));
  }
  const sig = v => 1 / (1 + Math.exp(-v));
  function softmaxRow(L, o, V) { let m = -Infinity; for (let v = 0; v < V; v++) m = Math.max(m, L[o + v]); const p = new Float64Array(V); let z = 0; for (let v = 0; v < V; v++) { p[v] = Math.exp(L[o + v] - m); z += p[v]; } for (let v = 0; v < V; v++) p[v] /= z; return p; }
  function topk(p, k) { return Array.from(p, (v, i) => [v, i]).sort((a, b) => b[0] - a[0] || a[1] - b[1]).slice(0, k); }
  // theme button (same storage key as the rest of the course)
  $("sh-theme").addEventListener("click", () => {
    const t = doc.documentElement.dataset.theme === "dark" ? "light" : "dark"; doc.documentElement.dataset.theme = t;
    try { localStorage.setItem("tt.theme", t); } catch (e) {}
    root.dispatchEvent(new Event("cx-theme"));
  });
  // section nav highlights the section in view
  const links = Array.from(doc.querySelectorAll("#cx-nav a"));
  const io = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting) links.forEach(a => a.classList.toggle("on", a.getAttribute("href") === "#" + e.target.id)); }), { rootMargin: "-40% 0px -55% 0px" });
  doc.querySelectorAll("section.cx-sec").forEach(s => io.observe(s));
  // a canvas sized to its box at the device's pixel ratio
  function fit(cv, h) { const r = devicePixelRatio || 1, W = cv.clientWidth || 600, H = h || cv.clientHeight || 300; cv.width = Math.round(W * r); cv.height = Math.round(H * r); if (h) cv.style.height = h + "px"; const g = cv.getContext("2d"); g.setTransform(r, 0, 0, r, 0, 0); return { g, W, H }; }
  // a line chart: series [{v: [..], x: [..]?, colour, dash, w}], o: {h, min, max, log, xlabel, xs}
  // v80: the first time a chart is drawn it draws itself in when it scrolls into view (reduced motion: drawn at once)
  const inked = new WeakSet(), waiting = new WeakMap();
  const chartIO = "IntersectionObserver" in root ? new IntersectionObserver(es => es.forEach(e => { if (!e.isIntersecting) return; chartIO.unobserve(e.target);
    const a = waiting.get(e.target); waiting.delete(e.target); if (a) root.MO.tween(p => chartNow(e.target, a[0], Object.assign({}, a[1], { p })), { duration: 900, ease: "outCubic" }); }), { rootMargin: "0px 0px -8% 0px" }) : null;
  function chart(cv, series, o = {}) {
    if (o.p == null && !inked.has(cv) && chartIO && root.MO && root.MO.on()) {
      inked.add(cv); const r = cv.getBoundingClientRect();
      if (r.top < innerHeight && r.bottom > 0) return root.MO.tween(p => chartNow(cv, series, Object.assign({}, o, { p })), { duration: 900, ease: "outCubic" });
      waiting.set(cv, [series, o]); chartIO.observe(cv); return chartNow(cv, series, Object.assign({}, o, { p: 0.001 }));
    }
    if (waiting.has(cv)) { waiting.set(cv, [series, o]); return chartNow(cv, series, Object.assign({}, o, { p: 0.001 })); }
    return chartNow(cv, series, o);
  }
  function chartNow(cv, series, o = {}) {
    const { g, W, H } = fit(cv, o.h || 240); g.clearRect(0, 0, W, H);
    const L = 52, B = 26, top = series.some(s => s.label) ? 30 : 12, Rr = 12, all = series.flatMap(s => s.v).filter(Number.isFinite);
    const tr = v => (o.log ? Math.log10(Math.max(v, 1e-12)) : v);
    let hi = o.max ?? Math.max(...all.map(tr)), lo = o.min ?? Math.min(o.zero === false ? Infinity : 0, ...all.map(tr)); if (o.log) { lo = Math.floor(Math.min(...all.map(tr))); hi = Math.ceil(hi); }
    const xs = series.flatMap(s => s.x || s.v.map((_, i) => i)), x0 = Math.min(...xs), x1 = Math.max(...xs);
    const X = x => L + (W - L - Rr) * (x1 > x0 ? (x - x0) / (x1 - x0) : 0), Y = v => top + (H - top - B) * (1 - (tr(v) - lo) / (hi - lo || 1));
    g.font = "11px " + css("--mono"); g.lineWidth = 1;
    for (let t = 0; t <= 4; t++) { const v = lo + (hi - lo) * t / 4, y = top + (H - top - B) * (1 - t / 4); g.strokeStyle = css("--line"); g.beginPath(); g.moveTo(L, y); g.lineTo(W - Rr, y); g.stroke(); g.fillStyle = css("--ink-2"); g.fillText(o.log ? (o.fmtY || (x => { const y = 10 ** x; return y >= 0.01 && y < 1e4 ? +y.toPrecision(2) + "" : y.toExponential(1); }))(v) : (o.fmtY ? o.fmtY(v) : v.toFixed(2)), 4, y + 4); }
    g.fillStyle = css("--ink-2"); if (o.xlabel) g.fillText(o.xlabel, L, H - 6); g.textAlign = "right"; g.fillText(o.fmtX ? o.fmtX(x1) : String(x1), W - Rr, H - 6); g.textAlign = "left";
    for (const s of series) {
      const xv = s.x || s.v.map((_, i) => i), n = o.p == null ? s.v.length : Math.max(1, Math.ceil(o.p * s.v.length));
      g.strokeStyle = s.colour; g.lineWidth = s.w || 2; g.setLineDash(s.dash || []); g.beginPath();
      let on = false; for (let i = 0; i < n; i++) { const v = s.v[i]; if (!Number.isFinite(v)) { on = false; continue; } const px = X(xv[i]), py = Y(v); on ? g.lineTo(px, py) : g.moveTo(px, py); on = true; }
      g.stroke(); g.setLineDash([]);
      if (s.dots) { g.fillStyle = s.colour; for (let i = 0; i < n; i++) if (Number.isFinite(s.v[i])) { g.beginPath(); g.arc(X(xv[i]), Y(s.v[i]), 2.6, 0, 7); g.fill(); } }
    }
    let lx = L + 8; g.font = "600 11px " + css("--sans");                 // legend along the top of the plot
    for (const s of series) if (s.label) { const w = g.measureText(s.label).width; g.fillStyle = css("--surface"); g.globalAlpha = 0.85; g.fillRect(lx - 3, 4, w + 22, 16); g.globalAlpha = 1; g.fillStyle = s.colour; g.fillRect(lx, 9, 12, 4); g.fillStyle = css("--ink"); g.fillText(s.label, lx + 16, 16); lx += w + 30; }
    return { X, Y };
  }
  // a heat map of rows x cols, values in [0, 1] (or signed with o.signed), labels on the left
  function heatmap(cv, M, o = {}) {
    const R = M.length, Cn = M[0].length, lw = o.lw ?? 46, cell = Math.max(2, Math.min(o.maxCell || 18, Math.floor(((cv.clientWidth || 600) - lw - 6) / Cn))), ch = o.ch || Math.max(2, Math.min(o.maxRow || 12, cell));
    const H = R * ch + (o.top || 18) + 4, { g, W } = fit(cv, H); g.clearRect(0, 0, W, H);
    const scale = o.scale || Math.max(1e-12, ...M.flat().filter(Number.isFinite).map(Math.abs)), top = o.top || 18;
    for (let r = 0; r < R; r++) for (let c = 0; c < Cn; c++) { const v = M[r][c]; if (v == null || !Number.isFinite(v)) continue; g.fillStyle = o.signed ? heat(v, scale) : mix(css("--surface-2"), o.colour || css("--accent"), Math.min(1, v / scale)); g.fillRect(lw + c * cell, top + r * ch, cell - (cell > 4 ? 1 : 0), ch - (ch > 4 ? 1 : 0)); }
    g.fillStyle = css("--ink-2"); g.font = "10px " + css("--mono");
    if (o.rowLabel) for (let r = 0; r < R; r++) { const t = o.rowLabel(r); if (t) g.fillText(t, 2, top + r * ch + ch - 1); }
    if (o.colLabel) for (let c = 0; c < Cn; c++) { const t = o.colLabel(c); if (t) g.fillText(t, lw + c * cell + 1, 12); }
    return { cell, ch, lw, top };
  }
  function strip(values, scale) {
    const sc = scale || Math.max(1e-9, ...Array.from(values, Math.abs));
    return `<div class="strip" role="img" aria-label="${values.length} numbers from ${f(Math.min(...values))} to ${f(Math.max(...values))}">${Array.from(values, v => `<i style="background:${heat(v, sc)}" title="${f(v)}"></i>`).join("")}</div>`;
  }
  // v80: sections arrive with motion: the heading's words and its colour bar, then panels rise with the scroll
  function arrive() {
    const MO = root.MO; if (!MO) return;
    const secs = Array.from(doc.querySelectorAll("section.cx-sec"));
    secs.forEach(sec => { const a = links.find(l => l.getAttribute("href") === "#" + sec.id); if (a) a.style.setProperty("--sec", getComputedStyle(sec).getPropertyValue("--sec")); });
    if (!MO.on()) { secs.forEach(s => s.querySelector(":scope > h2")?.classList.add("grow")); return; }
    const io2 = new IntersectionObserver(es => es.forEach(e => { if (!e.isIntersecting) return; io2.unobserve(e.target);
      const h = e.target.querySelector(":scope > h2"); if (!h) return; h.classList.add("grow");
      if (e.target.getBoundingClientRect().top > innerHeight * 0.6) MO.words(h, { gap: 45 }); }), { rootMargin: "0px 0px 12% 0px" });
    secs.forEach(s => io2.observe(s));
    MO.scroll("section.cx-sec > :is(.grid2, .chart-box, .dash, .tbl-wrap, .eqbox, .cards, .sliders, figure, .lk-stage, .lk-ctl)");
  }
  doc.readyState === "loading" ? doc.addEventListener("DOMContentLoaded", arrive) : setTimeout(arrive, 0);
  root.CX = { data, REC, C, S, D, css, col, KIND, reduce, f, esc, showChar, heat, mix, model, trace, changed, liveSteps: () => liveSteps, sig, softmaxRow, topk, fit, chart, heatmap, strip, $ };
})(window);
