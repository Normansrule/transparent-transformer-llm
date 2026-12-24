/*
 * inspector.js - the Tensor Inspector: click any arrow, see the real tensor that flows along it.
 *
 *   const ins = Inspector.create(trace, { verify, katex });
 *   ins.open("L0.Q", buttonThatOpenedIt);   // shape, equation, heatmap with exact values on hover, stats, check
 *   Inspector.heat(canvas, op)              // the same colour scale, drawn small (crates, thumbnails, slabs)
 *   Inspector.colour(op)                    // value -> [r, g, b] for that tensor, used by the 3D scene
 *
 * Colours: signed tensors use a diverging scale (--neg ... --zero ... --pos), interpolated in OKLab so equal
 * steps look equal; non-negative tensors (attention, probabilities) use --zero ... --pos. The scale is fixed by
 * the 99th percentile of |value|, so one outlier cannot wash the rest out; the legend prints the exact range.
 */
(function (root) {
  "use strict";
  const T = root.Trace;
  // --------------------------------------------------------------- colour (sRGB <-> OKLab, Ottosson 2020)
  const lin = c => (c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4);
  const unlin = c => (c <= 0.0031308 ? 12.92 * c : 1.055 * c ** (1 / 2.4) - 0.055);
  function toLab(hex) {
    const n = parseInt(hex.replace("#", ""), 16), r = lin((n >> 16 & 255) / 255), g = lin((n >> 8 & 255) / 255), b = lin((n & 255) / 255);
    const l = Math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b), m = Math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b), s = Math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b);
    return [0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s, 1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s, 0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s];
  }
  function fromLab([L, A, B]) {
    const l = (L + 0.3963377774 * A + 0.2158037573 * B) ** 3, m = (L - 0.1055613458 * A - 0.0638541728 * B) ** 3, s = (L - 0.0894841775 * A - 1.291485548 * B) ** 3;
    const rgb = [4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s, -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s, -0.0041960863 * l - 0.7034186147 * m + 1.707614701 * s];
    return rgb.map(c => Math.round(255 * Math.min(1, Math.max(0, unlin(Math.min(1, Math.max(0, c)))))));
  }
  let LUT = null;
  function palette() {
    if (LUT) return LUT;
    const cs = getComputedStyle(document.documentElement), get = (k, d) => (cs.getPropertyValue(k).trim() || d);
    const neg = toLab(get("--neg", "#3b6fd8")), zero = toLab(get("--zero", "#202329")), pos = toLab(get("--pos", "#f2a33a"));
    const mix = (a, b, t) => fromLab(a.map((v, k) => v + (b[k] - v) * t));
    const N = 256, div = [], seq = [];
    for (let k = 0; k < N; k++) {
      const t = (k / (N - 1)) * 2 - 1;                                    // -1 .. 1
      div.push(t < 0 ? mix(zero, neg, Math.pow(-t, 0.8)) : mix(zero, pos, Math.pow(t, 0.8)));
      seq.push(mix(zero, pos, Math.pow(k / (N - 1), 0.7)));
    }
    return (LUT = { div, seq });
  }
  const resetPalette = () => { LUT = null; };

  const signed = op => !["attention", "sampling"].includes(op.stage) && !/^A\d|\.A\d/.test(op.id) && op.id !== "bytes" && op.id !== "tokens";
  const isMask = op => /(^|\.)A\d$/.test(op.id) && op.shape[0] === op.shape[1];
  function scaleOf(op) {
    if (op._scale) return op._scale;
    const a = Array.from(op.data, v => Math.abs(v)).sort((x, y) => x - y), q = a[Math.min(a.length - 1, Math.floor(a.length * 0.99))] || 1;
    // probabilities span many orders of magnitude: they are coloured on a log scale covering 5 decades below the largest
    return (op._scale = { signed: signed(op), s: signed(op) ? q : Math.max(...a) || 1, log: op.id === "probs", masked: isMask(op) });
  }
  // value -> position on the colour scale: -1..1 for signed tensors, 0..1 otherwise
  function unit(op, v) {
    const { signed: sg, s, log } = scaleOf(op);
    if (sg) return Math.max(-1, Math.min(1, v / s));
    if (log) return Math.max(0, Math.min(1, 1 + Math.log10(Math.max(v, 1e-30) / s) / 5));
    return Math.max(0, Math.min(1, v / s));
  }
  function colour(op) {
    const P = palette(), sg = scaleOf(op).signed;
    return v => { const t = unit(op, v); return sg ? P.div[Math.round((t + 1) / 2 * 255)] : P.seq[Math.round(t * 255)]; };
  }
  // 1-D tensors longer than 128 are wrapped into rows (32 wide, or 256 wide for big vocabularies) so they fit a panel
  function grid(op) {
    if (op.shape.length === 2) return { rows: op.shape[0], cols: op.shape[1], wrapped: false };
    const n = op.shape[0];
    if (n <= 128) return { rows: 1, cols: n, wrapped: false };
    const cols = n > 4096 ? 256 : 32;
    return { rows: Math.ceil(n / cols), cols, wrapped: true };
  }
  const name = (tr, v) => (tr.vocab && tr.vocab[v] !== undefined ? tr.vocab[v] : `#${v}`);   // recorded traces only name the top tokens
  function heat(canvas, op) {
    const { rows, cols } = grid(op), c = colour(op), ctx = canvas.getContext("2d"), m = scaleOf(op).masked;
    canvas.width = cols; canvas.height = rows;
    const img = ctx.createImageData(cols, rows);
    for (let k = 0; k < rows * cols; k++) {
      const v = op.data[k], gone = v === undefined || (m && k % cols > Math.floor(k / cols)), rgb = gone ? [0, 0, 0] : c(v);
      img.data.set([rgb[0], rgb[1], rgb[2], gone ? 0 : 255], k * 4);
    }
    ctx.putImageData(img, 0, 0);
    return canvas;
  }

  // ---------------------------------------------------------------------- the panel
  const ICON = {
    close: '<svg class="icon" viewBox="0 0 24 24" aria-hidden="true"><path d="M6 6l12 12M18 6L6 18"/></svg>',
    check: '<svg class="icon" viewBox="0 0 24 24" aria-hidden="true"><path d="M4 12.5l5 5L20 6.5"/></svg>',
    info: '<svg class="icon" viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="9"/><path d="M12 11v6M12 7.5v.01"/></svg>',
  };
  const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
  const show = s => esc(String(s).replace(/ /g, "␣").replace(/\n/g, "↵"));     // make spaces visible: ␣

  function create(tr, o = {}) {
    const el = document.createElement("aside");
    el.className = "ti"; el.setAttribute("aria-label", "Tensor Inspector"); el.dataset.open = "false";
    el.innerHTML = `<header class="ti-head"><h2 class="ti-title" tabindex="-1"></h2><button class="ti-close press" type="button" aria-label="Close the Tensor Inspector">${ICON.close}</button><div class="ti-meta"></div></header><div class="ti-body"></div>`;
    (o.mount || document.body).appendChild(el);
    const $ = s => el.querySelector(s), feeds = {};
    tr.ops.forEach(op => (op.from || []).forEach(f => (feeds[f] ||= []).push(op.id)));
    let opener = null, current = null;
    $(".ti-close").addEventListener("click", () => close());
    el.addEventListener("keydown", e => { if (e.key === "Escape") close(); });

    function close() {
      el.dataset.open = "false"; current = null; o.onClose && o.onClose();
      if (opener && document.contains(opener)) opener.focus({ preventScroll: true });
    }
    // a link to the same tensor worked out number by number on the step-by-step page (lesson model only)
    const STEP = { bytes: "bytes", tokens: "bpe", tok_emb: "tok_emb", pos_emb: "pos_emb", x0: "x0", ln1: "ln1.norm", Q: "q", K: "kv", V: "kv", heads: "mix",
      attn_out: "proj", x_mid: "res1", ln2: "ln2.norm", mlp_pre: "up", mlp_act: "gelu", mlp_out: "down", x_out: "res2", h_final: "final.norm", logits: "logit", probs: "softmax" };
    function stepLink(op) {
      if (o.steps === false || tr.recorded) return "";
      const m = /^L(\d+)\.(.+)$/.exec(op.id), key = m ? m[2] : op.id, l = m ? +m[1] : null;
      let step = /^A\d+$/.test(key) ? "softmax_attn" : STEP[key];
      if (!step) return "";
      if (l !== null && /^(ln[12])\.norm$/.test(step)) step = `L${l}.${step}`;
      const q = new URLSearchParams({ prompt: tr.prompt });
      if (l !== null) q.set("layer", l);
      if (op.head != null) q.set("head", op.head);
      return `<div class="ti-links"><span>Worked out</span><a class="ti-link" href="${(o.stepsHref || "steps.html")}?${q}#s-${step}">See this step number by number</a></div>`;
    }
    function open(id, from) {
      const op = tr.byId[id]; if (!op) return;
      if (from) opener = from;
      current = id; el.dataset.open = "true"; o.onOpen && o.onOpen(id);
      $(".ti-title").textContent = op.label;
      const shape = op.shape.join(" × ");
      $(".ti-meta").innerHTML = `<span class="ti-chip" title="shape">${shape}</span><span>${op.data.length.toLocaleString()} numbers</span><span>${op.dtype || "float32"}</span>`;
      const b = $(".ti-body"), st = T.stats(op.data), { s, signed: sg } = scaleOf(op), g = grid(op);
      const link = ids => ids.map(i => tr.byId[i] ? `<button class="ti-link press" type="button" data-go="${i}">${esc(tr.byId[i].label)}</button>` : "").join("");
      const gap = o.verify && o.verify.perOp[id];
      let check;
      if (op.check) check = `${ICON.check}<span>${esc(op.check)}</span>`;          // a page can state its own re-derivation
      else if (gap !== undefined) check = `${ICON.check}<span>Re-derived from the weights in float64 with separate code: largest difference <span class="num">${gap.toExponential(1)}</span> (float32 rounding).</span>`;
      else if (id === "logits") check = `${ICON.check}<span>Re-derived: largest difference from the engine <span class="num">${tr.check.toExponential(1)}</span>.</span>`;
      else if (id === "probs") check = `${ICON.check}<span>Sums to <span class="num">${Array.from(op.data).reduce((a, v) => a + v, 0).toFixed(6)}</span>.</span>`;
      else if (tr.recorded) check = `${ICON.info}<span>Recorded by the Python engine (<code>open_model.py</code>) and stored as float16, so about three significant digits. The step-by-step page checks the full-precision numbers.</span>`;
      else if (id === "tok_emb" || id === "pos_emb") check = `${ICON.info}<span>A lookup, not a calculation: rows copied straight out of the table.</span>`;
      else check = `${ICON.info}<span>Input data, nothing to re-derive.</span>`;

      let vis;
      if (id === "bytes" || id === "tokens") {
        const labels = op.cols, vals = Array.from(op.data);
        vis = `<ol class="ti-top" style="grid-template-columns:repeat(auto-fill,minmax(4.6em,1fr));display:grid">${vals.map((v, k) => `<li style="display:block;border:1px solid var(--line);border-radius:6px;padding:4px 6px"><div class="tok">${show(labels[k])}</div><div class="p" style="text-align:left">${v}</div></li>`).join("")}</ol>`;
      } else {
        const many = g.rows > 48;                          // too many rows to label: the readout names them instead
        const rowLabels = many ? Array.from({ length: g.rows }, () => "") : g.wrapped ? Array.from({ length: g.rows }, (_, r) => `${r * g.cols}–${Math.min(op.data.length, r * g.cols + g.cols) - 1}`) : (op.rows || []);
        const rowH = g.rows === 1 ? 26 : many ? Math.max(1, Math.min(4, Math.floor(420 / g.rows))) : Math.max(9, Math.min(22, Math.floor(300 / g.rows)));
        vis = `<div class="ti-map"><div class="ti-rows" style="grid-template-rows:repeat(${g.rows},${rowH}px)">${rowLabels.map(r => `<span>${show(r)}</span>`).join("")}</div>
          <div style="position:relative"><canvas class="ti-canvas${scaleOf(op).masked ? " masked" : ""}" tabindex="0" role="img" style="height:${g.rows * rowH}px" aria-label="${esc(op.label)}: ${g.rows} rows by ${g.cols} columns, values from ${T.fmt(st.min)} to ${T.fmt(st.max)}. Use the arrow keys to read single values."></canvas>
          <div class="ti-cursor" aria-hidden="true" style="position:absolute;pointer-events:none;outline:2px solid var(--ink);outline-offset:0;border-radius:1px;display:none"></div></div></div>
          <div class="ti-readout" aria-live="polite">Point at a cell, or focus the map and use the arrow keys.</div>
          <div class="ti-scale"><span>${sg ? T.fmt(-s, 2) : scaleOf(op).log ? (s * 1e-5).toExponential(0) : "0"}</span><canvas width="128" height="1"></canvas><span>${T.fmt(s, 2)}</span></div>${sg ? `<p class="ti-note" style="font-size:12px">Colours saturate at \u00b1${T.fmt(s, 2)} (99th percentile of |value|); hover for exact numbers.</p>` : scaleOf(op).log ? `<p class="ti-note" style="font-size:12px">Log scale: each fifth of the bar is ten times less likely, so the long tail of tiny probabilities stays visible.</p>` : ""}`;
        if (op.stage === "sampling" || id === "logits") {
          const ord = Array.from(op.data.keys()).sort((a, c) => op.data[c] - op.data[a]).slice(0, 8), top = op.data[ord[0]];
          vis = `<ol class="ti-top" aria-label="Top 8">${ord.map(v => `<li><span class="tok">${show(name(tr, v))}</span><span class="bar" style="transform:scaleX(${id === "probs" ? op.data[v] : Math.max(0.02, (op.data[v] - st.min) / (top - st.min))})"></span><span class="p">${id === "probs" ? (op.data[v] * 100).toFixed(1) + "%" : T.fmt(op.data[v], 2)}</span></li>`).join("")}</ol>` + vis;
        }
      }
      const tableCols = Math.min(g.cols, 12);
      const table = id === "bytes" || id === "tokens" ? "" : `<details><summary>Show the numbers as a table${g.cols > tableCols ? ` (first ${tableCols} of ${g.cols} columns)` : ""}</summary><div class="ti-table-wrap"><table><thead><tr><th></th>${Array.from({ length: tableCols }, (_, c) => `<th>${c}</th>`).join("")}</tr></thead><tbody>${Array.from({ length: Math.min(g.rows, 64) }, (_, r) => `<tr><th>${show(g.wrapped ? r * g.cols : (op.rows || [])[r] ?? r)}</th>${Array.from({ length: tableCols }, (_, c) => { const v = op.data[r * g.cols + c]; return `<td>${v === undefined ? "" : T.fmt(v)}</td>`; }).join("")}</tr>`).join("")}</tbody></table></div></details>`;

      b.innerHTML = `<div class="ti-eq" tabindex="0" role="group" aria-label="Equation"></div>
        ${op.from && op.from.length ? `<div class="ti-links"><span>Made from</span>${link(op.from)}</div>` : ""}
        ${vis}
        <dl class="ti-stats">${[["min", st.min], ["max", st.max], ["mean", st.mean], ["std", st.std], ["n", st.n]].map(([k, v]) => `<div><dt>${k}</dt><dd>${k === "n" ? v : T.fmt(v)}</dd></div>`).join("")}</dl>
        <p class="ti-note">${esc(op.note || "")}</p>
        <div class="ti-check">${check}</div>
        ${feeds[id] ? `<div class="ti-links"><span>Feeds into</span>${link(feeds[id])}</div>` : ""}
        ${stepLink(op)}
        ${table}`;
      if (root.katex) root.katex.render(op.eq, b.querySelector(".ti-eq"), { displayMode: true, throwOnError: false, strict: "ignore" });
      else b.querySelector(".ti-eq").textContent = op.eq;
      b.querySelectorAll("[data-go]").forEach(x => x.addEventListener("click", () => { open(x.dataset.go); o.onNavigate && o.onNavigate(x.dataset.go); }));
      const cv = b.querySelector(".ti-canvas");
      if (cv) wireMap(cv, op, g, b);
      const sc = b.querySelector(".ti-scale canvas");
      if (sc) { const P = palette(), arr = sg ? P.div : P.seq, ctx = sc.getContext("2d"); for (let k = 0; k < 128; k++) { const c = arr[Math.round(k / 127 * 255)]; ctx.fillStyle = `rgb(${c})`; ctx.fillRect(k, 0, 1, 1); } }
      b.scrollTop = 0;
      if (from) $(".ti-title").focus({ preventScroll: true });
    }
    function wireMap(cv, op, g, b) {
      heat(cv, op);
      const cur = b.querySelector(".ti-cursor"), out = b.querySelector(".ti-readout");
      let r = 0, c = 0;
      const put = (rr, cc) => {
        r = Math.max(0, Math.min(g.rows - 1, rr)); c = Math.max(0, Math.min(g.cols - 1, cc));
        const k = r * g.cols + c, v = op.data[k]; if (v === undefined) return;
        const w = cv.clientWidth / g.cols, h = cv.clientHeight / g.rows;
        Object.assign(cur.style, { display: "block", left: c * w + "px", top: r * h + "px", width: Math.max(2, w) + "px", height: Math.max(2, h) + "px" });
        let where;
        if (op.cell) where = esc(op.cell(r, c));                       // a page can name its own cells
        else if (g.wrapped) where = `index ${k}${op.data.length === tr.V ? ` (token ${show(name(tr, k))})` : ""}`;
        else if (op.cols && op.shape.length === 2 && op.shape[1] === tr.T) where = c > r ? `${show(op.rows[r])} (i=${r}) cannot see ${show(op.cols[c])} (j=${c}): masked, it is in the future` : `${show(op.rows[r])} (i=${r}) attends to ${show(op.cols[c])} (j=${c})`;
        else if (op.shape.length === 2) where = `row ${show(op.rows[r])} (t=${r}), feature ${c}`;
        else where = `feature ${c}`;
        out.innerHTML = `${where}<br>value <b>${T.fmt(v, 5)}</b>`;
      };
      const pick = e => { const bb = cv.getBoundingClientRect(); put(Math.floor((e.clientY - bb.top) / bb.height * g.rows), Math.floor((e.clientX - bb.left) / bb.width * g.cols)); };
      cv.addEventListener("pointermove", pick); cv.addEventListener("pointerdown", pick);
      cv.addEventListener("keydown", e => {
        const d = { ArrowUp: [-1, 0], ArrowDown: [1, 0], ArrowLeft: [0, -1], ArrowRight: [0, 1] }[e.key];
        if (d) { e.preventDefault(); put(r + d[0], c + d[1] * (e.shiftKey ? 8 : 1)); }
      });
      cv.addEventListener("focus", () => put(r, c));
    }
    return { open, close, el, get current() { return current; } };
  }
  root.Inspector = { create, heat, colour, unit, scaleOf, grid, palette, resetPalette, show, esc, ICON };
})(window);
