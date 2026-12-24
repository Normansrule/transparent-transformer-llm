/* Shared pieces for the two "every step" lessons (net-steps.html, lm-steps.html): number formatting, TeX for a
   dot product written out with its real numbers, a heat-map matrix you can click or walk with the arrow keys, and the
   step walker (Back, Next, Play, a list of every step). window.MUI. */
(function (root) {
  "use strict";
  const doc = document;
  const css = k => getComputedStyle(doc.documentElement).getPropertyValue(k).trim();
  const reduce = () => matchMedia("(prefers-reduced-motion: reduce)").matches;
  const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
  function rgb(c) {
    if (c.startsWith("#")) { const h = c.length === 4 ? c.slice(1).split("").map(x => x + x).join("") : c.slice(1); return [0, 2, 4].map(i => parseInt(h.slice(i, i + 2), 16)); }
    const m = c.match(/[\d.]+/g); return m ? m.slice(0, 3).map(Number) : [128, 128, 128];
  }
  const mix = (a, b, t) => { const A = rgb(a), B = rgb(b); return `rgb(${A.map((x, i) => Math.round(x + (B[i] - x) * t)).join(",")})`; };
  // numbers: a real minus sign, and no "-0.000"
  const f = (v, d = 3) => {
    if (v === -Infinity) return "−∞"; if (v === Infinity) return "∞";
    const s = Math.abs(v) >= 1e4 ? v.toExponential(2) : v.toFixed(d);
    return /^-0\.?0*$/.test(s) ? s.slice(1) : s.replace("-", "−");
  };
  const tf = (v, d = 3) => { const s = f(v, d).replace("−", "-").replace("∞", "\\infty"); return v < 0 ? `(${s})` : s; };    // for TeX, negatives in brackets
  const tn = (v, d = 3) => f(v, d).replace("−", "-").replace("∞", "\\infty");
  const K = (t, el, display) => (root.katex ? root.katex.render(t, el, { throwOnError: false, strict: "ignore", displayMode: !!display }) : (el.textContent = t));
  function texAll(box) { box.querySelectorAll("[data-tex]").forEach(el => K(el.dataset.tex, el, el.dataset.display === "1")); scrollMark(box); }
  // an equation wider than its box scrolls sideways, so it must be reachable by keyboard (WCAG 2.1.1)
  function scrollMark(box) {
    const mark = () => box.querySelectorAll(".mx-tex").forEach(t => {
      if (t.scrollWidth > t.clientWidth + 1) { t.tabIndex = 0; t.setAttribute("role", "group"); t.setAttribute("aria-label", "Equation; scroll sideways to read it all"); }
      else { t.removeAttribute("tabindex"); t.removeAttribute("role"); t.removeAttribute("aria-label"); }
    });
    mark(); requestAnimationFrame(mark);
  }
  const tex = (t, display = true) => `<div class="mx-tex"><span data-tex="${esc(t)}" data-display="${display ? 1 : 0}"></span></div>`;

  /* a · b (+ bias) = out, every product written out. names: optional TeX names for the a terms. */
  function dotTex(a, b, o = {}) {
    const d = o.d ?? 3, terms = a.map((v, i) => `${tf(v, d)} \\times ${tf(b[i], d)}`);
    let s = terms.join(" + ");
    if (o.bias !== undefined) s += ` + ${tf(o.bias, d)}`;
    if (o.scale) s = `\\big(${s}\\big) / ${o.scale}`;
    const out = tn(o.out ?? a.reduce((t, v, i) => t + v * b[i], o.bias || 0), d);
    // o.per: at most that many terms on a line, the result on a line of its own (for narrow pages)
    if (o.per && !o.scale) {
      const parts = terms.concat(o.bias !== undefined ? [tf(o.bias, d)] : []), lines = [];
      for (let i = 0; i < parts.length; i += o.per) lines.push(parts.slice(i, i + o.per).join(" + "));
      return `\\begin{aligned}${o.lhs || ""} &= ${lines.join(" \\\\ &\\quad + ")} \\\\ &= ${out}\\end{aligned}`;
    }
    return (o.lhs ? o.lhs + " = " : "") + s + ` = ${out}`;
  }

  /* A matrix as a heat map: blue below zero, pink above (the page's --neg and --pos), paper at zero. Click a cell or
     use the arrow keys; o.onPick(r, c) hears about it. The selected row's numbers are printed underneath. */
  function matrix(box, M, o = {}) {
    const R = M.length, Cn = M[0].length, id = o.id || "m" + Math.random().toString(36).slice(2, 8);
    let sel = o.sel ? o.sel.slice() : [Math.min(R - 1, o.row ?? 0), 0];
    const fig = doc.createElement("figure"); fig.className = "mx";
    const shape = `${R} × ${Cn}`;
    fig.innerHTML = `<figcaption><span class="mx-n">${o.title || ""}</span><span class="mx-s">${o.shapeText || shape}</span></figcaption>
      <div class="mx-wrap"><canvas tabindex="0" role="img" aria-describedby="${id}-r"></canvas></div><p class="mx-r" id="${id}-r" aria-live="polite"></p>`;
    box.appendChild(fig);
    const cv = fig.querySelector("canvas"), out = fig.querySelector(".mx-r");
    cv.setAttribute("aria-label", `${o.title ? o.title.replace(/<[^>]+>/g, "") + ": " : ""}matrix of ${R} rows and ${Cn} columns. Arrow keys move the selected cell${o.why ? "; Enter traces where it came from" : ""}.`);
    let finite = M.flat().filter(Number.isFinite), scale = o.scale || Math.max(1e-12, ...finite.map(Math.abs));
    // p < 1 while the map sweeps in (motion.js): cells fade from paper to their colour along the diagonal
    function draw(p = 1) {
      const W = Math.max(60, fig.clientWidth - 2), cw = Math.max(3, Math.min(o.max || 26, Math.floor(W / Cn), R > 12 ? 26 : 40)), ch = Math.max(3, Math.min(o.max || 26, o.ch || Math.min(cw, R > 12 ? 12 : 22)));
      const r = devicePixelRatio || 1;
      cv.width = Cn * cw * r; cv.height = R * ch * r; cv.style.width = Cn * cw + "px"; cv.style.height = R * ch + "px";
      const g = cv.getContext("2d"); g.setTransform(r, 0, 0, r, 0, 0);
      const neg = css("--neg"), pos = css("--pos"), zero = css("--zero"), bg = css("--surface-2"), ink = css("--ink");
      for (let i = 0; i < R; i++) for (let j = 0; j < Cn; j++) {
        const v = M[i][j];
        const c = !Number.isFinite(v) ? bg : mix(zero, v < 0 ? neg : pos, Math.min(1, Math.sqrt(Math.abs(v) / scale)));
        g.fillStyle = p >= 1 ? c : mix(bg, c, Math.max(0, Math.min(1, (p * 1.4 - (i / R + j / Cn) / 2) / 0.4)));
        g.fillRect(j * cw, i * ch, cw, ch);
        if (!Number.isFinite(v) && cw > 6) { g.strokeStyle = css("--line"); g.beginPath(); g.moveTo(j * cw + 2, i * ch + ch - 2); g.lineTo(j * cw + cw - 2, i * ch + 2); g.stroke(); }
      }
      if (o.rowMark !== false) { g.strokeStyle = ink; g.lineWidth = 1; g.globalAlpha = 0.55; g.strokeRect(0.5, sel[0] * ch + 0.5, Cn * cw - 1, ch - 1); g.globalAlpha = 1; }
      g.lineWidth = 2; g.strokeStyle = ink; g.strokeRect(sel[1] * cw + 1, sel[0] * ch + 1, cw - 2, ch - 2);
      fig._cw = cw; fig._ch = ch;
      const lab = o.rowLabels ? `${o.rowLabels[sel[0]]}` : `row ${sel[0] + 1}`, cl = o.colLabels ? o.colLabels[sel[1]] : `column ${sel[1] + 1}`;
      const row = M[sel[0]], show = o.rowNums === false ? "" : `<span class="mx-row">${row.map((v, j) => `<b${j === sel[1] ? ' class="on"' : ""}>${f(v, o.d ?? 3)}</b>`).join("")}</span>`;
      out.innerHTML = `<span class="mx-at">${esc(lab)} · ${esc(cl)} = <b>${f(M[sel[0]][sel[1]], o.d ?? 3)}</b>${o.why ? ` <button type="button" class="mx-why">Trace it back</button>` : ""}</span>${show}`;
    }
    function pick(r, c, tell = true) { sel = [Math.max(0, Math.min(R - 1, r)), Math.max(0, Math.min(Cn - 1, c))]; draw(); if (tell && o.onPick) o.onPick(sel[0], sel[1]); }
    cv.addEventListener("click", e => { const b = cv.getBoundingClientRect(); pick(Math.floor((e.clientY - b.top) / fig._ch), Math.floor((e.clientX - b.left) / fig._cw)); });
    // "Trace it back" (why.js): where the selected number came from, every input and every step
    if (o.why) out.addEventListener("click", e => { const b = e.target.closest(".mx-why"); if (b && root.WHY) root.WHY.open(o.why(sel[0], sel[1]), b); });
    cv.addEventListener("keydown", e => {
      if (e.key === "Enter" && o.why && root.WHY) { e.preventDefault(); root.WHY.open(o.why(sel[0], sel[1]), cv); return; }
      const k = { ArrowUp: [-1, 0], ArrowDown: [1, 0], ArrowLeft: [0, -1], ArrowRight: [0, 1] }[e.key];
      if (k) { e.preventDefault(); pick(sel[0] + k[0], sel[1] + k[1]); }
    });
    if (o.sweep && root.MO) root.MO.tween(draw, { duration: 560 + 6 * Math.min(60, R + Cn), delay: o.sweepDelay || 0 }); else draw();
    return { fig, draw, pick, get sel() { return sel; } };
  }

  // a short vector as numbered chips; hi = index to ring
  const chips = (v, o = {}) => `<span class="mx-chips">${v.map((x, i) => `<span class="mx-chip${i === o.hi ? " on" : ""}"${o.labels ? ` title="${esc(o.labels[i])}"` : ""}>${o.labels ? `<small>${esc(o.labels[i])}</small>` : ""}${typeof x === "number" ? f(x, o.d ?? 3) : esc(x)}</span>`).join("")}</span>`;

  /* The step walker. steps: [{group, title}], show(k) draws step k. Back/Next/Play, a select listing every step,
     and the arrow keys when focus is on the walker's buttons. */
  function walker(box, steps, show, o = {}) {
    box.innerHTML = `<div class="wk-bar">
        <button type="button" class="btn press wk-prev" aria-label="Previous step">← Back</button>
        <button type="button" class="btn primary press wk-next" aria-label="Next step">Next →</button>
        <button type="button" class="btn press wk-play">Play all</button>
        <label class="wk-pick"><span class="sr-only">Go to step</span><select>${steps.map((s, i) => `<option value="${i}">${i + 1}. ${esc(s.group ? s.group + " · " : "")}${esc(s.title)}</option>`).join("")}</select></label>
        <span class="wk-n" aria-live="polite"></span>
      </div>
      <ol class="wk-dots" aria-hidden="true">${steps.map((s, i) => `<li data-g="${esc(s.kind || "")}" title="${esc(s.title)}"></li>`).join("")}</ol>`;
    let k = 0, timer = null;
    const sel = box.querySelector("select"), n = box.querySelector(".wk-n"), dots = Array.from(box.querySelectorAll(".wk-dots li")), play = box.querySelector(".wk-play");
    function go(i) {
      k = Math.max(0, Math.min(steps.length - 1, i)); sel.value = k;
      n.textContent = `Step ${k + 1} of ${steps.length}`;
      const was = dots.findIndex(d => d.className === "on");
      dots.forEach((d, j) => { d.className = j < k ? "past" : j === k ? "on" : ""; });
      if (root.MO && root.MO.on() && was !== k) root.MO.anime.animate(dots[k], { scaleY: [2.6, 1], ease: root.MO.spring({ bounce: 0.5, duration: 600 }) });
      box.querySelector(".wk-prev").disabled = k === 0; box.querySelector(".wk-next").disabled = k === steps.length - 1;
      show(k);
    }
    const halt = () => { clearInterval(timer); timer = null; play.textContent = "Play all"; };
    box.querySelector(".wk-prev").addEventListener("click", () => { halt(); go(k - 1); });
    box.querySelector(".wk-next").addEventListener("click", () => { halt(); go(k + 1); });
    sel.addEventListener("change", () => { halt(); go(+sel.value); });
    play.addEventListener("click", () => {
      if (timer) { halt(); return; }
      if (reduce()) { go(steps.length - 1); return; }
      if (k >= steps.length - 1) go(0);
      play.textContent = "Stop";
      timer = setInterval(() => { if (k >= steps.length - 1) halt(); else go(k + 1); }, o.ms || 2600);
    });
    go(o.start || 0);
    return { go, get k() { return k; }, halt };
  }

  // one line chart (canvas) with several series: [{v: [...], colour, label, dash}]
  function chart(cv, series, o = {}) {
    const r = devicePixelRatio || 1, W = cv.clientWidth || 600, H = o.h || 220;
    cv.width = W * r; cv.height = H * r; cv.style.height = H + "px";
    const g = cv.getContext("2d"); g.setTransform(r, 0, 0, r, 0, 0); g.clearRect(0, 0, W, H);
    const L = 46, B = 26, top = 10, all = series.flatMap(s => s.v), hi = o.max ?? Math.max(...all), lo = o.min ?? 0, n = Math.max(...series.map(s => s.n || s.v.length)) - 1;
    const X = i => L + (W - L - 10) * (n ? i / n : 0), Y = v => top + (H - top - B) * (1 - (v - lo) / (hi - lo || 1));
    g.strokeStyle = css("--line"); g.fillStyle = css("--ink-2"); g.font = "11px " + (css("--mono") || "monospace"); g.lineWidth = 1;
    for (let t = 0; t <= 4; t++) { const v = lo + (hi - lo) * t / 4, y = Y(v); g.beginPath(); g.moveTo(L, y); g.lineTo(W - 10, y); g.stroke(); g.fillText(v.toFixed(2), 4, y + 4); }
    if (o.xlabel) g.fillText(o.xlabel, L, H - 6);
    for (const s of series) {
      g.strokeStyle = s.colour; g.lineWidth = s.w || 2; g.setLineDash(s.dash || []); g.beginPath();
      const step = s.n ? (s.n - 1) / Math.max(1, s.v.length - 1) : 1;
      const vv = o.p == null || o.p >= 1 ? s.v : s.v.slice(0, Math.max(1, Math.ceil(o.p * s.v.length)));    // o.p: drawn so far (motion)
      vv.forEach((v, i) => (i ? g.lineTo(X(i * step), Y(v)) : g.moveTo(X(0), Y(v)))); g.stroke(); g.setLineDash([]);
      if (s.dots) { g.fillStyle = s.colour; vv.forEach((v, i) => { g.beginPath(); g.arc(X(i * step), Y(v), 2.5, 0, 7); g.fill(); }); }
    }
  }

  root.MUI = { css, mix, rgb, f, tf, tn, K, tex, texAll, dotTex, matrix, chips, walker, chart, esc, reduce };
})(window);
