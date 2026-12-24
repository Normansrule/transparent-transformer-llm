/*
 * gates-view.js - the logic-gates lesson: the network wall, the XOR close-up, the training replay and the trainer.
 *
 * Every picture is drawn from window.GATES (real weights trained by transparent_transformer/logic_gates.py) or from
 * weights trained here by gates.js, which reproduces Python's run to about 1e-13. Wires are coloured by the sign of
 * their weight (warm = positive, cool = negative, from the page's data colours, mixed in OKLab by the Inspector's
 * palette) and get brighter with the signal they carry for the current input, h_a * w. Nodes are coloured by their
 * activation. Changing an input sends a wave through the layers (one layer every 200 ms); with reduced motion the
 * new values appear at once.
 */
(function () {
  "use strict";
  const G = window.Gates, D = window.GATES, TT = window.TT, I = window.Inspector;
  const $ = (s, r = document) => r.querySelector(s), $$ = (s, r = document) => Array.from(r.querySelectorAll(s));
  const NETS = Object.fromEntries(D.networks.map(n => [n.key, n]));
  const LAYER_MS = 200;
  const dpr = () => Math.min(2, window.devicePixelRatio || 1);
  const rgb = (c, a = 1) => `rgba(${c[0]},${c[1]},${c[2]},${a})`;
  let PAL = null;
  const pal = () => (PAL ||= Object.assign(I.palette(), { ink: hex(TT.token("--ink")), ink2: hex(TT.token("--ink-2")), line: hex(TT.token("--line-strong")), bg: hex(TT.token("--surface")), acc: hex(TT.token("--accent")), dark: document.documentElement.dataset.theme === "dark" }));
  TT.onTheme.push(() => { PAL = null; });               // runs before the repaints below: they read fresh colours
  function hex(h) { const n = parseInt(h.replace("#", ""), 16); return [n >> 16 & 255, n >> 8 & 255, n & 255]; }
  const seq = t => pal().seq[Math.max(0, Math.min(255, Math.round(t * 255)))];
  const div = t => pal().div[Math.max(0, Math.min(255, Math.round((t + 1) / 2 * 255)))];
  const ease = t => 1 - Math.pow(1 - Math.max(0, Math.min(1, t)), 3);
  const short = s => ({ "carry in": "c", "carry out": "c", carry: "c", sum: "s" })[s] || s;
  const fmt = (v, d = 3) => (Math.abs(v) < 0.5 * 10 ** -d ? 0 : v).toFixed(d);

  // the traces the Inspector reads, one per set of weights (built when first opened)
  const traces = new WeakMap();
  function traceOf(net, params) {
    if (!traces.has(params)) traces.set(params, G.trace(net, params, params === net.params ? net.activations : null));
    return traces.get(params);
  }

  // ------------------------------------------------------------------ one network, drawn on a canvas
  class NetView {
    constructor(canvas, net, o = {}) {
      this.cv = canvas; this.net = net; this.o = o; this.params = o.params || net.params;
      this.x = net.X[o.row || 0].slice(); this.hs = this.acts(this.x); this.prev = this.hs; this.t0 = -1e9; this.hover = null;
      new ResizeObserver(() => this.layout()).observe(canvas);
      canvas.addEventListener("pointermove", e => this.point(e));
      canvas.addEventListener("pointerleave", () => { this.hover = null; this.tip(); this.draw(); });
      canvas.addEventListener("click", e => this.click(e));
      this.layout();
    }
    acts(x) { return G.forward(this.params, [x]).map(h => h[0]); }
    setParams(p) { this.params = p; this.prev = this.hs = this.acts(this.x); this.scale(); this.draw(); }
    set(x, animate = true) {
      this.prev = this.hs; this.x = x.slice(); this.hs = this.acts(this.x);
      this.t0 = animate && !TT.reduced() ? performance.now() : -1e9;
      this.loop();
    }
    loop() { const go = () => { const more = this.draw(); if (more) requestAnimationFrame(go); }; requestAnimationFrame(go); }
    scale() { this.maxW = Math.max(1e-9, ...this.params.flatMap(([W]) => W.flat().map(Math.abs))); }
    layout() {
      const c = this.cv, w = c.clientWidth, h = c.clientHeight; if (!w || !h) return;
      c.width = Math.round(w * dpr()); c.height = Math.round(h * dpr());
      const sizes = this.net.sizes, L = sizes.length - 1, padL = this.o.padL ?? 34, padR = this.o.padR ?? (this.net.outputs.length > 1 ? 80 : 64), padY = 16;
      const colX = l => padL + (w - padL - padR) * (L ? l / L : 0.5);
      const most = Math.max(...sizes), gapY = (h - 2 * padY) / Math.max(1, most);
      this.r = Math.max(7.5, Math.min(14, gapY * 0.32, (w - padL - padR) / (L || 1) * 0.26));
      this.nodes = sizes.map((n, l) => Array.from({ length: n }, (_, j) => ({ l, j, x: colX(l), y: h / 2 + (j - (n - 1) / 2) * Math.min(gapY, (h - 2 * padY) / Math.max(1, n - 1 || 1)) })));
      this.w = w; this.h = h; this.scale(); this.draw();
    }
    // the value a node shows at this moment of the wave: new once the wave has reached its layer
    shown(now) {
      const t = (now - this.t0) / LAYER_MS;
      return { t, hs: this.hs.map((h, l) => (t >= l ? h : this.prev[l])) };
    }
    draw() {
      if (!this.nodes) return false;
      const ctx = this.cv.getContext("2d"), P = pal(), now = performance.now(), { t, hs } = this.shown(now), L = this.net.sizes.length - 1;
      ctx.setTransform(dpr(), 0, 0, dpr(), 0, 0); ctx.clearRect(0, 0, this.w, this.h);
      ctx.lineCap = "round";
      for (let l = 1; l <= L; l++) {
        const [W] = this.params[l - 1], src = this.nodes[l - 1], dst = this.nodes[l], f = ease(t - (l - 1));
        let maxS = 1e-9;
        for (let a = 0; a < src.length; a++) for (let c = 0; c < dst.length; c++) maxS = Math.max(maxS, Math.abs(hs[l - 1][a] * W[a][c]));
        for (let a = 0; a < src.length; a++) for (let c = 0; c < dst.length; c++) {
          const w = W[a][c], m = Math.abs(w) / this.maxW, s = Math.abs(hs[l - 1][a] * w) / maxS, col = div(w / this.maxW), A = src[a], B = dst[c];
          ctx.strokeStyle = rgb(col, 0.12 + 0.3 * m); ctx.lineWidth = 0.6 + 2.4 * m;
          ctx.beginPath(); ctx.moveTo(A.x, A.y); ctx.lineTo(B.x, B.y); ctx.stroke();
          if (s > 0.02 && f > 0) {                                       // the signal this wire carries now
            const ex = A.x + (B.x - A.x) * f, ey = A.y + (B.y - A.y) * f;
            ctx.strokeStyle = rgb(col, Math.min(1, 0.2 + 0.85 * s)); ctx.lineWidth = 1 + 3.2 * m * s;
            ctx.beginPath(); ctx.moveTo(A.x, A.y); ctx.lineTo(ex, ey); ctx.stroke();
            if (f < 1) { ctx.fillStyle = rgb(P.ink, 0.9 * s); ctx.beginPath(); ctx.arc(ex, ey, 1.6 + 1.6 * s, 0, 7); ctx.fill(); }
          }
        }
      }
      const r = this.r;
      ctx.font = `500 ${Math.max(10, Math.min(13, r * 0.95))}px "Plex Mono", ui-monospace, monospace`; ctx.textBaseline = "middle";
      this.nodes.forEach((col, l) => col.forEach(n => {
        const v = hs[l][n.j], c = seq(v), hov = this.hover && this.hover.l === l && this.hover.j === n.j;
        if (P.dark && v > 0.5) { ctx.shadowColor = rgb(c, 0.9); ctx.shadowBlur = 14 * v; }
        ctx.fillStyle = rgb(c); ctx.beginPath(); ctx.arc(n.x, n.y, r, 0, 7); ctx.fill();
        ctx.shadowBlur = 0;
        ctx.lineWidth = hov ? 2.5 : 1.2; ctx.strokeStyle = rgb(hov ? P.ink : P.line, hov ? 1 : 0.9); ctx.stroke();
        if (l === 0) {                                                     // input bits inside their node, names to the left
          ctx.fillStyle = rgb(v > 0.5 ? P.bg : P.ink); ctx.textAlign = "center"; ctx.fillText(String(v), n.x, n.y + 0.5);
          ctx.fillStyle = rgb(P.ink2); ctx.textAlign = "right"; ctx.fillText(short(this.net.inputs[n.j]), n.x - r - 5, n.y + 0.5);
        } else if (l === L) {                                              // outputs printed beside theirs
          const name = this.net.outputs.length > 1 ? short(this.net.outputs[n.j]) + " " : "";
          ctx.fillStyle = rgb(P.ink); ctx.textAlign = "left"; ctx.fillText(name + fmt(v), n.x + r + 6, n.y + 0.5);
        }
      }));
      return t < L + 0.05;
    }
    nodeAt(e) {
      const b = this.cv.getBoundingClientRect(), x = e.clientX - b.left, y = e.clientY - b.top;
      let best = null, bd = (this.r + 6) ** 2;
      this.nodes.flat().forEach(n => { const d = (n.x - x) ** 2 + (n.y - y) ** 2; if (d < bd) { bd = d; best = n; } });
      return best;
    }
    point(e) {
      const n = this.nodeAt(e);
      if ((n && n.l) !== (this.hover && this.hover.l) || (n && n.j) !== (this.hover && this.hover.j)) { this.hover = n; this.draw(); }
      this.cv.style.cursor = n ? "pointer" : "default";
      this.tip(n, e);
    }
    unitName(l, j) { const net = this.net, L = net.sizes.length - 1; return l === 0 ? net.inputs[j] : l === L ? net.outputs[j] : `hidden ${l}.${j + 1}`; }
    tip(n, e) {
      const tip = NetView.tipEl ||= Object.assign(document.body.appendChild(document.createElement("div")), { className: "gw-tip", hidden: true });
      if (!n) { tip.hidden = true; return; }
      const v = this.hs[n.l][n.j], g = this.net.unit_gates && n.l ? this.net.unit_gates[n.l - 1][n.j] : null;
      tip.innerHTML = `<b>${this.unitName(n.l, n.j)}</b> = <span class="num">${n.l ? v.toFixed(5) : v}</span>${g ? `<span>on its own it computes ${g}</span>` : ""}<span>${n.l === 0 ? "click to flip this bit" : "click to open the layer in the Tensor Inspector"}</span>`;
      tip.hidden = false;
      tip.style.left = Math.min(innerWidth - 260, e.clientX + 14) + "px"; tip.style.top = (e.clientY + 14 + scrollY) + "px";
    }
    click(e) {
      const n = this.nodeAt(e); if (!n) return;
      if (n.l === 0 && this.o.onFlip) { this.o.onFlip(n.j); return; }
      TT.inspect(traceOf(this.net, this.params), `h${n.l}`, this.cv);
    }
  }

  // the decision map of a 2-input network: its output over the unit square, with the four truth-table corners
  function drawMap(cv, params, net, x, res = 48) {
    const w = cv.clientWidth, h = cv.clientHeight; if (!w) return;
    cv.width = Math.round(w * dpr()); cv.height = Math.round(h * dpr());
    const ctx = cv.getContext("2d"), P = pal(), grid = G.boundary(params, res), off = document.createElement("canvas");
    off.width = res; off.height = res;
    const o = off.getContext("2d"), img = o.createImageData(res, res);
    for (let r = 0; r < res; r++) for (let c = 0; c < res; c++) { const col = seq(grid[res - 1 - r][c]); img.data.set([...col, 255], (r * res + c) * 4); }  // b grows upward
    o.putImageData(img, 0, 0);
    ctx.setTransform(dpr(), 0, 0, dpr(), 0, 0); ctx.imageSmoothingEnabled = true; ctx.drawImage(off, 0, 0, w, h);
    const pad = Math.max(5, w * 0.1);
    net.X.forEach((row, i) => {
      const px = pad + row[0] * (w - 2 * pad), py = h - pad - row[1] * (h - 2 * pad), on = net.Y[i][0] > 0.5, cur = x && row[0] === x[0] && row[1] === x[1];
      ctx.beginPath(); ctx.arc(px, py, cur ? 5 : 3.6, 0, 7);
      ctx.fillStyle = rgb(on ? P.ink : P.bg); ctx.fill(); ctx.lineWidth = cur ? 2.2 : 1.4; ctx.strokeStyle = rgb(on ? P.bg : P.ink); ctx.stroke();
    });
  }
  const value = (bits, from, to) => bits.slice(from, to).reduce((s, b) => s * 2 + b, 0);
  function readout(net, x, yhat) {
    const bits = yhat.map(v => (v > 0.5 ? 1 : 0)), i = net.X.findIndex(r => r.every((v, k) => v === x[k])), ok = bits.every((b, j) => b === net.Y[i][j]);
    let say;
    if (net.key === "add2") say = `${value(x, 0, 2)} + ${value(x, 2, 4)} = ${value(bits, 0, 3)}`;
    else if (net.key === "half" || net.key === "full") say = `${x.join(" + ")} = ${value(bits, 0, 2)}`;
    else say = `${net.outputs[0]} = ${bits[0]}`;
    return { say, ok, bits };
  }

  // ------------------------------------------------------------------ the wall
  const views = [];
  const shared = { a: 1, b: 0 };
  $$(".gw-card").forEach(card => {
    const net = NETS[card.dataset.net], cv = $("canvas.gw-net", card), map = $("canvas.gw-map", card), out = $(".gw-out", card), chips = $$(".gw-bit", card);
    const v = new NetView(cv, net, { row: 0, onFlip: j => flip(j) });
    const x = net.X[0].slice();
    if (net.inputs.length >= 2 && net.key !== "add2") { x[0] = shared.a; x[1] = shared.b; }
    function show(animate) {
      v.set(x, animate);
      chips.forEach((c, j) => { c.setAttribute("aria-pressed", x[j] === 1); c.querySelector("b").textContent = x[j]; });
      const r = readout(net, x, v.hs.at(-1));
      out.innerHTML = `<span class="num">${r.say}</span> <span class="${r.ok ? "ok" : "bad"}">${r.ok ? "right" : "wrong"}</span>`;
      if (map) drawMap(map, net.params, net, x);
    }
    function flip(j) { x[j] = 1 - x[j]; show(true); }
    chips.forEach((c, j) => c.addEventListener("click", () => flip(j)));
    $(".gw-inspect", card).addEventListener("click", e => TT.inspect(traceOf(net, net.params), `h${net.sizes.length - 1}`, e.currentTarget));
    views.push({ net, x, show, card, v, map });
    show(false);
  });
  function setShared(k, val) {
    shared[k] = val;
    $(`#gw-${k}`).setAttribute("aria-pressed", val === 1); $(`#gw-${k} b`).textContent = val;
    views.forEach(w => { if (w.net.key === "add2") return; w.x[k === "a" ? 0 : 1] = val; w.show(true); });
  }
  ["a", "b"].forEach(k => { const b = $(`#gw-${k}`); if (b) b.addEventListener("click", () => setShared(k, 1 - shared[k])); });
  // play: every card walks through its own truth table, one row every 1.6 s
  let timer = null, tick = 0;
  const play = $("#gw-play");
  if (play) play.addEventListener("click", () => {
    if (timer) { clearInterval(timer); timer = null; play.setAttribute("aria-pressed", "false"); play.querySelector("span").textContent = "Play the truth tables"; return; }
    play.setAttribute("aria-pressed", "true"); play.querySelector("span").textContent = "Pause";
    const step = () => {
      tick++;
      views.forEach(w => { const row = w.net.X[tick % w.net.X.length]; row.forEach((b, k) => { w.x[k] = b; }); w.show(true); });
      const two = NETS.and.X[tick % 4]; shared.a = two[0]; shared.b = two[1];
      ["a", "b"].forEach(k => { $(`#gw-${k}`).setAttribute("aria-pressed", shared[k] === 1); $(`#gw-${k} b`).textContent = shared[k]; });
    };
    step(); timer = setInterval(step, 1600);
  });

  // ------------------------------------------------------------------ XOR up close, and its training replay
  const xorNet = NETS.xor, close = $("#xc-net");
  if (close) {
    const v = new NetView(close, xorNet, { row: 2, padL: 34, padR: 70, onFlip: j => { x[j] = 1 - x[j]; paint(true); } });
    const x = xorNet.X[2].slice(), maps = $$(".xc-unit canvas"), slider = $("#xc-step"), label = $("#xc-step-out");
    let params = xorNet.params;
    // what one unit computes over the square: the network cut off at that unit
    const unitParams = (p, l, j) => p.slice(0, l).map(([W, b], k) => (k === l - 1 ? [W.map(r => [r[j]]), [b[j]]] : [W, b]));
    function paint(animate) {
      v.set(x, animate);
      maps.forEach(m => {                                               // corners filled where this unit itself says 1
        const up = unitParams(params, +m.dataset.l, +m.dataset.j), Y = G.forward(up, xorNet.X).at(-1).map(r => [r[0] > 0.5 ? 1 : 0]);
        drawMap(m, up, { X: xorNet.X, Y }, x);
      });
      $$(".xc-unit").forEach(u => { const l = +u.dataset.l, j = +u.dataset.j; $(".num", u).textContent = v.hs[l][j].toFixed(4); });
      $("#xc-in").textContent = `a = ${x[0]}, b = ${x[1]}`;
    }
    if (slider) {
      const snaps = xorNet.snapshots;
      slider.max = snaps.length - 1; slider.value = snaps.length - 1;
      const at = k => { const s = snaps[k], p = s.params; const { loss } = G.grads(p, xorNet.X, xorNet.Y);
        params = k === snaps.length - 1 ? xorNet.params : p; v.setParams(params); paint(false);
        label.textContent = `step ${s.step.toLocaleString()} of ${xorNet.steps.toLocaleString()} · loss ${loss.toFixed(4)} · ${G.correct(G.forward(p, xorNet.X).at(-1), xorNet.Y)} of 4 rows right`; };
      slider.addEventListener("input", () => at(+slider.value));
      at(snaps.length - 1);
    }
    paint(false);
    TT.onTheme.push(() => paint(false));
  }

  // ------------------------------------------------------------------ the trainer
  const form = $("#tr-form");
  if (form) {
    const pick = $("#tr-net"), lr = $("#tr-lr"), steps = $("#tr-steps"), start = $("#tr-start"), seed = $("#tr-seed"), out = $("#tr-out"), chart = $("#tr-chart"), map = $("#tr-map");
    let view = null, run = null, curve = [], net = null;
    function setup() {
      net = NETS[pick.value]; curve = [];
      lr.value = net.lr; steps.value = net.steps;
      const old = $("#tr-netcv"), fresh = old.cloneNode(); old.replaceWith(fresh);    // a clean canvas for the new network
      view = new NetView(fresh, net, { params: net.init });
      map.hidden = net.inputs.length !== 2;
      if (!map.hidden) drawMap(map, net.init, net, null);
      drawChart(); out.textContent = `${net.name}: ${net.sizes.join(" → ")}, ${net.n_params} weights and biases. Press Train.`;
    }
    function drawChart() {
      const w = chart.clientWidth, h = chart.clientHeight; chart.width = w * dpr(); chart.height = h * dpr();
      const ctx = chart.getContext("2d"), P = pal(); ctx.setTransform(dpr(), 0, 0, dpr(), 0, 0); ctx.clearRect(0, 0, w, h);
      const padL = 54, padB = 22, top = 8, total = +steps.value || 1, lo = -4, hi = 0.5;                // log10 loss from 1e-4 to ~3
      const X = s => padL + (w - padL - 8) * s / total, Y = l => top + (h - top - padB) * (1 - (Math.log10(Math.max(l, 1e-4)) - lo) / (hi - lo));
      ctx.font = '11px "Plex Mono", monospace'; ctx.fillStyle = rgb(P.ink2); ctx.strokeStyle = rgb(P.line, 0.35); ctx.lineWidth = 1;
      [1, 0.1, 0.01, 0.001, 0.0001].forEach(v => { const y = Y(v); ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(w - 8, y); ctx.stroke(); ctx.textAlign = "right"; ctx.fillText(String(v), padL - 6, y + 3); });
      ctx.textAlign = "center"; ctx.fillText("steps", (w + padL) / 2, h - 5);
      const ln2 = Y(Math.LN2); ctx.setLineDash([4, 4]); ctx.strokeStyle = rgb(P.ink2, 0.7); ctx.beginPath(); ctx.moveTo(padL, ln2); ctx.lineTo(w - 8, ln2); ctx.stroke(); ctx.setLineDash([]);
      ctx.textAlign = "left"; ctx.fillText("ln 2: always 0.5", padL + 6, ln2 + 14);
      const py = net && net.loss, draw = (pts, col, wd) => { if (!pts.length) return; ctx.strokeStyle = col; ctx.lineWidth = wd; ctx.beginPath(); pts.forEach(([s, l], i) => (i ? ctx.lineTo(X(s), Y(l)) : ctx.moveTo(X(s), Y(l)))); ctx.stroke(); };
      if (py && +steps.value === net.steps && start.value === "python") draw(py, rgb(P.ink2, 0.45), 4);   // Python's run, underneath
      draw(curve, rgb(P.acc), 2);
    }
    function train() {
      if (run) return;
      const total = Math.max(1, Math.min(50000, Math.round(+steps.value))), rate = +lr.value;
      let p = start.value === "python" ? G.copy(net.init) : G.init(net.sizes, Math.round(+seed.value) || 1);
      let s = 0; curve = [];
      const btn = $("#tr-go"); btn.disabled = true;
      run = () => {
        const t0 = performance.now();
        while (s <= total && performance.now() - t0 < 10) {
          const { loss, g } = G.grads(p, net.X, net.Y);
          if (s % 10 === 0 || s === total) curve.push([s, loss]);
          if (s === total) { s++; break; }
          p = G.step(p, g, rate); s++;
        }
        view.setParams(p); drawChart();
        if (s <= total) { out.textContent = `step ${Math.min(s, total).toLocaleString()} of ${total.toLocaleString()} · loss ${curve.at(-1)[1].toFixed(5)}`; requestAnimationFrame(run); return; }
        run = null; btn.disabled = false;
        if (!map.hidden) drawMap(map, p, net, null);
        const yhat = G.forward(p, net.X).at(-1), right = G.correct(yhat, net.Y), loss = curve.at(-1)[1];
        let msg = `Done: loss ${loss.toFixed(5)} after ${total.toLocaleString()} steps, ${right} of ${net.Y.length} rows right.`;
        if (start.value === "python" && total === net.steps && rate === net.lr) {
          let gap = 0; p.forEach(([W, b], l) => { W.flat().forEach((v, k) => { gap = Math.max(gap, Math.abs(v - net.params[l][0].flat()[k])); }); b.forEach((v, k) => { gap = Math.max(gap, Math.abs(v - net.params[l][1][k])); }); });
          msg += ` Same start, steps and learning rate as Python: largest difference from Python's trained weights ${gap.toExponential(1)}.`;
        } else if (Math.abs(loss - Math.LN2) < 0.01 && right < net.Y.length) msg += " Stuck at ln 2: the network says 0.5 everywhere. Try another seed or a wider hidden layer.";
        out.textContent = msg;
        view.trainedParams = p;
      };
      requestAnimationFrame(run);
    }
    async function sweep() {
      const n = 20, rate = +lr.value, total = Math.round(+steps.value); let ok = 0;
      const btn = $("#tr-sweep"); btn.disabled = true;
      for (let k = 1; k <= n; k++) {
        const r = G.train(G.init(net.sizes, k), net.X, net.Y, total, rate, total);
        ok += G.correct(G.forward(r.params, net.X).at(-1), net.Y) === net.Y.length ? 1 : 0;
        out.textContent = `Seeds 1 to ${k}: ${ok} of ${k} reached every row right.`;
        await new Promise(res => setTimeout(res, 0));
      }
      out.textContent = `${net.name}, ${total.toLocaleString()} steps at learning rate ${rate}: ${ok} of ${n} random starts (browser seeds 1–${n}) got every row right.`;
      btn.disabled = false;
    }
    pick.addEventListener("change", setup);
    start.addEventListener("change", () => { seed.disabled = start.value === "python"; drawChart(); });
    form.addEventListener("submit", e => { e.preventDefault(); train(); });
    $("#tr-sweep").addEventListener("click", sweep);
    $("#tr-inspect").addEventListener("click", e => TT.inspect(traceOf(net, view.params), `W1`, e.currentTarget));
    seed.disabled = true;
    setup();
    TT.onTheme.push(() => { drawChart(); if (!map.hidden) drawMap(map, view.params, net, null); });
  }

  // repaint everything when the theme changes (the colours come from CSS tokens)
  TT.onTheme.push(() => { views.forEach(w => { w.v.draw(); if (w.map) drawMap(w.map, w.net.params, w.net, w.x); }); });
})();
