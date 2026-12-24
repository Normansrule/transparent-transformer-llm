/* Track C, stage 2: the multi-layer perceptron on digits (docs/mlp.js: 784 → 16 → 16 → 10, sigmoid, softmax). A test
   digit's pass through every layer, the first layer's weights as images, the output neuron recomputed, a drawing pad
   centred like the training digits (the same steps as docs/perceptron.html), and neurons switched off. */
(function () {
  "use strict";
  const $ = s => document.querySelector(s), $$ = s => Array.from(document.querySelectorAll(s));
  const TB = window.TB, M = window.MLP, S = M.sizes, sig = a => 1 / (1 + Math.exp(-a));
  const css = k => getComputedStyle(document.documentElement).getPropertyValue(k).trim();
  const pct = (p, d = 1) => (p * 100).toFixed(d) + "%";
  const off = [new Set(), new Set()];
  function fwd(x) {
    const acts = [x], zs = []; let a = x;
    for (let l = 0; l < 3; l++) {
      const n = S[l + 1], z = new Array(n);
      for (let j = 0; j < n; j++) { let s = M.b[l][j]; for (let i = 0; i < a.length; i++) s += a[i] * M.W[l][i][j]; z[j] = s; }
      zs.push(z); a = l < 2 ? z.map((v, j) => (off[l].has(j) ? 0 : sig(v))) : z; acts.push(a);
    }
    const m = Math.max(...a), e = a.map(v => Math.exp(v - m)), t = e.reduce((p, q) => p + q, 0);
    return { acts, zs, p: e.map(v => v / t) };
  }
  const best = p => p.indexOf(Math.max(...p));
  const img = (cv, v, colour) => {           // 28 × 28 values onto a canvas: ink scale, or pink/blue for signed weights
    const g = cv.getContext("2d"), id = g.createImageData(28, 28), mx = colour ? Math.max(...v.map(Math.abs)) : 1;
    const ink = hex(css("--ink")), bg = hex(css("--bg")), up = hex(css("--accent")), dn = hex(css("--a-code"));
    v.forEach((u, i) => {
      let c; if (!colour) c = mix(bg, ink, Math.max(0, Math.min(1, u))); else c = mix(bg, u >= 0 ? up : dn, Math.min(1, Math.abs(u) / mx));
      id.data.set([c[0], c[1], c[2], 255], i * 4);
    });
    g.putImageData(id, 0, 0);
  };
  function hex(s) { const c = document.createElement("canvas").getContext("2d"); c.fillStyle = s; const h = c.fillStyle; if (h[0] === "#") return [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16)); const m = h.match(/[\d.]+/g); return m.slice(0, 3).map(Number); }
  function mix(a, b, t) { return a.map((v, i) => Math.round(v + (b[i] - v) * t)); }

  // ------------------------------------------------------------ picture
  let cur = 0, sel = -1;
  const W1 = j => Array.from({ length: 784 }, (_, i) => M.W[0][i][j]);
  function strip() {
    $("#strip").innerHTML = M.demo.slice(0, 20).map(([, y], k) => `<button type="button" class="dg" data-d="${k}" aria-pressed="${k === cur}" aria-label="Test digit ${k}, a ${y}"><canvas width="28" height="28"></canvas></button>`).join("");
    $$("#strip [data-d]").forEach(b => { img(b.querySelector("canvas"), M.demo[+b.dataset.d][0]); b.addEventListener("click", () => { cur = +b.dataset.d; $$("#strip [data-d]").forEach(x => x.setAttribute("aria-pressed", x === b)); picture(); }); });
  }
  function picture() {
    const [x, y] = M.demo[cur], r = fwd(x), g = best(r.p);
    const cells = (a, l) => a.map((v, j) => `<button type="button" class="cell${sel === j && l === 1 ? " sel" : ""}" ${l === 1 ? `data-n="${j}"` : "tabindex=\"-1\""} style="--v:${v.toFixed(3)}" title="neuron ${j + 1}: ${v.toFixed(3)}" aria-label="layer ${l} neuron ${j + 1}, ${v.toFixed(2)}"></button>`).join("");
    $("#mlp").innerHTML = `<div class="col"><span class="ch">784 pixels</span><canvas id="big" width="28" height="28"></canvas></div>
      <div class="col"><span class="ch">layer 1</span><div class="cells">${cells(r.acts[1], 1)}</div></div>
      <div class="col"><span class="ch">layer 2</span><div class="cells">${cells(r.acts[2], 2)}</div></div>
      <div class="col out"><span class="ch">output</span>${r.p.map((p, k) => `<div class="o${k === g ? " top" : ""}"><b>${k}</b><span class="t"><i style="transform:scaleX(${p.toFixed(4)})"></i></span><span class="v">${pct(p)}</span></div>`).join("")}</div>`;
    img($("#big"), x);
    $$("#mlp [data-n]").forEach(b => b.addEventListener("click", () => { sel = sel === +b.dataset.n ? -1 : +b.dataset.n; picture(); wgrid(); }));
    $("#mlp-cap").textContent = `Test digit ${cur}, a ${y}: the network says ${g} (${pct(r.p[g])}).` + (sel >= 0 ? ` First-layer neuron ${sel + 1}: weighted sum ${r.zs[0][sel].toFixed(2)}, ` + (off[0].has(sel) ? "but it is switched off in Try it, so it outputs 0." : `output σ(${r.zs[0][sel].toFixed(2)}) = ${r.acts[1][sel].toFixed(3)}.`) : "");
  }
  function wgrid() {
    $("#wgrid").innerHTML = Array.from({ length: 16 }, (_, j) => `<button type="button" class="wt${j === sel ? " sel" : ""}" data-w="${j}" aria-pressed="${j === sel}" aria-label="Neuron ${j + 1}'s weights"><canvas width="28" height="28"></canvas><span>${j + 1}</span></button>`).join("");
    $$("#wgrid [data-w]").forEach(b => { img(b.querySelector("canvas"), W1(+b.dataset.w), true); b.addEventListener("click", () => { sel = sel === +b.dataset.w ? -1 : +b.dataset.w; picture(); wgrid(); }); });
  }

  // ------------------------------------------------------------ by hand
  { const [x, y] = M.demo[0], r = fwd(x); $("#hand-ok").innerHTML = `${TB.tick}<span>Recomputed in your browser: z<sub>${y}</sub> = ${r.zs[2][y].toFixed(6)}, p<sub>${y}</sub> = ${r.p[y].toFixed(6)}.</span>`; }

  // ------------------------------------------------------------ try: draw, and switch neurons off
  // the visible pad uses the page's colours; an offscreen copy keeps white ink on black, as the training digits were
  const pad = $("#pad"), vc = pad.getContext("2d"), off280 = document.createElement("canvas"); off280.width = off280.height = 280;
  const pc = off280.getContext("2d"); let drawing = false, last = null, mine = null;
  const clearPad = () => { pc.fillStyle = "#000"; pc.fillRect(0, 0, 280, 280); vc.fillStyle = css("--surface-2"); vc.fillRect(0, 0, 280, 280); mine = null; probs(); };
  function stroke(e) {
    const r = pad.getBoundingClientRect(), x = (e.clientX - r.left) * 280 / r.width, y = (e.clientY - r.top) * 280 / r.height;
    for (const [g, ink] of [[pc, "#fff"], [vc, css("--ink")]]) { g.strokeStyle = ink; g.lineWidth = 20; g.lineCap = "round"; g.lineJoin = "round"; g.beginPath(); g.moveTo(...(last || [x, y])); g.lineTo(x, y); g.stroke(); }
    last = [x, y]; readPad();
  }
  pad.addEventListener("pointerdown", e => { drawing = true; last = null; pad.setPointerCapture(e.pointerId); stroke(e); });
  pad.addEventListener("pointermove", e => { if (drawing) stroke(e); });
  pad.addEventListener("pointerup", () => { drawing = false; last = null; });
  function readPad() {                                     // crop to the ink, fit a 20 × 20 box, centre of mass to the middle
    const d = pc.getImageData(0, 0, 280, 280).data; let x0 = 280, y0 = 280, x1 = -1, y1 = -1;
    for (let y = 0; y < 280; y++) for (let x = 0; x < 280; x++) if (d[(y * 280 + x) * 4] > 30) { if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; }
    if (x1 < 0) return;
    const bw = x1 - x0 + 1, bh = y1 - y0 + 1, s = 20 / Math.max(bw, bh), tw = Math.max(1, Math.round(bw * s)), th = Math.max(1, Math.round(bh * s));
    const tmp = document.createElement("canvas"); tmp.width = 28; tmp.height = 28; const tc = tmp.getContext("2d"); tc.fillStyle = "#000"; tc.fillRect(0, 0, 28, 28); tc.imageSmoothingQuality = "high";
    tc.drawImage(off280, x0, y0, bw, bh, Math.floor((28 - tw) / 2), Math.floor((28 - th) / 2), tw, th);
    const px = tc.getImageData(0, 0, 28, 28).data, v = new Array(784); let tot = 0, cy = 0, cx = 0;
    for (let i = 0; i < 784; i++) { v[i] = px[i * 4] / 255; tot += v[i]; cy += Math.floor(i / 28) * v[i]; cx += (i % 28) * v[i]; }
    const dy = Math.round(13.5 - cy / tot), dx = Math.round(13.5 - cx / tot), out = new Array(784).fill(0);
    for (let r = 0; r < 28; r++) for (let c = 0; c < 28; c++) { const rr = r - dy, cc = c - dx; if (rr >= 0 && rr < 28 && cc >= 0 && cc < 28) out[r * 28 + c] = v[rr * 28 + cc]; }
    mine = out; probs();
  }
  function probs() {
    if (!mine) { $("#guess").textContent = "?"; TB.bars($("#probs"), Array.from({ length: 10 }, (_, k) => ({ label: String(k), v: 0, text: "" })), { max: 1 }); return; }
    const r = fwd(mine), g = best(r.p);
    $("#guess").textContent = String(g);
    TB.bars($("#probs"), r.p.map((p, k) => ({ label: String(k), v: p, text: pct(p) })), { max: 1 });
  }
  function knock() {
    $("#knock").innerHTML = [0, 1].map(l => `<div class="kl"><span class="ch">layer ${l + 1}</span>${Array.from({ length: 16 }, (_, j) => `<button type="button" class="kn" data-l="${l}" data-j="${j}" aria-pressed="${!off[l].has(j)}" aria-label="Layer ${l + 1} neuron ${j + 1}: ${off[l].has(j) ? "off" : "on"}">${j + 1}</button>`).join("")}</div>`).join("");
    $$("#knock [data-j]").forEach(b => b.addEventListener("click", () => { const s = off[+b.dataset.l], j = +b.dataset.j; s.has(j) ? s.delete(j) : s.add(j); knock(); update(); }));
  }
  function update() {
    const nRight = M.demo.filter(([x, y]) => best(fwd(x).p) === y).length, n = off[0].size + off[1].size;
    $("#knock-cap").textContent = `${n} neuron${n === 1 ? "" : "s"} switched off: ${nRight} of ${M.demo.length} test digits right (${pct(nRight / M.demo.length)}).`;
    probs(); picture();
  }
  $("#clear").addEventListener("click", clearPad);
  $("#on-all").addEventListener("click", () => { off[0].clear(); off[1].clear(); knock(); update(); });

  TB.onTheme(() => { strip(); picture(); wgrid(); });
  clearPad(); strip(); picture(); wgrid(); knock(); update();
})();
