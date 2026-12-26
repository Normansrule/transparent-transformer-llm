/* cent-units.js - "Every unit": the small starter network drawn unit by unit (score z, activation box, output, line
   width = weight), then the 100-layer twin in the same drawing, on one canvas you can drag and zoom from the whole
   model down to a single unit. Click any unit to see its inputs, weights, bias (or that it has none), z, activation,
   output and where its output goes. Numbers come from units.js (window.UNITS) on the twin's real trace. */
(function () {
  "use strict";
  const X = window.CX, U = window.UNITS, { $, f, esc, css, mix, heat, showChar } = X, doc = document, data = X.data;
  const MO = window.MO, reduce = () => matchMedia("(prefers-reduced-motion: reduce)").matches;
  const SVGNS = "http://www.w3.org/2000/svg", el = (t, a, p) => { const e = doc.createElementNS(SVGNS, t); for (const k in a) e.setAttribute(k, a[k]); if (p) p.appendChild(e); return e; };
  // a slope: small ones in powers of ten, so 0.00004 does not read as 0.000
  const sup = e => String(+e).replace(/[-0-9]/g, c => "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"["-0123456789".indexOf(c)]);
  const sci = (v, dp) => { const [a, e] = v.toExponential(dp).split("e"); return `${a.replace("-", "−")} × 10${sup(e)}`; };
  const gf = v => (v == null ? "·" : v === 0 ? "0" : Math.abs(v) >= 0.01 && Math.abs(v) < 1000 ? f(v, Math.abs(v) >= 10 ? 1 : 4) : sci(v, 2));
  const g2 = v => (v === 0 ? "0" : (Math.abs(v) >= 0.01 && Math.abs(v) < 100 ? v.toFixed(Math.abs(v) >= 10 ? 1 : 2) : v.toExponential(0)).replace(/-/g, "−"));
  // slope colour: sign by hue, size on a log scale over six powers of ten below the largest
  const gheat = (v, mx) => (v === 0 ? 0 : Math.sign(v) * Math.max(0.04, 1 + Math.log10(Math.abs(v) / mx) / 6));
  const n2 = v => (Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) >= 10 ? v.toFixed(1) : v.toFixed(2));

  // shared: one unit's story as HTML. u = {title, sub, z, sum: [{label, x, w, c}], more, bias, biasNote, act, actTex, out, extra, outs: [{label, w, go}]}
  function story(u) {
    let h = `<h3>${esc(u.title)}</h3><p class="kind-of">${esc(u.sub || "")}</p>`;
    if (u.sum && u.sum.length) {
      h += `<p class="note">Its score z adds every input times its weight${u.bias == null ? "" : ", plus the bias"}:</p><div class="fn">z = ` + u.sum.map(t => `<span class="${t.c >= 0 ? "pos" : "neg"}">(${f(t.w, 3)})(${f(t.x, 3)})</span>`).join(" + ") +
        (u.more ? ` + <span class="note">${u.more} smaller terms</span>` : "") + (u.bias != null ? (u.bias < 0 ? ` − <b>${f(-u.bias, 4)}</b>` : ` + <b>${f(u.bias, 4)}</b>`) : "") + ` = <b>${f(u.z, 4)}</b></div>`;
      const sl = u.sum.some(t => t.s != null);
      h += `<table class="tbl mini"><thead><tr><th scope="col">From</th><th scope="col">x</th><th scope="col">weight</th><th scope="col">x × w</th>${sl ? `<th scope="col">∂L/∂w</th>` : ""}</tr></thead><tbody>${u.sum.map(t => `<tr><td>${t.go ? `<button type="button" class="linkish" data-go="${t.go}">${esc(t.label)}</button>` : esc(t.label)}</td><td>${f(t.x, 3)}</td><td>${f(t.w, 3)}</td><td class="${t.c >= 0 ? "ok" : "bad"}">${f(t.c, 3)}</td>${sl ? `<td class="slope">${t.s == null ? "·" : t.s === 0 ? "0" : Math.abs(t.s) >= 0.01 ? f(t.s, 3) : sci(t.s, 1)}</td>` : ""}</tr>`).join("")}</tbody></table>`;
    } else if (u.z != null) h += `<div class="fn">z = <b>${f(u.z, 4)}</b></div>`;
    if (u.biasNote) h += `<p class="note">${u.bias != null && !u.sum ? `Bias ${f(u.bias, 4)}. ` : ""}${esc(u.biasNote)}</p>`;
    if (u.act) h += `<p><b>Activation:</b> ${esc(u.act)}${u.actTex ? ` <span class="note">(${esc(u.actTex)})</span>` : ""}</p>`;
    if (u.out != null) h += `<div class="fn">output = <b>${f(u.out, 4)}</b></div>`;
    if (u.extra) h += u.extra;
    if (u.back) h += `<div class="np-back">${u.back}</div>`;
    if (u.outs && u.outs.length) h += `<p class="note">Its output goes to${u.outsMore ? ` ${u.outs.length + u.outsMore} units; the strongest` : ""}:</p><ul class="np-outs">${u.outs.map(o => `<li><button type="button" class="linkish" data-go="${o.go}">${esc(o.label)}</button>${o.w != null ? ` <span class="note">weight ${f(o.w, 3)}</span>` : ""}</li>`).join("")}</ul>`;
    return h;
  }

  // ======================================================================================== 1. the starter network
  function starter() {
    const svg = $("un-svg"); if (!svg || !data.starter) return;
    const ST = data.starter, CLS = ST.classes, rows = ST.rows, DS = U.dataset(rows);
    let P = U.clone(ST.P), x = DS.sc.apply([4.5, 1.5]), sel = null, training = false, epoch = ST.epochs, back = false, tgt = 1, B = null;
    if (!P.acts || P.acts.length !== ST.sizes.length - 2) P.acts = ST.sizes.slice(1, -1).map(() => "sigmoid");
    const panel = $("un-node"), stat = $("un-status"), cvMap = $("un-map");
    // v83: the network's shape can change, so the drawing is laid out by layout() from `sizes` and P.acts
    let sizes = ST.sizes.slice(), lr = ST.lr, W0 = 1080, H0 = 410, SP = 74, colX = [60], nodes = {}, edges = [], gE = null, gN = null;
    const Rn = 17, BOX = 46, yOf = (n, i) => H0 / 2 + 16 + (i - (n - 1) / 2) * SP;
    const hid = l => U.HIDDEN[P.acts[l - 1]];                                       // drawn layer l (1-based hidden layer)
    const pos = (l, i, part) => { if (l === 0) return [colX[0], yOf(2, i)]; const x0 = colX[l] + (part === "z" ? 0 : part === "box" ? 90 : 180); return [x0, yOf(sizes[l], i)]; };
    // the curve in an activation box: z from -6 to 6, the activation scaled into the box
    const curve = A => { const pts = []; for (let k = 0; k <= 24; k++) { const z = -6 + k / 2, v = (A.f(z) - A.lo) / (A.hi - A.lo); pts.push(`${(k / 24 * (BOX - 10) - (BOX - 10) / 2).toFixed(1)},${((0.5 - v) * (BOX - 12)).toFixed(1)}`); } return "M" + pts.join("L"); };
    function layout() {
      const nL = sizes.length - 1, mx = Math.max(...sizes);
      SP = mx <= 5 ? 74 : 58; H0 = Math.max(410, SP * mx + 40); colX = [60]; for (let l = 1; l <= nL; l++) colX.push(60 + l * 300 - 90);   // z circle; box at +90; out at +180
      W0 = colX[nL] + 180 + 30; svg.setAttribute("viewBox", `0 0 ${W0} ${H0}`); svg.style.minWidth = `${Math.round(760 * W0 / 1080)}px`;
      svg.textContent = ""; nodes = {}; edges = [];
      const defs = el("defs", {}, svg);
      for (const [id, c] of [["un-ap", "pos"], ["un-an", "neg"]]) { const mk = el("marker", { id, viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 5, markerHeight: 5, orient: "auto-start-reverse" }, defs); el("path", { d: "M0 0L10 5L0 10z", class: `un-arrow ${c}` }, mk); }
      gE = el("g", { class: "un-edges" }, svg); gN = el("g", { class: "un-nodes" }, svg);
      // edges between layers (weights), and the short arrows inside a unit
      for (let l = 0; l + 1 < sizes.length; l++) for (let i = 0; i < sizes[l]; i++) for (let j = 0; j < sizes[l + 1]; j++) {
        const [x1, y1] = pos(l, i, "out"), [x2, y2] = pos(l + 1, j, "z"), a = Math.atan2(y2 - y1, x2 - x1);
        edges.push({ l, i, j, e: el("line", { x1: x1 + Rn * Math.cos(a), y1: y1 + Rn * Math.sin(a), x2: x2 - (Rn + 3) * Math.cos(a), y2: y2 - (Rn + 3) * Math.sin(a), class: "un-e" }, gE) });
      }
      for (let l = 1; l < sizes.length; l++) for (let j = 0; j < sizes[l]; j++) {
        const [zx, y] = pos(l, j, "z"); el("line", { x1: zx + Rn, y1: y, x2: zx + 90 - BOX / 2 - 3, y2: y, class: "un-e in", "marker-end": "url(#un-ap)" }, gE);
        el("line", { x1: zx + 90 + BOX / 2, y1: y, x2: zx + 180 - Rn - 3, y2: y, class: "un-e in", "marker-end": "url(#un-ap)" }, gE);
      }
      const node = (key, shape, cx, cy, label, cls, A) => {
        const g = el("g", { class: `un-n ${cls}`, tabindex: 0, role: "button", "aria-label": label, "data-k": key, transform: `translate(${cx} ${cy})` }, gN);
        if (shape === "box") { el("rect", { x: -BOX / 2, y: -BOX / 2, width: BOX, height: BOX, rx: 6, class: "un-box" }, g); el("path", { d: curve(A), class: "un-curve" }, g); el("circle", { r: 3.6, class: "un-dot" }, g); }
        else { el("circle", { r: Rn, class: "un-c" }, g); el("text", { class: "un-v", "text-anchor": "middle", dy: "0.35em" }, g); }
        nodes[key] = g; return g;
      };
      for (let i = 0; i < 2; i++) node(`x${i}`, "c", ...pos(0, i), `Input ${i + 1}: ${ST.features[i]}`, "inp");
      for (let l = 1; l < sizes.length; l++) for (let j = 0; j < sizes[l]; j++) {
        const last = l === sizes.length - 1, nm = last ? CLS[j] : `layer ${l} unit ${j + 1}`, A = last ? U.HIDDEN.sigmoid : hid(l);
        node(`z${l}.${j}`, "c", ...pos(l, j, "z"), `Score z of ${nm}`, "zc");
        const b = node(`a${l}.${j}`, "box", ...pos(l, j, "box"), `${last ? "Softmax" : A.name} of ${nm}`, "act", A); if (last) b.classList.add("soft");
        node(`o${l}.${j}`, "c", ...pos(l, j, "out"), last ? `Chance of ${CLS[j]}` : `Output of ${nm}`, last ? "fin" : "hid");
      }
      const lab = (t, xx, yy) => { const e = el("text", { x: xx, y: yy, class: "un-lab", "text-anchor": "middle" }, svg); e.textContent = t; };
      lab("inputs", colX[0], 24); for (let l = 1; l < sizes.length; l++) { const last = l === sizes.length - 1; lab(last ? "scores" : `layer ${l}: z`, colX[l], 24); lab(last ? "softmax" : hid(l).name, colX[l] + 90, 24); lab(last ? "chances" : "outputs", colX[l] + 180, 24); }
    }
    layout();
    let F = null;
    function paint(first) {
      F = U.forward(P, x); B = back ? U.backprop(P, x, tgt) : null;
      const mxW = Math.max(...P.W.flat(2).map(Math.abs)), mxG = B ? Math.max(1e-12, ...B.gW.flat(2).map(Math.abs)) : 1;
      edges.forEach(({ l, i, j, e }) => { const w = B ? B.gW[l][i][j] : P.W[l][i][j]; e.setAttribute("stroke-width", (B ? 0.4 + 7 * Math.sqrt(Math.abs(w) / mxG) : 0.5 + 6 * Math.abs(w) / mxW).toFixed(2)); e.setAttribute("class", `un-e ${w >= 0 ? "pos" : "neg"}${sel && sel.edge && ((sel.edge[0] === l + 1 && sel.edge[1] === j) || (sel.edge[0] === l && sel.edge[1] === i)) ? " hi" : ""}`); e.setAttribute("marker-end", w >= 0 ? "url(#un-ap)" : "url(#un-an)"); });
      const setV = (key, v, sc) => { const g = nodes[key]; g.querySelector("text").textContent = n2(v); g.querySelector("circle").style.fill = heat(v, sc); };
      const setG = (key, v, mx) => { const g = nodes[key]; g.querySelector("text").textContent = g2(v); g.querySelector("circle").style.fill = heat(gheat(v, mx), 1); };
      const mxD = B ? Math.max(1e-12, ...B.dz.slice(1).flat().map(Math.abs), ...B.da.slice(0, -1).flat().map(Math.abs)) : 1;
      if (B) { setG("x0", B.da[0][0], mxD); setG("x1", B.da[0][1], mxD); } else { setV("x0", x[0], 2.5); setV("x1", x[1], 2.5); }
      svg.classList.toggle("back", !!B);
      for (let l = 1; l < sizes.length; l++) for (let j = 0; j < sizes[l]; j++) {
        if (B) { setG(`z${l}.${j}`, B.dz[l][j], mxD); l === sizes.length - 1 ? setG(`o${l}.${j}`, B.da[l][j], Math.max(...B.da[l].map(Math.abs))) : setG(`o${l}.${j}`, B.da[l][j], mxD); }
        else { setV(`z${l}.${j}`, F.z[l][j], 6); setV(`o${l}.${j}`, F.a[l][j], 1); }
        const z = Math.max(-6, Math.min(6, F.z[l][j])), dot = nodes[`a${l}.${j}`].querySelector(".un-dot"), A = l === sizes.length - 1 ? null : hid(l), v = A ? (A.f(z) - A.lo) / (A.hi - A.lo) : F.a[l][j];
        const cx = (z + 6) / 12 * (BOX - 10) - (BOX - 10) / 2, cy = (0.5 - v) * (BOX - 12);
        if (first || !MO || !MO.on()) { dot.setAttribute("cx", cx); dot.setAttribute("cy", cy); } else { dot.setAttribute("cx", cx); dot.setAttribute("cy", cy); }
      }
      Object.values(nodes).forEach(g => g.classList.toggle("sel", !!sel && g.dataset.k === sel.key));
      const p = F.p, best = p.indexOf(Math.max(...p));
      $("un-pred").innerHTML = `Petal ${(x[0] * DS.sc.sd[0] + DS.sc.mu[0]).toFixed(2)} cm long and ${(x[1] * DS.sc.sd[1] + DS.sc.mu[1]).toFixed(2)} cm wide: the network says <b>${CLS[best]}</b> (${(100 * p[best]).toFixed(1)}%).` +
        (B ? ` Backward pass for the answer <b>${CLS[tgt]}</b>: loss −ln p = ${f(B.loss, 4)}. The circles now show slopes (z circles ∂L/∂z, outputs ∂L/∂output), and line width is each weight's slope.` : "");
      drawMap(); if (sel) show(sel.key);
    }
    function show(key) {
      const [kind, rest] = [key[0], key.slice(1)], [l, j] = rest.split(".").map(Number), last = l === sizes.length - 1;
      sel = { key, edge: kind === "x" ? [0, Number(rest)] : [l, j] };
      let u;
      if (kind === "x") { const i = Number(rest); u = { title: `Input ${i + 1}: ${ST.features[i]}`, sub: "Measured in cm, then standardised: (value − training mean) / training standard deviation", out: x[i],
        extra: `<p class="note">Mean ${DS.sc.mu[i].toFixed(3)} cm, standard deviation ${DS.sc.sd[i].toFixed(3)} cm.</p>`, outs: P.W[0][i].map((w, q) => ({ label: `layer 1 unit ${q + 1}`, w, go: `z1.${q}` })),
        back: B ? `<p><b>Backward pass.</b> ∂L/∂x = Σ weight × ∂L/∂z of the layer above:</p><div class="fn">${P.W[0][i].map((w, q) => `(${f(w, 3)})(${gf(B.dz[1][q])})`).join(" + ")} = <b>${gf(B.da[0][i])}</b></div><p class="note">An input is measured, not learned, so this slope changes nothing here. It says which way the flower would have to change to make “${CLS[tgt]}” more likely.</p>` : "" }; }
      else {
        const prevA = F.a[l - 1], names = l === 1 ? ST.features : prevA.map((_, q) => `layer ${l - 1} unit ${q + 1}`), keyIn = q => (l === 1 ? `x${q}` : `o${l - 1}.${q}`);
        const sum = prevA.map((xv, q) => ({ label: names[q], x: xv, w: P.W[l - 1][q][j], c: xv * P.W[l - 1][q][j], go: keyIn(q), s: B ? B.gW[l - 1][q][j] : null }));
        const outs = last ? [] : P.W[l][j].map((w, q) => ({ label: l + 1 === sizes.length - 1 ? `score of ${CLS[q]}` : `layer ${l + 1} unit ${q + 1}`, w, go: `z${l + 1}.${q}` }));
        const nm = last ? CLS[j] : `layer ${l}, unit ${j + 1}`;
        u = { title: kind === "z" ? `Score z: ${nm}` : kind === "a" ? `${last ? "Softmax" : hid(l).name[0].toUpperCase() + hid(l).name.slice(1)}: ${nm}` : last ? `Chance: ${CLS[j]}` : `Output: ${nm}`, sub: `${sizes[l - 1]} inputs, ${sizes[l - 1]} weights and 1 bias`,
          sum, z: F.z[l][j], bias: P.b[l - 1][j], biasNote: "Every unit of this small network has its own bias, learned like the weights.",
          act: last ? "softmax over the three scores" : hid(l).name, actTex: last ? "p_k = e^{z_k} / Σ e^{z_j}" : hid(l).tex, out: F.a[l][j], outs, back: B ? backStory(l, j) : "", extra: last ? "" : deadNote(l, j) };
      }
      panel.innerHTML = story(u); paintSel();
    }
    // the backward pass of one unit, in words and numbers
    function backStory(l, j) {
      const last = l === sizes.length - 1, a = F.a[l][j], dz = B.dz[l][j], da = B.da[l][j];
      let h = `<p><b>Backward pass</b> for the answer “${CLS[tgt]}”, loss L = −ln p = ${f(B.loss, 4)}.</p>`;
      if (last) h += `<div class="fn">∂L/∂z = p − (1 if this is the answer, else 0) = ${f(F.p[j], 4)} − ${j === tgt ? 1 : 0} = <b>${gf(dz)}</b></div><p class="note">Softmax and cross-entropy together give this short slope: push the right score up and every other score down, each by its own chance.</p>`;
      else {
        h += `<div class="fn">∂L/∂output = Σ weight × ∂L/∂z above = ${P.W[l][j].map((w, q) => `(${f(w, 3)})(${gf(B.dz[l + 1][q])})`).join(" + ")} = <b>${gf(da)}</b></div>`;
        const A = hid(l), z = F.z[l][j], ds = A.d(z, a), how = A === U.HIDDEN.sigmoid ? `${f(a, 3)} × (1 − ${f(a, 3)})` : A === U.HIDDEN.tanh ? `(1 − ${f(a, 3)}²)` : A === U.HIDDEN.silu || A === U.HIDDEN.gelu ? `${f(ds, 4)} (its slope at z = ${f(z, 3)})` : `${f(ds, 2)}, because z = ${f(z, 3)} is ${z > 0 ? "above" : "at or below"} 0`;
        h += `<div class="fn">∂L/∂z = ∂L/∂output × ${A.name}′(z) = (${gf(da)}) × ${how} = <b>${gf(dz)}</b></div><p class="note">The ${A.name}'s slope is ${A.slope}.${A === U.HIDDEN.relu && z <= 0 ? " Here it is 0, so nothing flows back through this unit for this flower." : ""}</p>`;
      }
      h += `<p class="note">Each weight's slope is its input times ∂L/∂z (the last column above); the bias's slope is ∂L/∂z itself, <b>${gf(dz)}</b>. One step of gradient descent at learning rate ${lr} moves the bias by ${gf(-lr * dz)}.</p>`;
      return h;
    }
    // ReLU units that are off for every training flower get no slope at all: "dead"
    function deadNote(l, j) {
      if (!/relu|leaky/.test(P.acts[l - 1])) return "";
      const sh = U.activeShare(P, DS.train.X)[l - 1][j];
      return `<p class="note">z is above 0 for ${(100 * sh).toFixed(0)}% of the ${DS.train.X.length} training flowers.${sh === 0 ? (P.acts[l - 1] === "relu" ? " <b>A dead unit:</b> its output is 0 for every flower, so no slope ever reaches its weights and training cannot bring it back." : " Leaky ReLU still lets 1% of the slope through, so it can recover.") : ""}</p>`;
    }
    function paintSel() { Object.values(nodes).forEach(g => g.classList.toggle("sel", !!sel && g.dataset.k === sel.key)); edges.forEach(({ l, i, j, e }) => e.classList.toggle("hi", !!sel && ((sel.edge[0] === l + 1 && sel.edge[1] === j) || (sel.edge[0] === l && sel.edge[1] === i)))); }
    svg.addEventListener("click", e => { const g = e.target.closest(".un-n"); if (g) show(g.dataset.k); });
    svg.addEventListener("keydown", e => { const g = e.target.closest(".un-n"); if (g && (e.key === "Enter" || e.key === " ")) { e.preventDefault(); show(g.dataset.k); } });
    panel.addEventListener("click", e => { const b = e.target.closest("[data-go]"); if (b) { show(b.dataset.go); nodes[b.dataset.go].focus(); } });
    // the input map: background = the network's answer, dots = the flowers (test flowers hollow)
    const RX = [0.8, 7.2], RY = [0, 2.7], cm = v => [(v[0] * DS.sc.sd[0] + DS.sc.mu[0]), (v[1] * DS.sc.sd[1] + DS.sc.mu[1])];
    const CC = () => [css("--k-tap"), css("--k-linear"), css("--k-moe")];
    let mapImg = null;
    function drawMap(rebuild) {
      const { g, W, H } = X.fit(cvMap, 260), c3 = CC(), sx = v => 34 + (W - 44) * (v - RX[0]) / (RX[1] - RX[0]), sy = v => H - 28 - (H - 40) * (v - RY[0]) / (RY[1] - RY[0]);
      if (rebuild || !mapImg || mapImg.W !== W) {
        const step = 6; mapImg = { W, cells: [] };
        for (let px = 34; px < W - 10; px += step) for (let py = 12; py < H - 28; py += step) { const lx = RX[0] + (px + step / 2 - 34) / (W - 44) * (RX[1] - RX[0]), ly = RY[0] + (H - 28 - py - step / 2) / (H - 40) * (RY[1] - RY[0]);
          const p = U.forward(P, DS.sc.apply([lx, ly])).p; mapImg.cells.push([px, py, step, p]); }
      }
      g.clearRect(0, 0, W, H); const surf = css("--surface");
      for (const [px, py, s, p] of mapImg.cells) { const k = p.indexOf(Math.max(...p)); g.fillStyle = mix(surf, c3[k], 0.12 + 0.3 * p[k]); g.fillRect(px, py, s, s); }
      g.font = `11px ${css("--sans")}`; g.fillStyle = css("--ink-2"); g.fillText("petal length (cm) →", W - 130, H - 8); g.save(); g.translate(12, H - 40); g.rotate(-Math.PI / 2); g.fillText("petal width (cm) →", 0, 0); g.restore();
      for (const r of rows) { g.beginPath(); g.arc(sx(r.x[0]), sy(r.x[1]), 3.2, 0, 7); g.strokeStyle = c3[r.y]; g.lineWidth = 1.6; if (r.split === "train") { g.fillStyle = c3[r.y]; g.fill(); } else { g.fillStyle = surf; g.fill(); g.stroke(); } }
      const [lx, ly] = cm(x); g.strokeStyle = css("--ink"); g.lineWidth = 2.5; g.beginPath(); g.arc(sx(lx), sy(ly), 8, 0, 7); g.stroke(); g.beginPath(); g.moveTo(sx(lx) - 12, sy(ly)); g.lineTo(sx(lx) + 12, sy(ly)); g.moveTo(sx(lx), sy(ly) - 12); g.lineTo(sx(lx), sy(ly) + 12); g.stroke();
      cvMap._inv = (px, py) => [RX[0] + (px - 34) / (W - 44) * (RX[1] - RX[0]), RY[0] + (H - 28 - py) / (H - 40) * (RY[1] - RY[0])];
    }
    const setCm = (lx, ly) => { lx = Math.max(RX[0], Math.min(RX[1], lx)); ly = Math.max(RY[0], Math.min(RY[1], ly)); x = DS.sc.apply([lx, ly]); $("un-len").value = lx.toFixed(1); $("un-wid").value = ly.toFixed(1); $("un-len-o").textContent = lx.toFixed(1); $("un-wid-o").textContent = ly.toFixed(1); paint(); };
    let dragging = false;
    const at = e => { const r = cvMap.getBoundingClientRect(), [lx, ly] = cvMap._inv(e.clientX - r.left, e.clientY - r.top); setCm(lx, ly); };
    cvMap.addEventListener("pointerdown", e => { dragging = true; cvMap.setPointerCapture(e.pointerId); at(e); });
    cvMap.addEventListener("pointermove", e => { if (dragging) at(e); }); cvMap.addEventListener("pointerup", () => { dragging = false; });
    cvMap.addEventListener("keydown", e => { const [lx, ly] = cm(x), d = { ArrowLeft: [-0.1, 0], ArrowRight: [0.1, 0], ArrowUp: [0, 0.05], ArrowDown: [0, -0.05] }[e.key]; if (d) { e.preventDefault(); setCm(lx + d[0], ly + d[1]); } });
    $("un-len").addEventListener("input", e => setCm(+e.target.value, cm(x)[1])); $("un-wid").addEventListener("input", e => setCm(cm(x)[0], +e.target.value));
    // train it again, from its random start, and watch the lines change
    const lossCv = $("un-loss"); let curve2 = ST.log.slice();
    function lossChart() { X.chart(lossCv, [{ v: curve2.map(r => r.loss), x: curve2.map(r => r.e), colour: css("--k-tap"), label: "training loss", w: 2.5 }], { h: 150, xlabel: "step", zero: true }); }
    function status() { const tr = U.accuracy(P, DS.train.X, DS.train.Y), te = U.accuracy(P, DS.test.X, DS.test.Y); stat.textContent = `Step ${epoch.toLocaleString("en")}: right on ${(100 * tr).toFixed(1)}% of the ${DS.train.X.length} training flowers and ${(100 * te).toFixed(1)}% of the ${DS.test.X.length} held-out ones.`; }
    $("un-reset").onclick = () => { training = false; P = U.init(ST.seed, sizes, P.acts); epoch = 0; curve2 = []; mapImg = null; paint(); status(); lossChart(); };
    $("un-train").onclick = () => {
      if (training) return; if (epoch >= ST.epochs) { P = U.init(ST.seed, sizes, P.acts); epoch = 0; curve2 = []; }
      training = true; $("un-train").disabled = true;
      const per = reduce() ? ST.epochs : 30;
      const tick = () => {
        if (!training) { $("un-train").disabled = false; return; }
        for (let k = 0; k < per && epoch < ST.epochs; k++) { const G = U.grads(P, DS.train.X, DS.train.Y); U.step(P, G, lr); epoch++; if (epoch % 30 === 0 || epoch === 1) curve2.push({ e: epoch, loss: G.loss }); }
        mapImg = null; paint(); status(); lossChart();
        if (epoch < ST.epochs) requestAnimationFrame(tick); else { training = false; $("un-train").disabled = false; }
      };
      requestAnimationFrame(tick);
    };
    paint(true); status(); lossChart(); show(`o${sizes.length - 1}.2`);
    // play one flower through: inputs, then each layer's weights, scores, activations and outputs in turn
    function play() {
      if (!MO || !MO.on()) return;
      const col = pre => Object.keys(nodes).filter(k2 => k2.startsWith(pre)).map(k2 => nodes[k2]);
      let t = 0; const at2 = (fn, dt) => { setTimeout(fn, t); t += dt; };
      at2(() => MO.pop(col("x").map(g2 => g2.querySelector("circle")), { gap: 60 }), 380);
      for (let l = 1; l < sizes.length; l++) {
        at2(() => MO.draw(edges.filter(e => e.l === l - 1).map(e => e.e), { gap: 8, duration: 520 }), 560);
        at2(() => MO.pop(col(`z${l}.`).map(g2 => g2.querySelector("circle")), { gap: 50 }), 360);
        at2(() => col(`a${l}.`).forEach((g2, q) => setTimeout(() => { g2.classList.add("flash"); setTimeout(() => g2.classList.remove("flash"), 420); }, q * 50)), 380);
        at2(() => MO.pop(col(`o${l}.`).map(g2 => g2.querySelector("circle")), { gap: 50 }), 420);
      }
    }
    $("un-play").onclick = play;
    // the backward pass: slopes for one answer, a step of gradient descent, and the slope flowing back column by column
    const tsel = $("un-target"); tsel.innerHTML = CLS.map((c, q) => `<option value="${q}">${c}</option>`).join(""); tsel.value = String(tgt);
    const gbtn = $("un-grad"), setBack = on => { back = on; gbtn.setAttribute("aria-pressed", String(on)); $("un-step").disabled = !on; $("un-bplay").disabled = !on; paint(); };
    gbtn.onclick = () => setBack(!back);
    tsel.onchange = () => { tgt = +tsel.value; if (!back) setBack(true); else paint(); };
    $("un-step").onclick = () => { if (!B) return; const before = B.loss; U.step(P, { gW: B.gW, gb: B.gb }, lr); epoch++; mapImg = null; paint(); const after = B.loss;
      $("un-gstat").textContent = `One step at learning rate ${lr} on this flower alone: loss ${f(before, 4)} → ${f(after, 4)} (chance of ${CLS[tgt]} ${(100 * Math.exp(-before)).toFixed(1)}% → ${(100 * Math.exp(-after)).toFixed(1)}%).`; status(); };
    $("un-bplay").onclick = () => {
      if (!back) setBack(true); if (!MO || !MO.on()) return;
      const col = pre => Object.keys(nodes).filter(k2 => k2.startsWith(pre)).map(k2 => nodes[k2]);
      let t = 0; const at2 = (fn, dt) => { setTimeout(fn, t); t += dt; };
      for (let l = sizes.length - 1; l >= 1; l--) {
        at2(() => MO.pop(col(`o${l}.`).map(g2 => g2.querySelector("circle")), { gap: 50 }), 380);
        at2(() => col(`a${l}.`).forEach((g2, q) => setTimeout(() => { g2.classList.add("flash"); setTimeout(() => g2.classList.remove("flash"), 420); }, q * 50)), 360);
        at2(() => MO.pop(col(`z${l}.`).map(g2 => g2.querySelector("circle")), { gap: 50 }), 360);
        at2(() => MO.draw(edges.filter(e => e.l === l - 1).map(e => e.e), { gap: 8, duration: 520, dir: "back" }), 560);
      }
      at2(() => MO.pop(col("x").map(g2 => g2.querySelector("circle")), { gap: 60 }), 300);
    };
    setBack(false);
    // ------------------------------------------------------------------ v83: build your own (layers, units, activations, learning rate)
    const arch = $("un-arch"), lrSel = $("un-lr"), initSel = $("un-init"), ACTS = Object.keys(U.HIDDEN);
    function archUI() {
      const hs = sizes.slice(1, -1);
      arch.innerHTML = hs.map((n, q) => `<fieldset class="un-layer"><legend>Layer ${q + 1}</legend>` +
        `<label for="un-n${q}">units</label><select id="un-n${q}" data-l="${q}" data-k="n">${[2, 3, 4, 5, 6, 7, 8].map(v => `<option${v === n ? " selected" : ""}>${v}</option>`).join("")}</select>` +
        `<label for="un-a${q}">activation</label><select id="un-a${q}" data-l="${q}" data-k="a">${ACTS.map(a => `<option value="${a}"${a === P.acts[q] ? " selected" : ""}>${U.HIDDEN[a].name}</option>`).join("")}</select></fieldset>`).join("") +
        `<div class="row"><button class="btn" type="button" id="un-add"${hs.length >= 3 ? " disabled" : ""}>Add a layer</button><button class="btn" type="button" id="un-del"${hs.length <= 1 ? " disabled" : ""}>Remove the last layer</button><button class="btn" type="button" id="un-def">Back to 2-4-5-3 sigmoid</button></div>`;
    }
    // a new shape or activation: fresh Glorot weights from the same seed, then train it while you watch
    function rebuild(hs, acts) {
      training = false; sizes = [2, ...hs, 3]; P = U.init(ST.seed, sizes, acts, initSel.value); epoch = 0; curve2 = []; sel = null; mapImg = null;
      layout(); archUI(); paint(true); show(`o${sizes.length - 1}.${tgt}`); status(); lossChart();
      $("un-arch-note").textContent = `${sizes.join("-")}, ${acts.map(a => U.HIDDEN[a].name).join(" then ")}: ${P.W.flat(2).length} weights and ${P.b.flat().length} biases, retraining from the same random ${initSel.value === "he" ? "He" : "Glorot"} start.`;
      requestAnimationFrame(() => $("un-train").onclick());
    }
    arch.addEventListener("change", e => {
      const t = e.target; if (t.tagName !== "SELECT") return; const hs = sizes.slice(1, -1), acts = P.acts.slice(), q = +t.dataset.l;
      if (t.dataset.k === "n") hs[q] = +t.value; else acts[q] = t.value;
      const id = t.id; rebuild(hs, acts); const back2 = $(id); if (back2) back2.focus();
    });
    arch.addEventListener("click", e => {
      const b = e.target.closest("button"); if (!b) return; const hs = sizes.slice(1, -1), acts = P.acts.slice();
      if (b.id === "un-add" && hs.length < 3) { hs.push(4); acts.push(acts[acts.length - 1]); }
      else if (b.id === "un-del" && hs.length > 1) { hs.pop(); acts.pop(); }
      else if (b.id === "un-def") { lr = ST.lr; lrSel.value = String(lr); initSel.value = "glorot"; rebuild(ST.sizes.slice(1, -1), ST.sizes.slice(1, -1).map(() => "sigmoid")); $("un-def").focus(); return; }
      else return;
      rebuild(hs, acts); const nb = $(b.id); if (nb && !nb.disabled) nb.focus();
    });
    initSel.onchange = () => rebuild(sizes.slice(1, -1), P.acts.slice());
    lrSel.value = String(lr); lrSel.onchange = () => { lr = +lrSel.value; rebuild(sizes.slice(1, -1), P.acts.slice()); };
    archUI();
    // race the activations: four copies of this shape, same seed and steps, every hidden layer one activation
    const raceCv = $("un-race-c"), raceT = $("un-race-t"), RC = { sigmoid: "--k-tap", tanh: "--k-linear", relu: "--k-moe", leaky: "--k-global", gelu: "--k-verifier", silu: "--k-dense" };
    function raceChart(R) { X.chart(raceCv, ACTS.filter(a => R[a]).map(a => ({ v: R[a].c.map(r => r.loss), x: R[a].c.map(r => r.e), colour: css(RC[a]), label: U.HIDDEN[a].name, w: 2.2 })), { h: 190, xlabel: "step", log: true }); }
    function raceTable(R, done) {
      raceT.innerHTML = `<caption class="sr-only">Final loss and accuracy per activation</caption><thead><tr><th scope="col">Activation</th><th scope="col">Loss</th><th scope="col">Training flowers</th><th scope="col">Held-out flowers</th><th scope="col">Units off for every flower</th></tr></thead><tbody>` +
        ACTS.map(a => { const r = R[a], dead = U.activeShare(r.P, DS.train.X).flat().filter(v => v === 0).length;
          return `<tr><th scope="row">${U.HIDDEN[a].name}</th><td>${f(r.c[r.c.length - 1].loss, 3)}</td><td>${(100 * U.accuracy(r.P, DS.train.X, DS.train.Y)).toFixed(1)}%</td><td>${(100 * U.accuracy(r.P, DS.test.X, DS.test.Y)).toFixed(1)}%</td><td>${/relu|leaky/.test(a) ? dead : "n/a"}</td></tr>`; }).join("") + "</tbody>";
      if (done) { const best = ACTS.reduce((m, a) => (R[a].c[R[a].c.length - 1].loss < R[m].c[R[m].c.length - 1].loss ? a : m), ACTS[0]);
        $("un-race-s").textContent = `${sizes.join("-")} at learning rate ${lr}, ${ST.epochs.toLocaleString("en")} steps from seed ${ST.seed} (${R[ACTS[0]].P.init === "he" ? "He" : "Glorot"} weights): lowest training loss with ${U.HIDDEN[best].name}.`; }
    }
    let racing = false;
    $("un-race").onclick = () => {
      if (racing) return; racing = true; $("un-race").disabled = true; const hs = sizes.slice(1, -1), R = {};
      for (const a of ACTS) R[a] = { P: U.init(ST.seed, sizes, hs.map(() => a), initSel.value), c: [], e: 0 };
      $("un-race-s").textContent = `Racing ${sizes.join("-")} with each activation…`;
      const per = reduce() ? ST.epochs : 40;
      const tick = () => {
        for (const a of ACTS) { const r = R[a]; for (let k = 0; k < per && r.e < ST.epochs; k++) { const G = U.grads(r.P, DS.train.X, DS.train.Y); U.step(r.P, G, lr); r.e++; if (r.e % 30 === 0 || r.e === 1) r.c.push({ e: r.e, loss: G.loss }); } }
        raceChart(R); const done = R[ACTS[0]].e >= ST.epochs; raceTable(R, done);
        if (!done) requestAnimationFrame(tick); else { racing = false; $("un-race").disabled = false; }
      };
      requestAnimationFrame(tick);
    };
    if (data.starter.race) { const R = {}; for (const a of ACTS) { const q = data.starter.race[a]; R[a] = { P: q.P, c: q.c }; } raceChart(R); raceTable(R, true); }
    if ("IntersectionObserver" in window) { const io = new IntersectionObserver(es => { if (es.some(e2 => e2.isIntersecting)) { io.disconnect(); play(); } }, { threshold: 0.4 }); io.observe(svg); }
  }

  // ======================================================================================== 2. the whole twin, unit by unit
  function whole() {
    const cv = $("ua-map"); if (!cv) return;
    const panel = $("ua-node"), stageBox = $("ua-stage"), chars = i => X.D.chars[i];
    const GROUP = { input: "--k-loop", norm: "--ink-2", sliding: "--k-sliding", global: "--k-global", linear: "--k-linear", add: "--k-tap", dense: "--k-dense", moe: "--k-moe", head: "--k-verifier", correct: "--k-correct", loop: "--k-loop", output: "--k-moe" };
    let text = data.question, pos = 0, pass2 = false, allW = false, S = [], tr = null, sel = null, k = 0.32, cam = { x: 0, y: 0 }, W = 0, H = 0, g = null, hues = {};
    let back = false, tgt = null, tg = null, info = null, GM = 1, front = null;          // the backward pass: answer, tape, slopes
    const DY = 30, R = 10, BX = 34, GAP = 46, LGAP = 220, SGAP = 120, ROWH = 2600;
    // ------------------------------------------------------------------------------ build and lay out
    function build() {
      const T = X.trace(text, pass2 ? 2 : 1); tr = T;
      if (pos >= T.ids.length) pos = T.ids.length - 1;
      if (back) {
        const V = T.m.cfg.V, lg = T.out.logits.data, best = (() => { let b = 0; for (let v = 1; v < V; v++) if (lg[pos * V + v] > lg[pos * V + b]) b = v; return b; })();
        if (tgt == null || tgt >= V) tgt = pos + 1 < T.ids.length ? T.ids[pos + 1] : best;
        tg = T.m.traceGrad(T.ids, pos, tgt, { passes: pass2 ? 2 : 1 });
        S = U.stages(T.m, tg, T.ids, pos, { chars, pass2 }); info = U.slopes(T.m, tg, S);
        GM = 1e-12; for (const s of S) if (s.gout && s.id !== "out") for (const v of s.gout) GM = Math.max(GM, Math.abs(v));
        fillTarget(T, best); streamChart();
      } else { tg = null; info = null; S = U.stages(T.m, T.out, T.ids, pos, { chars, pass2 }); }
      let xx = 0, lastL = -1, row = -1, maxX = 0;
      const rowOf = l => (l === 0 ? 0 : l === 101 ? 9 : Math.floor((l - 1) / 10));
      for (const s of S) {
        if (rowOf(s.l) !== row) { row = rowOf(s.l); xx = 0; lastL = s.l; } else if (s.l !== lastL) { xx += LGAP; lastL = s.l; }
        s.full = !!(s.z && (s.act || s.acts)); s.x = xx; s.w = s.full ? 2 * GAP + 2 * R : 2 * R; xx += s.w + SGAP; maxX = Math.max(maxX, xx);
        s.row = row; s.yc = row * ROWH; s.y0 = -(s.n - 1) / 2 * DY;
        s.scale = Math.max(1e-6, ...s.out.map(Math.abs)); s.zscale = s.z ? Math.max(1e-6, ...s.z.map(Math.abs)) : 1;
        s.hue = GROUP[s.group] || "--ink-2";
      }
      WORLD.x1 = maxX; WORLD.y1 = 9 * ROWH;
      hues = {}; for (const v of new Set(Object.values(GROUP))) hues[v] = css(v);
      strong.clear(); buildTok(); fillJump();
    }
    const WORLD = { x1: 1, y1: 1 };
    const oX = s => s.x + (s.full ? 2 * GAP + R : R), zX = s => s.x + R, bX = s => s.x + R + GAP;
    // ------------------------------------------------------------------------------ the strongest inputs of each unit (by |w x|), cached
    const strong = new Map();
    function topIn(si, j, n) {
      const key = si * 4096 + j; if (strong.has(key)) return strong.get(key);
      const all = U.incoming(S, si, j).filter(e => e.w != null && e.c !== 0).sort(back ? (a, b) => Math.abs(b.s ?? 0) - Math.abs(a.s ?? 0) : (a, b) => Math.abs(b.c ?? b.w) - Math.abs(a.c ?? a.w)).slice(0, n); strong.set(key, all); return all;
    }
    // ------------------------------------------------------------------------------ drawing
    function size() { const r = devicePixelRatio || 1; W = cv.clientWidth; H = cv.clientHeight; cv.width = W * r; cv.height = H * r; g = cv.getContext("2d"); g.setTransform(r, 0, 0, r, 0, 0); }
    const sx = wx => (wx - cam.x) * k + W / 2, sy = wy => (wy - cam.y) * k + H / 2;
    function visible() { const l = cam.x - W / 2 / k - 300, r = cam.x + W / 2 / k + 300, t = cam.y - H / 2 / k - 300, b = cam.y + H / 2 / k + 300, v = [];
      for (let i = 0; i < S.length; i++) { const s = S[i]; if (s.x + s.w < l || s.x > r || s.yc + s.y0 > b || s.yc - s.y0 < t) continue; v.push(i); } return v; }
    let raf = 0; const draw = () => { if (!raf) raf = requestAnimationFrame(() => { raf = 0; paint(); }); };
    function paint() {
      if (!g || !S.length) return;
      const surf = css("--surface"), ink = css("--ink"), ink2 = css("--ink-2"), line = css("--line"), pos2 = css("--pos"), neg = css("--neg");
      g.clearRect(0, 0, W, H);
      const vis = visible();
      // what a unit's circle shows: its output, or in the backward pass its slope (greyed until the slope reaches it)
      const dim = s => back && front != null && s.idx < front;
      const oCol = (s, j) => (!back ? heat(s.out[j], s.scale) : dim(s) || !s.gout ? mix(surf, line, 0.6) : heat(gheat(s.id === "out" ? s.gz[j] : s.gout[j], s.id === "out" ? 1 : GM), 1));
      const oTxt = (s, j) => (!back ? n2(s.out[j]) : s.gout && !dim(s) ? g2(s.id === "out" ? s.gz[j] : s.gout[j]) : "");
      // layer bands and labels
      g.font = `600 12px ${css("--sans")}`; g.textBaseline = "top";
      let lastL = -2;
      for (const i of vis) { const s = S[i]; if (s.l === lastL) continue; lastL = s.l; let j = i; while (j + 1 < S.length && S[j + 1].l === s.l) j++;
        const x1 = sx(s.x - 60), x2 = sx(S[j].x + S[j].w + 60), y1 = sy(s.yc - ROWH * 0.46), y2 = sy(s.yc + ROWH * 0.46), lab = s.l === 0 ? "Input" : s.l === 101 ? "Output" : `Layer ${s.l}`;
        const hb = hues[S[Math.min(j, i + 3)].hue] || ink2; g.fillStyle = mix(surf, hb, 0.08); g.fillRect(x1, y1, x2 - x1, y2 - y1);
        if (x2 - x1 > 34) { g.fillStyle = mix(surf, hb, 0.9); g.font = `600 ${Math.max(9, Math.min(15, (x2 - x1) / 6))}px ${css("--sans")}`; g.fillText(lab, x1 + 4, Math.max(y1 + 4, k < 0.1 ? y1 + 3 : 50), x2 - x1 - 8); } }
      if (k < 0.1) {                                                   // far: every unit a little bar, coloured by its output
        for (const i of vis) { const s = S[i], x = sx(oX(s)) - Math.max(1, 2 * R * k) / 2, w = Math.max(1, 2 * R * k), h = Math.max(1, DY * k);
          for (let j = 0; j < s.n; j++) { g.fillStyle = s.on && !s.on[j] ? line : oCol(s, j); g.fillRect(x, sy(s.yc + s.y0 + j * DY) - h / 2, w, h); } }
        overlaySel(); return;
      }
      // edges
      g.lineCap = "round";
      const thick = (w, mx) => (0.35 + 3.2 * Math.min(1, Math.abs(w) / mx)) * Math.min(1, k * 1.6);
      for (const i of vis) { const s = S[i]; if (s.side) continue;
        for (const e of s.ins) { const F = S[e.from]; const fx = sx(oX(F)) + R * k, tx = sx(zX(s)) - R * k;
          if ((tx < -50 && fx < -50) || F.row !== s.row) continue;
          if (e.kind === "one" || e.kind === "mix") { g.strokeStyle = mix(surf, hues[s.hue], 0.45); g.lineWidth = Math.max(0.6, 1.2 * k); g.setLineDash(e.kind === "mix" ? [4, 4] : []);
            g.beginPath(); for (let j = 0; j < s.n; j++) { const q = j + (e.off || 0); if (q >= F.n) break; g.moveTo(fx, sy(F.yc + F.y0 + q * DY)); g.lineTo(tx, sy(s.yc + s.y0 + j * DY)); } g.stroke(); g.setLineDash([]); continue; }
          if (k < 0.16) continue;
          const mx = e.mx || (e.mx = maxAbs(e));
          for (let j = 0; j < s.n; j++) { const ty = sy(s.yc + s.y0 + j * DY); if (ty < -40 || ty > H + 40 || (s.on && !s.on[j])) continue;
            const list = allW && k > 0.3 ? U.incoming(S, i, j).filter(q => q.from === e.from && q.w != null) : topIn(i, j, 3).filter(q => q.from === e.from);
            const smx = back ? Math.max(1e-30, ...list.map(q => Math.abs(q.s || 0))) : 0;
            if (back && dim(s)) continue;
            for (const q of list) { const v = back ? q.s || 0 : q.w; g.strokeStyle = v >= 0 ? mix(surf, pos2, 0.75) : mix(surf, neg, 0.75); g.lineWidth = back ? (0.5 + 2.8 * Math.abs(v) / smx) * Math.min(1, k * 1.6) : thick(q.w, mx); g.beginPath(); g.moveTo(fx, sy(F.yc + F.y0 + q.i * DY)); g.lineTo(tx, ty); g.stroke(); } } } }
      // units
      g.textBaseline = "middle"; g.textAlign = "center";
      const big = k >= 0.85;
      for (const i of vis) { const s = S[i], hue = hues[s.hue], ox = sx(oX(s)), zx = sx(zX(s)), bx = sx(bX(s));
        if (k >= 0.3) { g.font = `600 ${Math.min(13, 9 * k + 5)}px ${css("--sans")}`; g.fillStyle = hue; g.fillText(s.title.replace(/^Layer \d+(, pass 2)?: /, ""), sx(s.x + s.w / 2), sy(s.yc + s.y0) - 18 * k - 12, Math.max(30, (s.w + SGAP - 12) * k)); }
        for (let j = 0; j < s.n; j++) { const y = sy(s.yc + s.y0 + j * DY); if (y < -20 || y > H + 20) continue; const off = s.on && !s.on[j];
          if (s.full) {
            g.beginPath(); g.arc(zx, y, R * k, 0, 7); g.fillStyle = off ? surf : back ? (s.gz && !dim(s) ? heat(gheat(s.gz[j], GM), 1) : mix(surf, line, 0.6)) : mix(surf, hue, 0.18 + 0.5 * Math.min(1, Math.abs(s.z[j]) / s.zscale)); g.fill(); g.strokeStyle = hue; g.lineWidth = 1.2; g.stroke();
            g.strokeStyle = mix(surf, ink2, 0.5); g.lineWidth = Math.max(0.6, k); g.beginPath(); g.moveTo(zx + R * k, y); g.lineTo(bx - BX / 2 * k, y); g.moveTo(bx + BX / 2 * k, y); g.lineTo(ox - R * k, y); g.stroke();
            const bw = BX * k; g.fillStyle = mix(surf, ink2, 0.1); g.fillRect(bx - bw / 2, y - bw / 2, bw, bw); g.strokeStyle = mix(surf, ink2, 0.55); g.strokeRect(bx - bw / 2, y - bw / 2, bw, bw);
            glyph(s.acts ? s.acts[j] : (s.act === U.ACT.rms ? "rms" : s.act === U.ACT.silu ? "silu" : s.act === U.ACT.sigmoid ? "sigmoid" : s.act === U.ACT.softmax ? "softmax" : "none"), bx, y, bw, hue);
          }
          g.beginPath(); g.arc(ox, y, R * k, 0, 7); g.fillStyle = off ? surf : oCol(s, j); g.fill(); g.strokeStyle = off ? line : hue; g.lineWidth = s.group === "output" ? 2.2 : 1.2; g.stroke();
          if (big) { g.fillStyle = ink; g.font = `${Math.min(12, 7.5 * k)}px ${css("--mono")}`; g.fillText(off ? "off" : oTxt(s, j), ox, y);
            if (s.full) g.fillText(!back ? n2(s.z[j]) : s.gz && !dim(s) ? g2(s.gz[j]) : "", zx, y);
            if (k >= 0.8) { g.fillStyle = ink2; g.textAlign = "right"; g.fillText(String(s.labels[j]).slice(0, 10), zX(s) === oX(s) ? ox - R * k - 4 : zx - R * k - 4, y); g.textAlign = "center"; } }
        } }
      g.textAlign = "start"; overlaySel();
    }
    function maxAbs(e) { if (e.W) { let m = 0; for (const v of e.W) m = Math.max(m, Math.abs(v)); return (m || 1) * (e.scale || 1); } if (e.Ws) { let m = 0; for (const M of e.Ws) for (const v of M) m = Math.max(m, Math.abs(v)); return m || 1; } return 1; }
    function glyph(a, x, y, w, hue) {
      g.strokeStyle = hue; g.lineWidth = Math.max(1, 1.6 * k); g.beginPath(); const s = w * 0.36;
      if (a === "sigmoid" || a === "softmax" || a === "silu" || a === "softplus") { for (let q = 0; q <= 16; q++) { const z = -5 + q * 10 / 16, v = a === "silu" ? z / (1 + Math.exp(-z)) / 5 : a === "softplus" ? Math.log1p(Math.exp(z)) / 5 : 1 / (1 + Math.exp(-z)); const px = x - s + q / 16 * 2 * s, py = y + s - v * 2 * s * (a === "silu" || a === "softplus" ? 0.9 : 1) - (a === "silu" ? s * 0.25 : 0); q ? g.lineTo(px, py) : g.moveTo(px, py); } g.stroke(); return; }
      if (a === "none") { g.moveTo(x - s, y + s); g.lineTo(x + s, y - s); g.stroke(); return; }
      g.stroke(); if (k < 0.35) return; g.fillStyle = hue; g.font = `700 ${Math.max(8, 10 * k)}px ${css("--sans")}`; g.fillText(a === "rms" ? "÷rms" : a === "rope" ? "↻" : a === "l2" ? "‖·‖" : a, x, y);
    }
    function overlaySel() {
      if (!sel) return; const s = S[sel.s]; if (!s) return; const y = sy(s.yc + s.y0 + sel.j * DY), ox = sx(oX(s)), zx = sx(zX(s));
      if (k >= 0.1) {                                                   // its inputs and where it goes, bright
        g.lineWidth = 2.4; g.lineCap = "round";
        for (const e of U.incoming(S, sel.s, sel.j)) { if (e.x === 0 && e.w != null) continue; const F = S[e.from]; g.strokeStyle = e.w == null ? css("--accent") : e.w >= 0 ? css("--pos") : css("--neg"); g.globalAlpha = e.w == null ? 0.9 : 0.35 + 0.65 * Math.min(1, Math.abs(e.w) / 1.5); g.beginPath(); g.moveTo(sx(oX(F)) + R * k, sy(F.yc + F.y0 + e.i * DY)); g.lineTo(zx - R * k, y); g.stroke(); }
        for (const e of U.outgoing(S, sel.s, sel.j)) { const T2 = S[e.to]; g.strokeStyle = e.w == null ? css("--accent") : e.w >= 0 ? css("--pos") : css("--neg"); g.globalAlpha = e.w == null ? 0.9 : 0.35 + 0.65 * Math.min(1, Math.abs(e.w) / 1.5); g.setLineDash([6, 4]); g.beginPath(); g.moveTo(ox + R * k, y); g.lineTo(sx(zX(T2)) - R * k, sy(T2.yc + T2.y0 + e.i * DY)); g.stroke(); g.setLineDash([]); }
        g.globalAlpha = 1;
      }
      g.strokeStyle = css("--accent"); g.lineWidth = 3; g.beginPath(); g.arc(ox, y, Math.max(6, R * k + 5), 0, 7); g.stroke();
    }
    // ------------------------------------------------------------------------------ the panel
    const unitName = (si, j) => { const s = S[si]; return `${s.title.replace(/:.*/, "")}, ${String(s.labels[j])}`; };
    function select(si, j, centre) {
      sel = { s: si, j }; const s = S[si], ins = U.incoming(S, si, j), dense0 = ins.filter(e => e.w != null && e.c != null), dense = dense0.filter(e => e.x !== 0), zeros = dense0.length - dense.length;
      const sorted = dense.slice().sort((a, b) => Math.abs(b.c) - Math.abs(a.c)), top = sorted.slice(0, 8);
      const b = s.bias ? s.bias[j] : null, act = s.acts ? U.ACT[s.acts[j]] : s.act;
      let extra = "";
      if (s.gain) { const x = s.z, rms = Math.sqrt(x.reduce((a, v) => a + v * v, 0) / x.length + 1e-5); extra += `<div class="fn">out = g × x / rms = (${f(s.gain[j], 3)})(${f(x[j], 3)}) / ${f(rms, 3)} = <b>${f(s.out[j], 4)}</b></div><p class="note">rms = √(mean of the ${x.length} x² + 10⁻⁵), the same for the whole row.</p>`; }
      const oneIns = ins.filter(e => e.w == null);
      if (oneIns.length && !s.gain) extra += `<p class="note">Comes in without a weight:</p><ul class="np-outs">${oneIns.map(e => `<li><button type="button" class="linkish" data-go="${e.from},${e.i}">${esc(unitName(e.from, e.i))}</button> = ${f(e.x, 4)}${e.note ? ` <span class="note">(${esc(e.note)})</span>` : ""}</li>`).join("")}</ul>`;
      if (s.att) { const { A, S: SS, row } = s.att, m = tr.m, dh = m.cfg.d / m.cfg.Hq, h = Math.floor(j / dh), Rr = tr.R, o = (h * SS + row) * SS;
        const w = []; for (let q = 0; q <= row; q++) if (A[o + q] > 0) w.push([q, A[o + q]]); w.sort((a2, b2) => b2[1] - a2[1]);
        extra += `<p class="note">Head ${h + 1} reads most from:</p><ul class="np-outs">${w.slice(0, 5).map(([q, a]) => `<li>${q < Rr ? `register ${q + 1}` : `“${esc(showChar(tr.text.slice(-tr.ids.length)[q - Rr] || ""))}” (character ${q - Rr + 1})`}: ${(100 * a).toFixed(1)}%</li>`).join("")}</ul>`; }
      if (s.chosen) extra += `<p class="note">${s.chosen.includes(j) ? `Chosen: weight ${f(s.weight[j], 3)}.` : "Not chosen for this character."} Balancing bias ${f(s.bias[j], 4)}; σ(z) + bias = ${f(s.out[j] + s.bias[j], 4)}.</p>`;
      if (s.on && !s.on[j]) extra += `<p class="note"><b>Off:</b> the router did not choose this expert, so for this character it does not run and adds nothing.</p>`;
      if (zeros) extra += `<p class="note">${zeros} more inputs are exactly 0 here, so their weights add nothing.</p>`;
      if (s.info) extra += `<p class="note">${esc(s.info)}</p>`;
      const bk = back && info ? backBlock(s, j, dense0.length) : "";
      const outsAll = U.outgoing(S, si, j), outs = outsAll.slice().sort((a2, b2) => Math.abs(b2.w ?? 9) - Math.abs(a2.w ?? 9)).slice(0, 6);
      panel.innerHTML = story({ title: `${s.title}`, sub: `Unit ${String(s.labels[j])} · ${s.n} units in this step`, sum: dense.length ? top.map(e => ({ label: unitName(e.from, e.i), x: e.x, w: e.w, c: e.c, go: `${e.from},${e.i}`, s: back ? e.s : null })) : null,
        more: dense.length > 8 ? dense.length - 8 : 0, z: s.z ? s.z[j] : null, bias: b, biasNote: s.biasNote, act: act ? act.name : null, actTex: act ? act.tex.replace(/\\[a-z]+|\\,|[{}]/g, m2 => ({ "\\sigma": "σ", "\\sum": "Σ", "\\lVert": "‖", "\\rVert": "‖", "\\text": "", "\\,": " ", "{": "", "}": "" })[m2] ?? "") : "", out: s.out[j], extra,
        outs: outs.map(e => ({ label: unitName(e.to, e.i), w: e.w, go: `${e.to},${e.i}` })), outsMore: outsAll.length - outs.length, back: bk });
      if (centre) fly(oX(s), s.yc + s.y0 + j * DY, Math.max(k, 0.6));
      $("ua-where").textContent = `${s.title}, unit ${s.labels[j]}: ` + (back && s.gout ? `slope ∂L/∂output ${gf(s.gout[j])}` : `output ${f(s.out[j], 4)}`);
      draw();
    }
    panel.addEventListener("click", e => { const b = e.target.closest("[data-go]"); if (!b) return; const [si, j] = b.dataset.go.split(",").map(Number); select(si, j, true); cv.focus({ preventScroll: true }); });
    // ------------------------------------------------------------------------------ the backward pass
    const chq = v => `“${esc(showChar(chars(v)))}”`;
    function backBlock(s, j, nIn) {
      const key = s.id.slice(s.id.indexOf(".") + 1), act = s.acts ? s.acts[j] : s.act === U.ACT.rms ? "rms" : s.act === U.ACT.silu ? "silu" : s.act === U.ACT.sigmoid ? "sigmoid" : s.act === U.ACT.softmax ? "softmax" : null;
      let h = `<p><b>Backward pass</b> for ${chq(info.target)} after character ${pos + 1}: L = −ln P = ${f(info.loss, 4)} (P = ${(100 * info.p).toFixed(2)}%).</p>`;
      if (!s.gout) return h + `<p class="note">${esc(s.gNote || "No slope here.")}</p>`;
      if (s.id === "out") { h += `<div class="fn">∂L/∂z = p − ${j === info.target ? "1" : "0"} = <b>${gf(s.gz[j])}</b></div><p class="note">Softmax with cross-entropy: the answer's score is pushed up by 1 − p, every other score down by its own chance.</p>`; return h; }
      h += `<div class="fn">∂L/∂output = <b>${gf(s.gout[j])}</b></div>`;
      if (s.gz) h += `<div class="fn">∂L/∂z = <b>${gf(s.gz[j])}</b></div><p class="note">${act === "rms" ? "Through the norm, which divides the whole row by one number, so each z's slope depends on every unit of the row." : act === "sigmoid" || act === "silu" || act === "softplus" ? `∂L/∂z = ∂L/∂output × the ${U.ACT[act].name}'s slope at z.` : act === "rope" || act === "l2" ? "Back through QK-norm and the rotation, which mix the head's units." : act === "none" || !act ? "No activation: the two slopes are the same." : ""}</p>`;
      if (nIn) h += `<p class="note">Each weight's slope is its input times ∂L/∂z (last column above)${key === "corr" ? ", times the gate" : ""}. These are this character's shares: the same weights work at every earlier character too, and their slopes add.</p>`;
      if (s.bias && key === "z" && s.bias[j]) h += `<p class="note">This unit's bias (the time step's b) has slope ∂L/∂b = ∂L/∂z = <b>${gf(s.gz[j])}</b>.</p>`;
      if (s.chosen) h += `<p class="note">The balancing bias gets no slope: it is not learned by gradient descent, a rule nudges it after each step to even out the experts' load.</p>`;
      if (s.on && !s.on[j]) h += `<p class="note">Off for this character, so its slope is 0.</p>`;
      if (s.gNote) h += `<p class="note">${esc(s.gNote)}</p>`;
      return h;
    }
    function fillTarget(T, best) {
      const sel2 = $("ua-target"), V = T.m.cfg.V, p = X.softmaxRow(T.out.logits.data, pos * V, V), opts = X.topk(p, 6).map(q => q[1]), nxt = pos + 1 < T.ids.length ? T.ids[pos + 1] : null;
      if (nxt != null && !opts.includes(nxt)) opts.unshift(nxt); if (!opts.includes(tgt)) opts.unshift(tgt);
      sel2.innerHTML = opts.map(v => `<option value="${v}">${esc(showChar(chars(v)))} · ${(100 * p[v]).toFixed(1)}%${v === nxt ? " (the next character)" : v === best ? " (its top guess)" : ""}</option>`).join(""); sel2.value = String(tgt);
    }
    function streamChart() {
      const cvs = $("ua-gchart"); if (!cvs) return; const st = S.filter(s => s.id.endsWith(".add2")), rms = st.map(s => Math.sqrt(s.gout.reduce((a, v) => a + v * v, 0) / s.n));
      X.chart(cvs, [{ v: rms, x: st.map(s => s.l), colour: css("--k-correct"), label: "slope on the stream after each layer (root mean square)", w: 2.5 }], { h: 170, xlabel: "layer", log: true });
      const a = rms[0], b = rms[rms.length - 1];
      $("ua-gnote").textContent = `For ${showChar(chars(info.target))} the slope on the stream is ${gf(b)} after layer 100 and ${gf(a)} after layer 1: ${a > b ? `${(a / b).toFixed(1)} times larger at the bottom, because every layer adds its own part on the way back` : `${(b / a).toFixed(1)} times smaller at the bottom`}. The residual adds pass the slope straight down; no layer has to carry it alone.`;
    }
    const setBack = on => { back = on; $("ua-grad").setAttribute("aria-pressed", String(on)); ["ua-target", "ua-bplay", "ua-step", "ua-eta", "ua-on", "ua-opt", "ua-20"].forEach(id => { $(id).disabled = !on; }); $("ua-back").hidden = !on; $("ua-back2").hidden = !on;
      front = null; const keep = sel && S[sel.s] ? [S[sel.s].id, sel.j] : null; build(); if (keep) { const si = S.findIndex(q => q.id === keep[0]); if (si >= 0) select(si, keep[1]); } draw(); };
    $("ua-grad").onclick = () => setBack(!back);
    $("ua-target").addEventListener("change", e => { tgt = +e.target.value; setBack(true); });
    $("ua-bplay").onclick = () => { if (!back) setBack(true); whole2(); if (!MO || !MO.on()) return; const n = S.length;
      setTimeout(() => MO.tween(p => { front = p >= 1 ? null : Math.round(n * (1 - p)); draw(); }, { duration: 5200, ease: "linear" }), reduce() ? 0 : 950); };
    /* v84: a step can now be kept (train live). The weights change in place in the page's one copy of the twin, so the
       map, the attention close-up, Talk to it, Look ahead and the machine learning section all use them from then on.
       Each live step keeps the weights before it (up to UNDO of them) and the trained weights are kept once to go back. */
    const UNDO = 8, undo = [], live = { orig: null, log: [] }, HELD = data.liveN || 8;
    const rowsOf = ids => ids.slice(0, -1).map((v, i) => [i, ids[i + 1]]);
    /* v85: the update rule. Plain gradient descent, or Adam (Kingma and Ba 2015: running means of the slope and of its
       square, bias-corrected, beta 0.9 and 0.999). Adam's running means belong to the live run: undo and going back
       start them again. */
    const adam = { t: 0, m: new Map(), v: new Map() }, resetAdam = () => { adam.t = 0; adam.m.clear(); adam.v.clear(); };
    const optName = () => ($("ua-opt").value === "adam" ? "Adam" : "plain gradient descent");
    function update(m, pgrad, eta, keep) {
      if ($("ua-opt").value !== "adam") { m.named.forEach(q => { const gq = pgrad.get(q); for (let i = 0; i < q.size; i++) q.data[i] -= eta * gq[i]; }); return; }
      const A = keep ? adam : { t: 0, m: new Map(), v: new Map() }; A.t++; const b1 = 0.9, b2 = 0.999, c1 = 1 - b1 ** A.t, c2 = 1 - b2 ** A.t;
      m.named.forEach(q => { const gq = pgrad.get(q); if (!A.m.has(q)) { A.m.set(q, new Float32Array(q.size)); A.v.set(q, new Float32Array(q.size)); } const M = A.m.get(q), Vv = A.v.get(q);
        for (let i = 0; i < q.size; i++) { M[i] = b1 * M[i] + (1 - b1) * gq[i]; Vv[i] = b2 * Vv[i] + (1 - b2) * gq[i] * gq[i]; q.data[i] -= eta * (M[i] / c1) / (Math.sqrt(Vv[i] / c2) + 1e-8); } });
    }
    const snap = m => m.named.map(q => Float32Array.from(q.data)), put = (m, sv) => m.named.forEach((q, i) => q.data.set(sv[i]));
    const textLoss = (m, ids) => { const o = m.trace(ids, { passes: pass2 ? 2 : 1 }), V = m.cfg.V; let L = 0; for (let t = 0; t + 1 < ids.length; t++) L -= Math.log(X.softmaxRow(o.logits.data, t * V, V)[ids[t + 1]]); return L / (ids.length - 1); };
    const heldLoss = m => m.evaluate(X.D, { n: HELD }).loss;
    function stepGrad(m) {
      if ($("ua-on").value === "text") { const g = m.traceGrad(tr.ids, rowsOf(tr.ids), null, { passes: pass2 ? 2 : 1 }); return { pgrad: g.pgrad, loss: g.loss, what: `the mean loss over all ${tr.ids.length - 1} next characters of the text` }; }
      return { pgrad: tg.pgrad, loss: tg.loss, what: `−ln P(${showChar(chars(info.target))}) after character ${pos + 1}` };
    }
    function liveChart() {
      $("ua-lfig").hidden = live.log.length < 2; if (live.log.length < 2) return;
      const L = live.log; X.chart($("ua-lchart"), [{ v: L.map(r => r.text), x: L.map(r => r.n), colour: css("--k-correct"), label: "loss on this text", w: 2.5 },
        { v: L.filter(r => r.held != null).map(r => r.held), x: L.filter(r => r.held != null).map(r => r.n), colour: css("--k-global"), label: `loss on ${HELD} held-out windows`, w: 2.5, dash: [6, 4] }], { h: 170, xlabel: "live step" });
    }
    function liveStatus(extra) {
      const L = live.log, a = L[0], z = L[L.length - 1], n = z ? z.n : 0;
      $("ua-undo").disabled = !undo.length; $("ua-revert").disabled = !live.orig || n === 0;
      $("ua-lstat").textContent = n === 0 ? (extra ? extra + " " : "") + ($("ua-live").checked ? "Live: each step now stays in the twin, and the whole page uses the new weights." : "") :
        `${n} live step${n === 1 ? "" : "s"} kept. Loss on this text ${gf(a.text)} → ${gf(z.text)}; on ${HELD} held-out windows ${gf(a.held)} → ${z.held == null ? "measuring…" : gf(z.held)}.` +
        (z.held != null && z.held > a.held + 0.002 ? " The held-out loss is rising: the twin is learning this text by heart at the cost of the rest." : "") + (extra ? " " + extra : "");
    }
    function afterChange() {
      X.changed(live.log.length ? live.log[live.log.length - 1].n : 0);
      const keep = sel && S[sel.s] ? [S[sel.s].id, sel.j] : null; build(); if (keep) { const si = S.findIndex(q => q.id === keep[0]); if (si >= 0) select(si, keep[1]); } draw();
    }
    function measureHeld(m, row) { setTimeout(() => { row.held = heldLoss(m); liveStatus(); liveChart(); }, 30); }
    $("ua-step").onclick = () => {
      if (!tg) return; const m = tr.m, eta = +$("ua-eta").value, keepIt = $("ua-live").checked, ids = tr.ids, before = info.p, tgt0 = info.target, pos0 = pos;
      const G2 = stepGrad(m), save = snap(m); let after, tl0, tl1;
      if (keepIt && !live.orig) { live.orig = save; live.log = [{ n: 0, text: textLoss(m, ids), held: heldLoss(m) }]; live.key = (pass2 ? 2 : 1) + "|" + tr.text; }
      tl0 = textLoss(m, ids);
      const key = (pass2 ? 2 : 1) + "|" + tr.text;                               // a new text starts a new chart from where the steps are
      if (keepIt) { if (live.key && live.key !== key) { const z = live.log[live.log.length - 1]; live.log = [{ n: z.n, text: tl0, held: z.held }]; } live.key = key; }
      update(m, G2.pgrad, eta, keepIt);
      const o2 = m.trace(ids, { passes: pass2 ? 2 : 1 }), V = m.cfg.V; after = X.softmaxRow(o2.logits.data, pos0 * V, V)[tgt0]; tl1 = textLoss(m, ids);
      let n2w = 0; for (const gq of G2.pgrad.values()) for (const v of gq) n2w += v * v;
      const msg = `One step of ${optName()} at η = ${eta} on ${G2.what}, every one of the ${m.nParams.toLocaleString("en")} weights at once (slope length ${gf(Math.sqrt(n2w))}): P(${showChar(chars(tgt0))}) ${(100 * before).toFixed(2)}% → ${(100 * after).toFixed(2)}%, loss on the whole text ${gf(tl0)} → ${gf(tl1)}${after > 0.999 ? " (a step this big remakes the model for one character; try a smaller η)" : ""}.`;
      if (!keepIt) { put(m, save); $("ua-gstat").textContent = msg + " The weights are then put back (tick “Keep the changes” to train live); the real training used Muon and AdamW on batches of 64-character windows."; return; }
      undo.push(save); if (undo.length > UNDO) undo.shift();
      const row = { n: live.log[live.log.length - 1].n + 1, text: tl1, held: null }; live.log.push(row);
      $("ua-gstat").textContent = msg + " Kept.";
      afterChange(); liveStatus(); liveChart(); measureHeld(m, row);
    };
    // v85: twenty kept steps in a row, each on fresh slopes from the weights the step before left
    let running = false;
    $("ua-20").onclick = () => {
      if (running || !info) return; const m = tr.m, eta = +$("ua-eta").value, ids = tr.ids, text = $("ua-on").value === "text", tgt0 = info.target, pos0 = pos, rows = text ? rowsOf(ids) : [[pos0, tgt0]], N = 20;
      if (!$("ua-live").checked) { $("ua-live").checked = true; }
      if (!live.orig) { live.orig = snap(m); live.log = [{ n: 0, text: textLoss(m, ids), held: heldLoss(m) }]; live.key = (pass2 ? 2 : 1) + "|" + tr.text; }
      const key = (pass2 ? 2 : 1) + "|" + tr.text; if (live.key !== key) { const z = live.log[live.log.length - 1]; live.log = [{ n: z.n, text: textLoss(m, ids), held: z.held }]; live.key = key; }
      undo.push(snap(m)); if (undo.length > UNDO) undo.shift();
      running = true; $("ua-20").disabled = true; $("ua-step").disabled = true; let k = 0;
      const tick = () => {
        const g = m.traceGrad(ids, rows, null, { passes: pass2 ? 2 : 1 }); update(m, g.pgrad, eta, true); k++;
        const row = { n: live.log[live.log.length - 1].n + 1, text: textLoss(m, ids), held: null }; live.log.push(row);
        if (k % 5 === 0 && k < N) row.held = heldLoss(m);                          // held-out every 5 steps (and after the last)
        $("ua-gstat").textContent = `Step ${k} of ${N} with ${optName()} at η = ${eta} on ${text ? "every next character of the text" : `“${showChar(chars(tgt0))}” after character ${pos0 + 1}`}: loss on the text ${gf(row.text)}.`;
        liveStatus(); liveChart();
        if (k < N) { setTimeout(tick, 0); return; }
        running = false; $("ua-20").disabled = false; $("ua-step").disabled = false;
        // the 20 steps are one undo; the held-out loss is measured after the last of them
        undo[undo.length - 1].many = N; afterChange(); measureHeld(m, row);
      };
      setTimeout(tick, 30);
    };
    $("ua-opt").onchange = () => { resetAdam(); liveStatus(); };
    $("ua-undo").onclick = () => { const m = tr.m; if (!undo.length) return; const u = undo.pop(); put(m, u); for (let q = 0; q < (u.many || 1) && live.log.length > 1; q++) live.log.pop(); resetAdam();
      afterChange(); liveStatus(u.many ? `The last run of ${u.many} steps undone.` : "Last step undone."); liveChart(); };
    $("ua-revert").onclick = () => { const m = tr.m; if (!live.orig) return; put(m, live.orig); undo.length = 0; resetAdam(); live.log = [live.log[0]]; afterChange(); liveStatus("Back to the trained weights, exactly."); liveChart(); };
    $("ua-live").onchange = () => liveStatus();
    // ------------------------------------------------------------------------------ camera
    let anim = null;
    function fly(x, y, k2) { if (anim) cancelAnimationFrame(anim); if (reduce()) { cam.x = x; cam.y = y; k = k2; draw(); return; }
      const a = { x: cam.x, y: cam.y, k }, t0 = performance.now(), D = Math.min(900, 300 + Math.abs(x - cam.x) * k * 0.4);
      const st = now => { const t = Math.min(1, (now - t0) / D), e = t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2; cam.x = a.x + (x - a.x) * e; cam.y = a.y + (y - a.y) * e; k = Math.exp(Math.log(a.k) + (Math.log(k2) - Math.log(a.k)) * e); paint(); anim = t < 1 ? requestAnimationFrame(st) : null; };
      anim = requestAnimationFrame(st); }
    const zoomAt = (fct, px, py) => { const wx = cam.x + (px - W / 2) / k, wy = cam.y + (py - H / 2) / k; k = Math.max(0.004, Math.min(3, k * fct)); cam.x = wx - (px - W / 2) / k; cam.y = wy - (py - H / 2) / k; draw(); };
    function whole2() { const k2 = Math.max(0.004, Math.min(W / (WORLD.x1 + 600), (H - 60) / (WORLD.y1 + ROWH))); fly(WORLD.x1 / 2, WORLD.y1 / 2 - 30 / k2, k2); }
    function hit(px, py) { const wx = cam.x + (px - W / 2) / k, wy = cam.y + (py - H / 2) / k; let best = null, bd = Infinity;
      for (let i = 0; i < S.length; i++) { const s = S[i]; if (wx < s.x - 40 || wx > s.x + s.w + 40 || Math.abs(wy - s.yc) > ROWH / 2) continue; for (const cx of s.full ? [zX(s), bX(s), oX(s)] : [oX(s)]) { const j = Math.round((wy - s.yc - s.y0) / DY); if (j < 0 || j >= s.n) continue; const d = Math.hypot(wx - cx, wy - (s.yc + s.y0 + j * DY)); if (d < bd) { bd = d; best = [i, j]; } } }
      return bd * k < 24 ? best : null; }
    const pts = new Map(); let drag = null, pinch = null;
    cv.addEventListener("pointerdown", e => { cv.setPointerCapture(e.pointerId); pts.set(e.pointerId, [e.clientX, e.clientY]); if (pts.size === 2) { const [a, b] = [...pts.values()]; pinch = { d: Math.hypot(a[0] - b[0], a[1] - b[1]), k }; drag = null; } else drag = { x: e.clientX, y: e.clientY, cx: cam.x, cy: cam.y, moved: false }; cv.classList.add("drag"); });
    cv.addEventListener("pointermove", e => { if (!pts.has(e.pointerId)) return; pts.set(e.pointerId, [e.clientX, e.clientY]);
      if (pinch && pts.size === 2) { const [a, b] = [...pts.values()], r = cv.getBoundingClientRect(); zoomAt(Math.hypot(a[0] - b[0], a[1] - b[1]) / pinch.d * pinch.k / k, (a[0] + b[0]) / 2 - r.left, (a[1] + b[1]) / 2 - r.top); return; }
      if (!drag) return; const dx = e.clientX - drag.x, dy = e.clientY - drag.y; if (Math.abs(dx) + Math.abs(dy) > 3) drag.moved = true; cam.x = drag.cx - dx / k; cam.y = drag.cy - dy / k; draw(); });
    const up = e => { pts.delete(e.pointerId); cv.classList.remove("drag"); if (drag && !drag.moved && e.type === "pointerup") { const r = cv.getBoundingClientRect(), h = hit(e.clientX - r.left, e.clientY - r.top); if (h) select(h[0], h[1]); } drag = null; if (pts.size < 2) pinch = null; };
    cv.addEventListener("pointerup", up); cv.addEventListener("pointercancel", up);
    cv.addEventListener("wheel", e => { e.preventDefault(); const r = cv.getBoundingClientRect(); zoomAt(Math.exp(-e.deltaY * 0.0015), e.clientX - r.left, e.clientY - r.top); }, { passive: false });
    cv.addEventListener("keydown", e => {
      if (!sel) sel = { s: 1, j: 0 };
      const mv = { ArrowRight: [1, 0], ArrowLeft: [-1, 0], ArrowDown: [0, 1], ArrowUp: [0, -1] }[e.key];
      if (mv) { e.preventDefault(); let si = Math.max(0, Math.min(S.length - 1, sel.s + mv[0])), j = sel.j + mv[1]; if (mv[0]) j = Math.round(j * (S[si].n - 1) / Math.max(1, S[sel.s].n - 1)); j = Math.max(0, Math.min(S[si].n - 1, j)); select(si, j, true); }
      else if (e.key === "+" || e.key === "=") { e.preventDefault(); zoomAt(1.3, W / 2, H / 2); } else if (e.key === "-") { e.preventDefault(); zoomAt(1 / 1.3, W / 2, H / 2); }
      else if (e.key === "Enter") { e.preventDefault(); select(sel.s, sel.j, true); } else if (e.key === "0") { e.preventDefault(); whole2(); }
    });
    $("ua-in").onclick = () => zoomAt(1.4, W / 2, H / 2); $("ua-out").onclick = () => zoomAt(1 / 1.4, W / 2, H / 2); $("ua-fit").onclick = whole2;
    $("ua-all").onclick = e => { allW = !allW; e.currentTarget.setAttribute("aria-pressed", String(allW)); draw(); };
    $("ua-pass").onclick = e => { pass2 = !pass2; e.currentTarget.setAttribute("aria-pressed", String(pass2)); const keep = sel && S[sel.s] ? [S[sel.s].id, sel.j] : null; build(); if (keep) { const si = S.findIndex(s => s.id === keep[0] || s.id.replace(/pass\d/, "") === keep[0].replace(/pass\d/, "")); if (si >= 0) select(si, keep[1]); } draw(); };
    $("ua-fly").onclick = () => { // tour: input, a few layers, the loop, a tap, the output
      const stops = ["emb", "L1.z", "L3.z", "L4.r", "L25.conf", "L26.corr", "L56.pass0", "L90.ver", "out"].map(id => S.findIndex(s => s.id === id || s.id === id.replace("pass0", "pass1"))).filter(i => i >= 0);
      let q = 0; const next = () => { if (q >= stops.length) return; const s = S[stops[q]], j = Math.floor(s.n / 2); select(stops[q], j, true); q++; if (!reduce()) setTimeout(next, 1700); }; next(); };
    function fillJump() { const sj = $("ua-jump"); if (sj.options.length) return; const ls = [...new Set(S.map(s => s.l))];
      sj.innerHTML = ls.map(l => `<option value="${l}">${l === 0 ? "Input" : l === 101 ? "Output" : "Layer " + l}</option>`).join(""); }
    $("ua-jump").addEventListener("change", e => { const l = +e.target.value, si = S.findIndex(s => s.l === l); if (si >= 0) select(si, Math.floor(S[si].n / 2), true); });
    function buildTok() { const box = $("ua-tok"), s2 = tr.text.slice(-tr.ids.length); box.innerHTML = "";
      Array.from(s2).forEach((c, i) => { const b = doc.createElement("button"); b.type = "button"; b.textContent = showChar(c); b.setAttribute("aria-label", `character ${i + 1}: ${c === " " ? "space" : c}`); b.setAttribute("aria-pressed", String(i === pos));
        b.onclick = () => { pos = i; const keep = sel ? [S[sel.s].id, sel.j] : null; build(); if (keep) { const si = S.findIndex(s => s.id === keep[0]); if (si >= 0) select(si, keep[1]); } draw(); }; box.appendChild(b); }); }
    const run = () => { text = $("ua-text").value || data.question; pos = Math.min(pos, text.length - 1); build(); if (sel && !S[sel.s]) sel = null; if (sel) select(sel.s, Math.min(sel.j, S[sel.s].n - 1)); draw(); };
    $("ua-run").onclick = run; $("ua-text").addEventListener("keydown", e => { if (e.key === "Enter") run(); });
    // start: lazily, when the section comes into view
    let started = false;
    const start = () => { if (started) return; started = true; pos = data.question.length - 1; size(); build(); const si = S.findIndex(s => s.id === "emb"); cam.x = S[si].x + 260; cam.y = S[si].yc; k = Math.min(0.75, Math.max(0.45, H / 1300)); select(si, 5); draw();
      new ResizeObserver(() => { size(); draw(); }).observe(stageBox); };
    if ("IntersectionObserver" in window) { const io = new IntersectionObserver(es => { if (es.some(e2 => e2.isIntersecting)) { io.disconnect(); start(); } }, { rootMargin: "400px" }); io.observe(stageBox); } else start();
    window.CXUNITS = { get S() { return S; }, select, start, get cam() { return { ...cam, k }; } };
  }

  starter(); whole();
})();
