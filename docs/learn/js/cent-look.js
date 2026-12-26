/* cent-look.js - the "Look ahead" section: a game tree over the model's own next characters, searched by minimax or
   alpha-beta and replayed event by event (window.CSEARCH), the ordering race, the depth chart, and the pruning lab.
   Every value shown is one the search really computed at that moment; reduced motion jumps to the end. */
(function (root) {
  "use strict";
  const X = root.CX, CS = root.CSEARCH, MO = root.MO; if (!X || !CS || !document.getElementById("lk-tree")) return;
  const { $, css, f, esc, data, C, D } = X, look = data.look, NS = "http://www.w3.org/2000/svg";
  const el = (tag, at = {}, parent) => { const e = document.createElementNS(NS, tag); for (const k in at) e.setAttribute(k, at[k]); if (parent) parent.appendChild(e); return e; };
  const show = c => esc(X.showChar(D.chars[c]));
  const st = { tree: CS.revive(look.tree), prompt: look.prompt, model: look.model, b: look.b, d: look.d, alg: "alphabeta", order: "guess", res: null, i: 0, timer: null, built: true };

  // ------------------------------------------------------------------------------------------------- the tree
  let geo = null;
  function nextOf(m) {
    return ids => { const x = Int32Array.from(ids.slice(-m.cfg.T)), V = m.cfg.V, lg = m.forward(x, 1, x.length, {}).logits.data; return X.softmaxRow(lg, (x.length - 1) * V, V); };
  }
  function layout() {
    const t = st.tree, d = st.d, leaves = [];
    (function walk(n) { if (n.depth === d || !n.kids.length) leaves.push(n); else n.kids.forEach(walk); })(t.root);
    const avail = Math.max(300, ($("lk-tree").parentElement.clientWidth || 900) - 8), pad = 30, top = 58;
    const gap = Math.max(9, Math.min(64, (avail - 2 * pad) / leaves.length)), rowH = d >= 5 ? 74 : 88;
    const W = Math.max(avail, leaves.length * gap + 2 * pad), H = d * rowH + top + 40, pos = new Map(), x0 = (W - leaves.length * gap) / 2;
    const span = k => gap * Math.pow(st.tree.b, d - k);                 // room between neighbours at depth k
    leaves.forEach((n, i) => pos.set(n.id, [x0 + gap * (i + 0.5), top + n.depth * rowH]));
    (function place(n) { if (pos.has(n.id)) return pos.get(n.id); const xs = n.kids.map(place); const p = [xs.reduce((a, q) => a + q[0], 0) / xs.length, top + n.depth * rowH]; pos.set(n.id, p); return p; })(t.root);
    const vals = leaves.map(n => n.path), lo = Math.min(...vals), hi = Math.max(...vals);
    return { pos, W, H, gap, rowH, leaves, lo, hi, span, r: gap >= 26 ? 10 : gap >= 15 ? 7 : 5 };
  }
  function draw() {
    stop();
    const svg = $("lk-tree"); svg.innerHTML = ""; geo = layout(); const { pos, W, H, r } = geo, d = st.d;
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`); svg.style.width = W + "px"; svg.style.height = H + "px";
    const gE = el("g", { class: "lk-edges" }, svg), gN = el("g", { class: "lk-nodes" }, svg), gT = el("g", { class: "lk-tags" }, svg);
    geo.node = new Map(); geo.edge = new Map(); geo.tag = new Map(); geo.val = new Map();
    const drawn = [];
    (function walk(n) {
      const [x, y] = pos.get(n.id), leaf = n.depth === d || !n.kids.length;
      if (n.parent >= 0) {
        const [px, py] = pos.get(n.parent), e = el("path", { d: `M${px} ${py + r} L${x} ${y - r}`, class: "lk-e" }, gE); geo.edge.set(n.id, e); drawn.push(e);
        if (geo.span(n.depth) >= 20) { const lx = (px + x) / 2, ly = (py + y) / 2; const t = el("text", { x: lx + (x < px ? -6 : x > px ? 6 : 8), y: ly + 4, class: "lk-ch" + (n.max ? " min" : " max"), "text-anchor": x < px ? "end" : "start" }, gT); t.textContent = X.showChar(D.chars[n.ch]); }
      }
      let shape;
      if (leaf) shape = el("rect", { x: x - r, y: y - r, width: 2 * r, height: 2 * r, rx: 3, class: "lk-n leaf" }, gN);
      else if (n.max) shape = el("path", { d: `M${x} ${y - r * 1.15} L${x + r * 1.15} ${y + r * 0.85} L${x - r * 1.15} ${y + r * 0.85}Z`, class: "lk-n max" }, gN);
      else if (st.alg === "expectimax") shape = el("circle", { cx: x, cy: y, r: r * 1.05, class: "lk-n chance" }, gN);
      else shape = el("path", { d: `M${x - r * 1.15} ${y - r * 0.85} L${x + r * 1.15} ${y - r * 0.85} L${x} ${y + r * 1.15}Z`, class: "lk-n min" }, gN);
      geo.node.set(n.id, shape);
      const tt = el("title", {}, shape); let q = n, cs = ""; while (q && q.parent >= 0) { cs = X.showChar(D.chars[q.ch]) + cs; q = st.tree.nodes[q.parent]; }
      tt.textContent = (n.parent < 0 ? "start" : `“${cs}”`) + (leaf ? `: ln P = ${f(n.path, 3)}` : n.max ? ", the writer moves" : st.alg === "expectimax" ? ", the model draws" : ", the saboteur moves");
      if (geo.span(n.depth) >= 38) { const v = el("text", { x, y: leaf ? y + r + 14 : y - r - 6, class: "lk-v", "text-anchor": "middle" }, gT); geo.val.set(n.id, v); }
      if (!leaf) n.kids.forEach(walk);
    })(st.tree.root);
    { const sc = svg.parentElement; if (sc && W > sc.clientWidth) sc.scrollLeft = Math.max(0, pos.get(0)[0] - sc.clientWidth / 2); }   // narrow screens: start at the root
    const rootP = pos.get(0), pr = el("text", { x: rootP[0], y: rootP[1] - r - 22, class: "lk-root", "text-anchor": "middle" }, gT); pr.textContent = "“…" + st.prompt.slice(-18) + "”";
    if (MO && MO.on()) { MO.draw(drawn, { gap: Math.max(1, 400 / drawn.length), duration: 520 }); MO.reveal(Array.from(gN.children), { y: 6, gap: Math.max(1, 300 / gN.children.length), fade: 180 }); }
    st.res = CS.search(st.tree, st.alg, { order: st.order, depth: d }); st.i = 0; Object.keys(live).forEach(k => (live[k] = 0)); $("lk-play").textContent = "Play the search";
    counts(); windowDraw(null); line(false); race(); depth();
  }

  // --------------------------------------------------------------------------------------------- replaying events
  const heatOf = v => { const t = geo.hi > geo.lo ? (v - geo.lo) / (geo.hi - geo.lo) : 1; return X.mix(css("--k-verifier"), css("--k-tap"), t); };
  const live = { visited: 0, leaves: 0, calls: 0, cuts: 0, pruned: 0 };
  function setVal(id, v) { const t = geo.val.get(id); if (t) t.textContent = f(v, 2); }
  function apply(ev) {
    const n = st.tree.nodes[ev.id], shape = geo.node.get(ev.id);
    if (ev.t === "enter") {
      live.visited++; if (!(n.depth === st.d || !n.kids.length)) live.calls++;
      geo.node.forEach(s => s.classList.remove("cur")); shape.classList.add("on", "cur");
      const e = geo.edge.get(ev.id); if (e) e.classList.add("on");
      windowDraw(ev);
    } else if (ev.t === "leaf") { live.leaves++; shape.style.fill = heatOf(ev.v); setVal(ev.id, ev.v); if (MO && MO.on()) MO.reveal(shape, { y: 0, scale: 0.4, fade: 120 }); }
    else if (ev.t === "up") { if (ev.partial) { const t = geo.val.get(ev.id); if (t) t.textContent = "Σ " + f(ev.v, 2); } else setVal(ev.id, ev.v); windowDraw(ev); }
    else if (ev.t === "cut") {
      live.cuts++;
      ev.skip.forEach(k => { live.pruned += CS.leavesUnder(st.tree.nodes[k], st.d); (function mark(m) { const s = geo.node.get(m.id), e = geo.edge.get(m.id); if (s) s.classList.add("cut"); if (e) e.classList.add("cut"); if (m.depth < st.d) m.kids.forEach(mark); })(st.tree.nodes[k]); });
      if (MO && MO.on()) MO.reveal(ev.skip.map(k => geo.edge.get(k)).filter(Boolean), { y: 0, scale: 1.3, fade: 200 });
    } else if (ev.t === "done") { shape.classList.add("done"); shape.classList.remove("cur"); setVal(ev.id, ev.v); }
  }
  function reset() { stop(); Object.keys(live).forEach(k => (live[k] = 0)); st.i = 0; geo.node.forEach(s => { s.classList.remove("on", "cur", "done", "cut", "pv"); s.style.fill = ""; }); geo.edge.forEach(e => e.classList.remove("on", "cut", "pv")); geo.val.forEach(t => (t.textContent = "")); }
  function stepOnce() {
    if (!st.res) return false; if (st.i === 0 && live.visited === 0) reset();
    if (st.i >= st.res.events.length) return false;
    apply(st.res.events[st.i++]); counts();
    if (st.i >= st.res.events.length) finish();
    return st.i < st.res.events.length;
  }
  function finish() { stop(); geo.node.forEach(s => s.classList.remove("cur")); let at = 0; for (const id of st.res.pv) { geo.edge.get(id)?.classList.add("pv"); geo.node.get(id)?.classList.add("pv"); at = id; } geo.node.get(0)?.classList.add("pv"); windowDraw(null); line(true); counts(); $("lk-play").textContent = "Play again"; }
  function stop() { if (st.timer) { clearTimeout(st.timer); st.timer = null; } const b = $("lk-play"); if (b && b.textContent === "Pause") b.textContent = "Play the search"; }
  function play() {
    if (st.timer) { stop(); return; }
    if (st.i >= (st.res?.events.length || 0)) reset();
    if (!MO || !MO.on()) { end(); return; }
    $("lk-play").textContent = "Pause";
    const speed = +$("lk-speed").value, delay = Math.round(900 / (speed * speed) * (st.res.events.length > 600 ? 0.4 : 1));
    const tick = () => { if (stepOnce()) st.timer = setTimeout(tick, delay); else st.timer = null; };
    tick();
  }
  function end() { if (st.i === 0) reset(); while (st.i < st.res.events.length) apply(st.res.events[st.i++]); finish(); }

  // ------------------------------------------------------------------------------------------------- side panel
  function counts() {
    const R = st.res, done = st.i >= R.events.length, tot = R.total;
    const card = (k, v, of, cls) => `<div class="lk-c ${cls}"><b>${v.toLocaleString("en")}</b><span>${k}${of ? ` <i>of ${of.toLocaleString("en")}</i>` : ""}</span></div>`;
    $("lk-counts").innerHTML = card("lines scored", live.leaves, tot.leaves, "c-leaf") + card("nodes visited", live.visited, tot.nodes, "c-node") +
      card("model calls", live.calls, null, "c-call") + card("cut-offs", live.cuts, null, "c-cut") + card("lines skipped", live.pruned, null, "c-skip") +
      `<p class="note">${done ? `Done: ${({ alphabeta: "alpha-beta", minimax: "minimax", expectimax: "expectimax" })[R.kind]} scored ${R.leaves.toLocaleString("en")} of ${tot.leaves.toLocaleString("en")} lines. The best case for this tree is ${R.best.toLocaleString("en")}.` : `${(st.i).toLocaleString("en")} of ${R.events.length.toLocaleString("en")} steps.`}</p>`;
  }
  function windowDraw(ev) {
    const svg = $("lk-win"); svg.innerHTML = ""; const lo = geo.lo, hi = geo.hi, pad = (hi - lo) * 0.08 || 1, a0 = lo - pad, a1 = hi + pad;
    const X0 = 14, X1 = 306, sx = v => X0 + (X1 - X0) * (Math.max(a0, Math.min(a1, v)) - a0) / (a1 - a0);
    el("line", { x1: X0, x2: X1, y1: 38, y2: 38, class: "lk-axis" }, svg);
    [a0, (a0 + a1) / 2, a1].forEach(v => { const t = el("text", { x: sx(v), y: 58, class: "lk-tick", "text-anchor": "middle" }, svg); t.textContent = f(v, 1); });
    if (st.alg === "expectimax" && ev) { const t = el("text", { x: 160, y: 22, class: "lk-tick", "text-anchor": "middle" }, svg); t.textContent = "expectimax keeps no α–β window: it averages"; if (ev.v !== undefined && isFinite(ev.v)) el("circle", { cx: sx(ev.v), cy: 38, r: 5, class: "lk-dot" }, svg); return; }
    if (!ev || ev.a === undefined) { const t = el("text", { x: 160, y: 22, class: "lk-tick", "text-anchor": "middle" }, svg); t.textContent = st.res && st.i >= st.res.events.length ? `value of the game: ${f(st.res.value, 3)}` : "α = −∞, β = +∞ at the start"; if (st.res && st.i >= st.res.events.length) el("circle", { cx: sx(st.res.value), cy: 38, r: 6, class: "lk-dot" }, svg); return; }
    const a = ev.a, b = ev.b, xa = isFinite(a) ? sx(a) : X0, xb = isFinite(b) ? sx(b) : X1;
    el("rect", { x: Math.min(xa, xb), y: 30, width: Math.abs(xb - xa), height: 16, rx: 4, class: xa <= xb ? "lk-band" : "lk-band shut" }, svg);
    const ta = el("text", { x: xa, y: 22, class: "lk-a", "text-anchor": "middle" }, svg); ta.textContent = "α " + (isFinite(a) ? f(a, 2) : "−∞");
    const tb = el("text", { x: xb, y: 22, class: "lk-b", "text-anchor": "middle" }, svg); tb.textContent = "β " + (isFinite(b) ? f(b, 2) : "+∞");
    if (ev.v !== undefined && isFinite(ev.v)) el("circle", { cx: sx(ev.v), cy: 38, r: 5, class: "lk-dot" }, svg);
  }
  function line(final) {
    const box = $("lk-line"), R = st.res;
    if (!final) { box.innerHTML = `<p class="note">Press <b>Play the search</b>. The writer's moves are gold, the saboteur's violet; at the end the line both would really play lights up.</p>`; return; }
    const chars = R.pv.map(id => st.tree.nodes[id]);
    if (R.kind === "expectimax") {
      box.innerHTML = `<h4>The writer's plan, if the model draws its likeliest</h4><p class="lk-pv">${esc(st.prompt)}${chars.map(n => `<span class="${n.depth % 2 ? "max" : "draw"}">${show(n.ch)}</span>`).join("")}</p>` +
        `<p class="note">Expected score E[ln P] = ${f(R.value, 3)}: the average over the model's own draws (its ${st.tree.b} likeliest characters, renormalised). Minimax, against a saboteur, guarantees ${f(CS.search(st.tree, "minimax", { depth: st.d }).value, 3)}.</p>`;
      return;
    }
    box.innerHTML = `<h4>The line both players would choose</h4><p class="lk-pv">${esc(st.prompt)}${chars.map(n => `<span class="${n.depth % 2 ? "max" : "min"}">${show(n.ch)}</span>`).join("")}</p>` +
      `<p class="note">Its score is ln P = ${f(R.value, 3)}, so the model gives these ${st.d} characters together a chance of ${Math.exp(R.value) >= 0.01 ? (100 * Math.exp(R.value)).toPrecision(3) + "%" : "about 1 in " + Math.round(1 / Math.exp(R.value)).toLocaleString("en")}.</p>`;
  }

  // ------------------------------------------------------------------------------------------------- the charts
  const OCOL = { expectimax: "--k-moe", minimax: "--ink-2", guess: "--k-tap", model: "--k-sliding", alpha: "--k-linear", worst: "--k-verifier", perfect: "--k-global" };
  const ONAME = { expectimax: "Expectimax (no cuts)", minimax: "Minimax", guess: "α-β, guesses first", model: "α-β, likeliest first", alpha: "α-β, A to Z", worst: "α-β, worst first", perfect: "α-β, perfect order" };
  function race() {
    const rows = [["expectimax", CS.search(st.tree, "expectimax", { depth: st.d }).leaves], ["minimax", CS.search(st.tree, "minimax", { depth: st.d }).leaves]].concat(CS.ORDERS.map(o => [o, CS.search(st.tree, "alphabeta", { depth: st.d, order: o }).leaves]));
    const best = CS.bestCase(st.tree.b, st.d), max = Math.max(...rows.map(r => r[1]));
    const draw = p => {
      const { g, W, H } = X.fit($("lk-race"), 280); g.clearRect(0, 0, W, H); const L = 150, Rr = 46, rowH = (H - 16) / rows.length;
      g.font = "12px " + css("--sans"); g.textBaseline = "middle";
      rows.forEach(([k, v], i) => { const y = 8 + i * rowH, w = (W - L - Rr) * v / max * p;
        g.fillStyle = css("--ink-2"); g.textAlign = "right"; g.fillText(ONAME[k], L - 8, y + rowH / 2);
        g.fillStyle = css(OCOL[k]); g.beginPath(); g.roundRect ? g.roundRect(L, y + 4, Math.max(2, w), rowH - 8, 5) : g.rect(L, y + 4, Math.max(2, w), rowH - 8); g.fill();
        if (p === 1) { g.fillStyle = css("--ink"); g.textAlign = "left"; g.font = "600 12px " + css("--mono"); g.fillText(v.toLocaleString("en"), L + w + 6, y + rowH / 2); g.font = "12px " + css("--sans"); } });
      const bx = L + (W - L - Rr) * best / max; g.strokeStyle = css("--k-global"); g.setLineDash([4, 4]); g.lineWidth = 1.5; g.beginPath(); g.moveTo(bx, 4); g.lineTo(bx, H - 4); g.stroke(); g.setLineDash([]);
    };
    MO && MO.on() ? MO.tween(draw, { duration: 700 }) : draw(1);
    $("lk-race").setAttribute("aria-label", "Lines scored: " + rows.map(([k, v]) => `${ONAME[k]} ${v}`).join(", ") + `; best case ${best}.`);
  }
  function depth() {
    const ds = []; for (let d = 1; d <= st.d; d++) ds.push(d);
    const series = ["minimax", "worst", "alpha", "model", "guess", "perfect"].map(k => ({ v: ds.map(d => (k === "minimax" ? CS.search(st.tree, "minimax", { depth: d }) : CS.search(st.tree, "alphabeta", { depth: d, order: k })).leaves), x: ds, colour: css(OCOL[k]), label: ONAME[k].replace("α-β, ", ""), dash: k === "perfect" ? [5, 4] : [] }));
    X.chart($("lk-depth"), series, { h: 250, log: true, xlabel: "moves ahead d", fmt: v => String(Math.round(Math.pow(10, v))) });
    $("lk-depth").setAttribute("aria-label", "Lines scored against moves ahead, log scale, for minimax and five move orders.");
  }

  // ----------------------------------------------------------------------------------------------- new settings
  async function rebuild() {
    const prompt = $("lk-prompt").value || look.prompt, b = +$("lk-b").value, d = +$("lk-d").value, key = $("lk-model").value;
    const ids = Array.from(D.enc(prompt)); if (!ids.length) return;
    const need = (Math.pow(b, d) - 1) / (b - 1);
    if (Math.pow(b, d) > 256) { $("lk-status").textContent = `${b} choices for ${d} moves makes ${Math.pow(b, d).toLocaleString("en")} lines, too many to draw. Pick fewer choices or moves.`; return; }
    stop(); $("lk-status").textContent = `Asking the model for ${need} next-character spreads…`; await new Promise(r => setTimeout(r, 30));
    const m = X.model(key), next = nextOf(m), t0 = performance.now(); let k = 0;
    C.G.record(() => null);
    // grow the tree a level at a time so the page stays responsive
    const tree = CS.build(ids2 => { k++; return next(ids2); }, ids, b, d);
    C.G.record(() => null);
    st.tree = tree; st.prompt = prompt; st.b = b; st.d = d; st.model = key;
    $("lk-status").textContent = `${key === "c100_0" ? "Centurion-100 twin" : "Centurion-20"} grew a tree of ${tree.nodes.length.toLocaleString("en")} nodes with ${k} model calls in ${((performance.now() - t0) / 1000).toFixed(1)} s.`;
    draw();
  }
  let pending = null; const later = () => { clearTimeout(pending); pending = setTimeout(rebuild, 350); };
  ["lk-b", "lk-d", "lk-model"].forEach(id => $(id).addEventListener("change", later));
  $("lk-prompt").addEventListener("change", later);
  $("lk-order").addEventListener("change", () => { st.order = $("lk-order").value; draw(); });
  document.querySelectorAll("#look [data-alg]").forEach(b => b.addEventListener("click", () => {
    st.alg = b.dataset.alg; document.querySelectorAll("#look [data-alg]").forEach(x => x.setAttribute("aria-checked", String(x === b)));
    $("lk-order").disabled = st.alg !== "alphabeta"; draw();
  }));
  $("lk-play").addEventListener("click", play);
  $("lk-step").addEventListener("click", () => { stop(); if (st.i >= st.res.events.length) reset(); stepOnce(); });
  $("lk-end").addEventListener("click", () => { stop(); end(); });

  // ---------------------------------------------------------------------------------------------- pruning lab
  function pruneChart() {
    const rows = look.prune, cols = { global: "--k-tap", matrix: "--k-sliding", random: "--k-verifier" }, name = { global: "smallest overall", matrix: "smallest per matrix", random: "at random" };
    X.chart($("lk-prune"), rows.map(r => ({ v: r.pts.map(p => p.loss), x: r.pts.map(p => 100 * p.fr), colour: css(cols[r.how]), label: name[r.how], dash: r.how === "random" ? [5, 4] : [] })), { h: 260, xlabel: "% of layer weights cut", zero: false });
    $("lk-prune").setAttribute("aria-label", "Held-out loss against share of weights cut: " + rows.map(r => `${name[r.how]}: ` + r.pts.map(p => `${Math.round(100 * p.fr)}% ${p.loss.toFixed(3)}`).join(", ")).join("; "));
  }
  let matP = null;
  function matDraw(mask, p = 1) {
    const cv = $("lk-mat"), M = matP; if (!M) return;
    const [R, Cn] = M.shape, cw = Math.max(3, Math.floor((cv.clientWidth || 420) / Cn)), H = R * cw, { g, W } = X.fit(cv, H); g.clearRect(0, 0, W, H);
    const mx = Math.max(...Array.from(M.data, Math.abs)) || 1;
    for (let i = 0; i < R; i++) for (let j = 0; j < Cn; j++) {
      const v = M.data[i * Cn + j], off = mask && mask[i * Cn + j];
      g.fillStyle = X.heat(v, mx); g.fillRect(j * cw, i * cw, cw - 0.5, cw - 0.5);
      if (off && p > 0) { g.fillStyle = `rgba(0,0,0,${0.78 * p})`; g.fillRect(j * cw, i * cw, cw - 0.5, cw - 0.5); }
    }
  }
  function matInit() { const m = X.model("c100_0"), p = m.named.find(q => q.name === "L1.att.in"); if (!p) return; matP = { shape: p.shape, data: Float32Array.from(p.data) }; $("lk-mat-cap").textContent = `Layer 1's attention input matrix (${p.shape[0]} × ${p.shape[1]}): every weight a cell, cut ones go dark`; matDraw(null); }
  const frac = $("lk-frac"); frac.oninput = () => ($("lk-frac-o").textContent = Math.round(100 * frac.value) + "%");
  $("lk-cut").addEventListener("click", () => {
    $("lk-cut-s").textContent = "Cutting and measuring on 16 held-out windows…";
    setTimeout(() => {
      const t0 = performance.now(), m = C.clone(X.model("c100_0")), fr = +frac.value, how = $("lk-how").value, r = CS.prune(m, fr, how), ev = m.evaluate(D, { n: 16 });
      const p = m.named.find(q => q.name === "L1.att.in"), mask = p ? Array.from(p.data, v => v === 0) : null;
      if (mask) { MO && MO.on() ? MO.tween(q => matDraw(mask, q), { duration: 800 }) : matDraw(mask, 1); }
      const base = look.prune[0].pts[0];
      $("lk-cut-s").innerHTML = `${r.zeroed.toLocaleString("en")} of ${r.total.toLocaleString("en")} layer weights cut (${how === "global" ? "smallest overall" : how === "matrix" ? "smallest in each matrix" : "at random"}): held-out loss <b>${f(ev.loss, 3)}</b> (uncut ${f(base.loss, 3)}), ${(100 * ev.acc).toFixed(1)}% right. ${((performance.now() - t0) / 1000).toFixed(1)} s.`;
    }, 30);
  });

  // ------------------------------------------------------------------------------------------------------ start
  draw(); pruneChart();
  const io = new IntersectionObserver(es => { if (es.some(e => e.isIntersecting)) { io.disconnect(); matInit(); } }, { rootMargin: "300px" });
  io.observe($("lk-mat"));
  root.addEventListener("cx-theme", () => { const i = st.i; draw(); if (i) { reset(); for (let k = 0; k < i; k++) apply(st.res.events[k]); st.i = i; counts(); if (i >= st.res.events.length) finish(); } pruneChart(); matDraw(null); });
  root.CXLOOK = { st, rebuild, end };
})(window);
