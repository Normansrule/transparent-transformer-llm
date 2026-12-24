/* Concept C - the living textbook: one lesson (attention) taught five ways, every number live from the lesson model.
   The per-head tensors (Q, K, V, scores, weights, output) are recomputed here from the trace and checked against
   the engine's own attention maps and head outputs; the Inspector shows those gaps. */
(function () {
  "use strict";
  const $ = s => document.querySelector(s), I = window.Inspector, T_ = window.Trace;
  const K = (s, el, display) => window.katex ? katex.render(s, el, { throwOnError: false, strict: "ignore", displayMode: !!display }) : (el.textContent = s);
  const fmt = (v, d = 3) => T_.fmt(v, d), show = I.show, esc = I.esc;
  document.querySelectorAll(".k[data-tex]").forEach(el => K(el.dataset.tex, el));

  let tr, check, T, HD, D, ins, heads = {};
  function load(prompt) {
    tr = T_.run(prompt); check = T_.verify(tr); T = tr.T; HD = tr.HD; D = tr.D; heads = {};
    if (ins) ins.el.remove();
    ins = I.create(tr, { verify: check });
  }
  load("What is the weather in Los Angeles?");
  let l = 0, h = 0, qi = T - 1, step = 0;

  // ---------------------------------------------------------- per-head tensors, recomputed and verified
  function head(l, h) {
    const key = l + "." + h; if (heads[key]) return heads[key];
    const p = `L${l}.`, part = id => { const src = tr.byId[p + id].data, o = new Float64Array(T * HD); for (let t = 0; t < T; t++) for (let k = 0; k < HD; k++) o[t * HD + k] = src[t * D + h * HD + k]; return o; };
    const Q = part("Q"), Kk = part("K"), V = part("V"), S = new Float64Array(T * T), A = new Float64Array(T * T), Z = new Float64Array(T * HD);
    for (let i = 0; i < T; i++) {
      let mx = -Infinity;
      for (let j = 0; j < T; j++) { let s = 0; for (let k = 0; k < HD; k++) s += Q[i * HD + k] * Kk[j * HD + k]; S[i * T + j] = s / Math.sqrt(HD); if (j <= i) mx = Math.max(mx, S[i * T + j]); }
      let z = 0; for (let j = 0; j <= i; j++) { A[i * T + j] = Math.exp(S[i * T + j] - mx); z += A[i * T + j]; }
      for (let j = 0; j <= i; j++) { A[i * T + j] /= z; for (let k = 0; k < HD; k++) Z[i * HD + k] += A[i * T + j] * V[j * HD + k]; }
    }
    const ref = tr.byId[`${p}A${h}`].data, zr = tr.byId[p + "heads"].data; let gA = 0, gZ = 0;
    for (let k = 0; k < T * T; k++) gA = Math.max(gA, Math.abs(A[k] - ref[k]));
    for (let t = 0; t < T; t++) for (let k = 0; k < HD; k++) gZ = Math.max(gZ, Math.abs(Z[t * HD + k] - zr[t * D + h * HD + k]));
    // register them as Inspector ops so every step can be opened
    const pieces = tr.pieces, cols16 = null, sub = `^{(${h})}`;
    const reg = (id, label, data, shape, eq, note, from, gap) => {
      if (tr.byId[id]) return; const op = { id, stage: "attention", layer: l, head: h, label, shape, data: Float32Array.from(data), eq, note, from, rows: pieces, cols: shape[1] === T ? pieces : cols16 };
      tr.ops.push(op); tr.byId[id] = op; if (gap !== undefined) check.perOp[id] = gap;
    };
    reg(`${p}Q${h}`, `Queries, head ${h} (block ${l})`, Q, [T, HD], `Q${sub} = \\hat{X} W_Q${sub}`, `Columns ${h * HD} to ${h * HD + HD - 1} of Q.`, [p + "Q"]);
    reg(`${p}K${h}`, `Keys, head ${h} (block ${l})`, Kk, [T, HD], `K${sub} = \\hat{X} W_K${sub}`, `Columns ${h * HD} to ${h * HD + HD - 1} of K.`, [p + "K"]);
    reg(`${p}V${h}`, `Values, head ${h} (block ${l})`, V, [T, HD], `V${sub} = \\hat{X} W_V${sub}`, `Columns ${h * HD} to ${h * HD + HD - 1} of V.`, [p + "V"]);
    reg(`${p}S${h}`, `Scores, head ${h} (block ${l})`, S, [T, T], `S = \\frac{Q${sub} {K${sub}}^{\\top}}{\\sqrt{d_k}}`, "Before the mask: every pair, including the future.", [`${p}Q${h}`, `${p}K${h}`]);
    reg(`${p}Z${h}`, `Head output, head ${h} (block ${l})`, Z, [T, HD], `Z${sub} = A${sub} V${sub}`, "Each row is a weighted average of the value rows.", [`${p}A${h}`, `${p}V${h}`], gZ);
    return (heads[key] = { Q, K: Kk, V, S, A, Z, gA, gZ });
  }

  // ---------------------------------------------------------- picture: matrix + arcs
  function matrix() {
    const op = tr.byId[`L${l}.A${h}`], col = I.colour(op), hd = head(l, h);
    let html = `<div class="mx" style="grid-template-columns:auto repeat(${T}, minmax(0,1fr))"><span></span>${tr.pieces.map(p => `<span class="cl">${show(p)}</span>`).join("")}`;
    for (let i = 0; i < T; i++) {
      html += `<button type="button" class="rl${i === qi ? " row-on" : ""}" data-i="${i}" style="border:0;background:none;cursor:pointer;font:inherit;color:inherit" aria-pressed="${i === qi}" aria-label="Follow ${esc(tr.pieces[i])}">${show(tr.pieces[i])}</button>`;
      for (let j = 0; j < T; j++) {
        if (j > i) { html += `<span class="c m${i === qi ? " row-on" : ""}" data-i="${i}" data-j="${j}"></span>`; continue; }
        const c = col(hd.A[i * T + j]);
        html += `<span class="c${i === qi ? " row-on" : ""}" data-i="${i}" data-j="${j}" style="background:rgb(${c})"></span>`;
      }
    }
    html += `</div><div class="mx-read" aria-live="polite">Point at a square to read its weight.</div>`;
    const box = $("#matrix"); box.innerHTML = html;
    box.querySelectorAll(".rl").forEach(b => b.addEventListener("click", () => setQ(+b.dataset.i)));
    box.querySelectorAll(".c").forEach(c => {
      c.addEventListener("pointerenter", () => { const i = +c.dataset.i, j = +c.dataset.j; box.querySelector(".mx-read").innerHTML = j > i ? `${show(tr.pieces[i])} cannot see ${show(tr.pieces[j])}: it comes later` : `${show(tr.pieces[i])} \u2192 ${show(tr.pieces[j])}: <b style="color:var(--ink)">${(hd.A[i * T + j] * 100).toFixed(2)}%</b>`; });
      c.addEventListener("click", () => setQ(+c.dataset.i));
    });
  }
  function arcs() {
    const hd = head(l, h), svg = $("#arcs"), rowH = 26, W = 380, H = T * rowH + 10, xl = 118, xr = W - 118;
    let g = "";
    for (let j = 0; j < T; j++) {
      const y = 14 + j * rowH;
      g += `<text x="${xl - 8}" y="${y + 4}" text-anchor="end">${show(tr.pieces[j])}</text>`;
      g += `<text x="${xr + 8}" y="${y + 4}" class="${j === qi ? "q" : ""}">${show(tr.pieces[j])}</text>`;
    }
    const yq = 14 + qi * rowH;
    const ord = [...Array(qi + 1).keys()].sort((a, b) => hd.A[qi * T + a] - hd.A[qi * T + b]);
    for (const j of ord) {
      const a = hd.A[qi * T + j], y = 14 + j * rowH;
      g += `<path d="M${xr} ${yq} C ${(xl + xr) / 2} ${yq}, ${(xl + xr) / 2} ${y}, ${xl} ${y}" stroke-width="${(0.6 + 11 * a).toFixed(2)}" stroke-opacity="${(0.18 + 0.82 * Math.sqrt(a)).toFixed(2)}"/>`;
      if (a >= 0.05) g += `<text class="pct" x="${xl + 6}" y="${y - 5}">${(a * 100).toFixed(0)}%</text>`;
    }
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`); svg.innerHTML = g;
    const best = [...Array(qi + 1).keys()].sort((a, b) => hd.A[qi * T + b] - hd.A[qi * T + a]);
    const cap = `Block ${l}, head ${h}: ${show(tr.pieces[qi])} puts ${(hd.A[qi * T + best[0]] * 100).toFixed(0)}% of its attention on ${show(tr.pieces[best[0]])}${best[1] !== undefined ? ` and ${(hd.A[qi * T + best[1]] * 100).toFixed(0)}% on ${show(tr.pieces[best[1]])}` : ""}.`;
    $("#arcs-cap").innerHTML = cap;
  }

  // ---------------------------------------------------------- math stepper
  const STEPS = () => [
    { tex: "\\hat{X} = \\mathrm{LN}(X)", shape: `${T}\u00d7${D}`, why: "Layer norm: each row rescaled to mean 0 and spread 1, then by learned \u03b3 and \u03b2.", op: `L${l}.ln1` },
    { tex: `Q = \\hat{X}\\, W_Q^{(${h})}`, shape: `${T}\u00d7${HD}`, why: "Each token's question. This head reads 16 of the 64 query columns.", op: `L${l}.Q${h}` },
    { tex: `K = \\hat{X}\\, W_K^{(${h})}, \\quad V = \\hat{X}\\, W_V^{(${h})}`, shape: `${T}\u00d7${HD} each`, why: "Each token's label, and what it hands over if chosen.", op: `L${l}.K${h}` },
    { tex: "S = \\frac{Q K^{\\top}}{\\sqrt{d_k}}", shape: `${T}\u00d7${T}`, why: "Every query dotted with every key. Dividing by \u221a16 = 4 keeps the scores from growing with the dimension.", op: `L${l}.S${h}` },
    { tex: "S_{ij} \\leftarrow -\\infty \\;\\; \\text{for } j > i", shape: `${T}\u00d7${T}`, why: "The causal mask: a token may not look at anything after it.", op: `L${l}.S${h}`, masked: true },
    { tex: "A_{ij} = \\frac{e^{S_{ij}}}{\\sum_{j' \\le i} e^{S_{ij'}}}", shape: `${T}\u00d7${T}`, why: "Softmax along each row: weights between 0 and 1 that sum to 1. Since e\u207b\u221e = 0, the future gets exactly zero.", op: `L${l}.A${h}` },
    { tex: "Z = A\\, V", shape: `${T}\u00d7${HD}`, why: "Each token's output is a blend of value rows, mixed by its weights.", op: `L${l}.Z${h}` },
    { tex: "x' = x + \\big[Z^{(0)} \\,|\\, \\cdots \\,|\\, Z^{(3)}\\big] W_O", shape: `${T}\u00d7${D}`, why: "The four heads side by side, projected back to 64 features and added to the stream.", op: `L${l}.attn_out` },
  ];
  function stepsList() {
    const ol = $("#steps"); ol.innerHTML = "";
    STEPS().forEach((s, k) => {
      const li = document.createElement("li");
      li.innerHTML = `<button type="button" class="sb"><span class="eq"></span><span class="why">${s.why}<span class="shape">${s.shape}</span></span></button>`;
      K(s.tex, li.querySelector(".eq"), true);
      li.querySelector(".sb").addEventListener("click", () => setStep(k));
      ol.append(li);
    });
    setStep(step);
  }
  function setStep(k) {
    const S = STEPS(); step = Math.max(0, Math.min(S.length - 1, k));
    $("#steps").querySelectorAll("li").forEach((li, i) => i === step ? li.setAttribute("aria-current", "step") : li.removeAttribute("aria-current"));
    $("#step-n").textContent = `Step ${step + 1} of ${S.length}`;
    $("#prev").disabled = step === 0; $("#next").disabled = step === S.length - 1;
    const s = S[step], op = tr.byId[s.op], g = I.grid(op), box = $("#step-mat");
    let draw = op;
    if (s.op.includes(".S") && !s.masked) draw = Object.assign({}, op, { id: op.id + "raw", _scale: undefined });
    const cv = document.createElement("canvas"); I.heat(cv, s.masked ? Object.assign({}, op, { id: `L${l}.A${h}`, data: op.data, _scale: { signed: true, s: I.scaleOf(op).s, masked: true } }) : draw);
    const rh = Math.max(12, Math.min(20, Math.floor(260 / g.rows)));
    cv.style.height = g.rows * rh + "px"; cv.setAttribute("role", "img"); cv.setAttribute("aria-label", `${op.label}, ${g.rows} by ${g.cols}`);
    box.innerHTML = `<div style="display:grid;grid-template-columns:auto 1fr;gap:6px"><div class="lbls" style="grid-template-rows:repeat(${g.rows},${rh}px)">${tr.pieces.map(p => `<span style="text-align:right;white-space:pre;align-self:center">${show(p)}</span>`).join("")}</div><div class="cv"></div></div>`;
    box.querySelector(".cv").append(cv);
    $("#step-cap").innerHTML = `${esc(op.label)}${s.masked ? ", with the mask" : ""}, ${op.shape.join(" \u00d7 ")}. <button type="button" id="open-step">Open every value in the Tensor Inspector</button>`;
    $("#open-step").addEventListener("click", e => ins.open(s.op, e.currentTarget));
  }

  // ---------------------------------------------------------- by hand
  function hand() {
    const hd = head(l, h), i = qi, rows = [];
    let mx = -Infinity; for (let j = 0; j <= i; j++) mx = Math.max(mx, hd.S[i * T + j]);
    let se = 0; const e = [];
    for (let j = 0; j < T; j++) { const dot = hd.S[i * T + j] * Math.sqrt(HD); if (j <= i) { e[j] = Math.exp(hd.S[i * T + j] - mx); se += e[j]; } rows.push({ j, dot, s: hd.S[i * T + j] }); }
    const box = $("#hand");
    box.innerHTML = `<div class="ask" role="group" aria-label="Which token is asking"><span>Asking token:</span>${tr.pieces.map((p, k) => `<button type="button" data-i="${k}" aria-pressed="${k === i}">${show(p)}</button>`).join("")}</div>
      <div><span class="k" data-t="q_{${i}} \\in \\mathbb{R}^{16}"></span> (the query row, all 16 numbers):</div>
      <div class="qvec">${Array.from(hd.Q.slice(i * HD, i * HD + HD), v => `<span>${fmt(v)}</span>`).join("")}</div>
      <div class="tbl-wrap"><table><thead><tr><th>Token <span class="k" data-t="j"></span></th><th><span class="sr-only">q i dot k j</span><span class="k" data-t="q_i \\cdot k_j" aria-hidden="true"></span></th><th><span class="sr-only">score S i j, the dot product divided by 4</span><span class="k" data-t="S_{ij} = \\tfrac{q_i \\cdot k_j}{4}" aria-hidden="true"></span></th><th><span class="sr-only">e to the power S i j minus the row maximum</span><span class="k" data-t="e^{S_{ij} - \\max}" aria-hidden="true"></span></th><th><span class="sr-only">weight A i j</span><span class="k" data-t="A_{ij}" aria-hidden="true"></span></th></tr></thead><tbody>
      ${rows.map(r => r.j > i ? `<tr class="masked"><td>${show(tr.pieces[r.j])}</td><td>${fmt(r.dot, 4)}</td><td>masked</td><td>0</td><td>0</td></tr>` :
        `<tr><td>${show(tr.pieces[r.j])}</td><td>${fmt(r.dot, 4)}</td><td>${fmt(r.s, 4)}</td><td>${fmt(e[r.j], 4)}</td><td class="w">${fmt(e[r.j] / se, 4)}<i style="transform:scaleX(${(e[r.j] / se).toFixed(4)})"></i></td></tr>`).join("")}
      <tr class="sum"><td>sum</td><td></td><td></td><td>${fmt(se, 4)}</td><td>${fmt(rows.slice(0, i + 1).reduce((a, r) => a + e[r.j] / se, 0), 4)}</td></tr></tbody></table></div>
      <div class="out"><div>Output for this row, <span class="k" data-t="z_{${i}} = \\textstyle\\sum_{j \\le ${i}} A_{${i}j}\\, v_j"></span>:</div>
      <div class="qvec">${Array.from(hd.Z.slice(i * HD, i * HD + HD), v => `<span>${fmt(v)}</span>`).join("")}</div>
      <div class="ok"><svg class="icon" viewBox="0 0 24 24" aria-hidden="true"><path d="M4 12.5l5 5L20 6.5"/></svg><span>Matches the model: largest difference over this head's weights <span class="num">${hd.gA.toExponential(1)}</span>, over its outputs <span class="num">${hd.gZ.toExponential(1)}</span>.</span></div></div>`;
    box.querySelectorAll(".k[data-t]").forEach(el => K(el.dataset.t, el));
    box.querySelectorAll(".ask button").forEach(b => b.addEventListener("click", () => setQ(+b.dataset.i)));
    $("#q-name").textContent = show(tr.pieces[i]).replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/&amp;/g, "&"); $("#q-l").textContent = l; $("#q-h").textContent = h;
  }

  // ---------------------------------------------------------- try it
  function tryIt() {
    const hd = head(l, h), i = qi, lam = +$("#lam").value, open = $("#nomask").checked, n = open ? T : i + 1;
    $("#lam-v").textContent = lam.toFixed(2);
    const base = Array.from({ length: T }, (_, j) => (j <= i ? hd.A[i * T + j] : 0));
    const s = Array.from({ length: n }, (_, j) => lam * hd.S[i * T + j]), m = Math.max(...s), e = s.map(v => Math.exp(v - m)), z = e.reduce((a, b) => a + b, 0), p = e.map(v => v / z);
    let out = `<div class="r head"><span>Token</span><span>New weight, real one in grey</span><span style="text-align:right">new</span><span style="text-align:right">real</span></div>`;
    for (let j = 0; j < T; j++) {
      const pj = p[j] ?? 0;
      out += `<div class="r"><span style="white-space:pre">${show(tr.pieces[j])}</span><span class="cell" style="height:10px"><span class="ghost" style="transform:scaleX(${base[j].toFixed(4)});transform-origin:left"></span><span class="bar" style="transform:scaleX(${pj.toFixed(4)});opacity:.85"></span></span><span class="p">${(pj * 100).toFixed(1)}%</span><span class="p d">${(base[j] * 100).toFixed(1)}%</span></div>`;
    }
    const top = Math.max(...p), real = Math.max(...base);
    let note;
    if (open && i === T - 1) note = `${show(tr.pieces[i])} is the last token, so there is no future to leak. Pick an earlier asking token above to see the mask matter.`;
    else if (open) note = `Without the mask, ${show(tr.pieces[i])} can see ${T - 1 - i} later token${T - 1 - i === 1 ? "" : "s"}, which get ${(p.slice(i + 1).reduce((a, b) => a + b, 0) * 100).toFixed(1)}% of the weight. During training that would be cheating: the answer would be visible.`;
    else if (lam === 0) note = `All scores are 0, so every allowed token gets exactly 1/${n} = ${(100 / n).toFixed(1)}%. Attention becomes a plain average.`;
    else if (lam > 1) note = `The largest weight goes from ${(real * 100).toFixed(1)}% to ${(top * 100).toFixed(1)}%. Bigger scores make softmax pick one winner; when it saturates near 100%, its gradient is close to zero and learning stalls. That is why the scores are divided by \u221ad\u2096.`;
    else if (lam < 1) note = `Smaller scores flatten the weights: the largest goes from ${(real * 100).toFixed(1)}% to ${(top * 100).toFixed(1)}%.`;
    else note = "This is the real model. Drag the slider.";
    $("#try-out").innerHTML = out + `<p class="note">${note}</p>`;
  }

  // ---------------------------------------------------------- quiz
  const QUIZ = [
    { q: "Why are the scores divided by \u221ad\u2096 before the softmax?", a: ["To keep the scores from growing with the dimension, so softmax does not saturate", "So that each row of weights sums to 1", "To hide the future tokens", "To make the computation faster"], ok: 0,
      why: "If the parts of q and k are independent with mean 0 and variance 1, their dot product has variance d\u2096 (Vaswani et al. 2017, footnote 4). Dividing by \u221ad\u2096 brings it back to about 1. Softmax makes the rows sum to 1; the mask hides the future." },
    { q: "Row i of the attention weights A adds up to\u2026", a: ["1", "d\u2096", "The number of tokens before i", "It depends on the sentence"], ok: 0, why: "Softmax divides by the row total, so every row sums to exactly 1 (check the sum line in By hand)." },
    { q: "With the causal mask, which tokens can the token at position 4 attend to?", a: ["Positions 0 to 4", "Only position 4", "All 11 positions", "Positions 5 to 10"], ok: 0, why: "Position i sees itself and everything before it: j \u2264 i. Masked scores become \u2212\u221e and e\u207b\u221e = 0." },
  ];
  function quiz() {
    $("#quiz").innerHTML = QUIZ.map((q, n) => `<div class="qz"><fieldset><legend>${n + 1}. ${q.q}</legend>${q.a.map((a, k) => `<label><input type="radio" name="q${n}" value="${k}"><span>${a}</span></label>`).join("")}</fieldset><p class="fb" aria-live="polite"></p></div>`).join("");
    $("#quiz").querySelectorAll(".qz").forEach((box, n) => box.addEventListener("change", e => {
      const k = +e.target.value, right = k === QUIZ[n].ok;
      box.querySelectorAll("label").forEach((lb, i) => { lb.classList.toggle("right", i === QUIZ[n].ok && right); lb.classList.toggle("wrong", i === k && !right); });
      box.querySelector(".fb").innerHTML = `<b>${right ? "Right." : "Not quite."}</b> ${QUIZ[n].why}`;
    }));
  }

  // ---------------------------------------------------------- wiring
  function setQ(i) { qi = i; matrix(); arcs(); hand(); tryIt(); }
  function all() { head(l, h); matrix(); arcs(); stepsList(); hand(); tryIt(); }
  document.querySelectorAll("[data-l]").forEach(b => b.addEventListener("click", () => { l = +b.dataset.l; document.querySelectorAll("[data-l]").forEach(x => x.setAttribute("aria-pressed", String(x === b))); all(); }));
  document.querySelectorAll("[data-h]").forEach(b => b.addEventListener("click", () => { h = +b.dataset.h; document.querySelectorAll("[data-h]").forEach(x => x.setAttribute("aria-pressed", String(x === b))); all(); }));
  $("#prev").addEventListener("click", () => setStep(step - 1));
  $("#next").addEventListener("click", () => setStep(step + 1));
  $("#steps").addEventListener("keydown", e => { if (e.key === "ArrowDown" || e.key === "ArrowRight") { e.preventDefault(); setStep(step + 1); $("#steps").children[step].querySelector(".sb").focus(); } if (e.key === "ArrowUp" || e.key === "ArrowLeft") { e.preventDefault(); setStep(step - 1); $("#steps").children[step].querySelector(".sb").focus(); } });
  $("#lam").addEventListener("input", tryIt); $("#nomask").addEventListener("change", tryIt);

  const themeBtn = $("#theme"), root = document.documentElement;
  const isDark = () => root.dataset.theme === "dark" || (root.dataset.theme !== "light" && matchMedia("(prefers-color-scheme: dark)").matches);
  const label = () => themeBtn.setAttribute("aria-label", isDark() ? "Switch to light mode" : "Switch to dark mode");
  themeBtn.addEventListener("click", () => {
    root.dataset.theme = isDark() ? "light" : "dark"; try { localStorage.setItem("tt-theme", root.dataset.theme); } catch (e) {}
    label(); I.resetPalette(); tr.ops.forEach(o => { delete o._scale; }); all();
  });
  label();

  const links = document.querySelectorAll(".angles a");
  const io = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting) links.forEach(a => a.classList.toggle("on", a.getAttribute("href") === "#" + e.target.id)); }), { rootMargin: "-30% 0px -60% 0px" });
  document.querySelectorAll(".lesson > section[id]").forEach(s => io.observe(s));
  // ---------------------------------------------------------- your own sentence
  $("#own").addEventListener("submit", e => {
    e.preventDefault(); const p = $("#own-in").value.trim();
    if (!p) { $("#own-status").textContent = "Type a sentence first."; return; }
    load(p); qi = T - 1; all();
    $("#own-status").textContent = `${T} tokens. Every map, step, table and try-it below now uses your sentence; largest gap between the two implementations ${check.worst.toExponential(1)}.`;
  });

  // ---------------------------------------------------------- notation: tooltips and the symbol list, from design/notation.json
  const N = window.NOTATION || {}, tip = document.createElement("div");
  tip.className = "symtip"; tip.setAttribute("role", "tooltip"); tip.id = "symtip"; tip.hidden = true; document.body.append(tip);
  function showSym(el) {
    const n = N[el.dataset.sym]; if (!n) return;
    tip.innerHTML = `<b></b>${esc(n.meaning)}${n.value ? `<span class="v">In the lesson model: ${esc(n.value)}</span>` : ""}${n.code ? `<span class="v">In the code: ${esc(n.code)}</span>` : ""}`;
    K(n.tex, tip.querySelector("b"));
    tip.hidden = false;
    const r = el.getBoundingClientRect();
    tip.style.left = Math.max(8, Math.min(innerWidth - 316, r.left + scrollX)) + "px"; tip.style.top = (r.bottom + scrollY + 8) + "px";
    el.setAttribute("aria-describedby", "symtip");
  }
  const hideSym = el => { tip.hidden = true; el && el.removeAttribute("aria-describedby"); };
  function wireSyms(root) {
    root.querySelectorAll(".k[data-sym]").forEach(el => {
      if (el.dataset.wired) return; el.dataset.wired = 1; el.tabIndex = 0;
      el.addEventListener("mouseenter", () => showSym(el)); el.addEventListener("mouseleave", () => hideSym(el));
      el.addEventListener("focus", () => showSym(el)); el.addEventListener("blur", () => hideSym(el));
    });
  }
  addEventListener("keydown", e => { if (e.key === "Escape") hideSym(document.activeElement); });
  const USED = ["T", "d", "H", "d_k", "X", "Q", "K", "V", "S", "M", "A", "Z", "W_QKVO", "tau"];
  $("#syms").innerHTML = USED.filter(k => N[k]).map(k => `<dt><span class="k" data-sym="${k}" data-t="${esc(N[k].tex.split(/=|\\in/)[0].trim())}"></span></dt><dd>${esc(N[k].meaning.split(/[:;(]/)[0].trim())}</dd>`).join("");
  document.querySelectorAll("#syms .k").forEach(el => K(el.dataset.t, el));
  wireSyms(document);

  quiz(); all();
  window.__tb = { head, setStep, setQ, load };
})();
