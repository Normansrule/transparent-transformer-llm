/* Track C: every step of a network. One iris flower goes through 4 -> 4 -> 3 -> 3 (softmax): the forward pass layer by
   layer with the activation chosen for each hidden layer, the loss, the backward pass layer by layer, one gradient
   descent step, a step on all 120 flowers, then stochastic gradient descent in minibatches. Every number comes from
   js/netmath.js, the twin of transparent_transformer/net_steps.py. */
(function () {
  "use strict";
  const $ = s => document.querySelector(s), $$ = s => Array.from(document.querySelectorAll(s));
  const N = window.NETMATH, M = window.MUI, X = JSON.parse($("#ns-data").textContent);
  const D = N.standardize(X.rows), P0 = N.init(), FEAT = X.features, SPEC = X.species;
  const LR = X.lr_gd, LR_SGD = X.lr_sgd, BATCH = X.batch, EPOCHS = X.epochs;
  const { f, tf, tn } = M;
  const S = { acts: ["tanh", "relu"], ex: X.example, j: 0 };
  const sub = ["₁", "₂", "₃", "₄"];
  const pm = (A, d = 3) => `\\begin{bmatrix}${(Array.isArray(A[0]) ? A : [A]).map(r => r.map(v => tn(v, d)).join(" & ")).join(" \\\\ ")}\\end{bmatrix}`;
  const ACT_TEX = {
    sigmoid: [String.raw`\sigma(z) = \frac{1}{1+e^{-z}}`, String.raw`\sigma'(z) = a(1-a)`],
    tanh: [String.raw`\tanh(z) = \frac{e^{z}-e^{-z}}{e^{z}+e^{-z}}`, String.raw`\tanh'(z) = 1 - a^2`],
    relu: [String.raw`\mathrm{ReLU}(z) = \max(0, z)`, String.raw`\mathrm{ReLU}'(z) = \begin{cases}1 & z>0\\ 0 & z \le 0\end{cases}`],
    leaky: [String.raw`\mathrm{leaky}(z) = \begin{cases}z & z>0\\ 0.01\,z & z \le 0\end{cases}`, String.raw`\mathrm{leaky}'(z) = \begin{cases}1 & z>0\\ 0.01 & z \le 0\end{cases}`],
  };
  const fname = k => N.NAMES[k];

  // everything the walk shows, for the chosen flower and activations
  let R = null;
  function compute() {
    const x = D.train.x[S.ex], y = D.train.y[S.ex], F = N.forward(P0, x, S.acts), g = N.backward(P0, F, y, S.acts), P1 = N.step(P0, g, LR);
    const F1 = N.forward(P1, x, S.acts);
    const Fa = N.forward(P0, D.train.x, S.acts), ga = N.backward(P0, Fa, D.train.y, S.acts), Pa = N.step(P0, ga, LR);
    R = { x, y, F, g, P1, F1, loss: N.loss(F, y), loss1: N.loss(F1, y), ga, Pa, lossAll: N.loss(Fa, D.train.y), lossAll1: N.loss(N.forward(Pa, D.train.x, S.acts), D.train.y) };
  }

  // ------------------------------------------------------------------ the network graph
  const COLS = [70, 255, 440, 625], LAYER_N = N.SIZES;
  const nodeY = (l, i) => { const n = LAYER_N[l], gap = 78; return 205 + (i - (n - 1) / 2) * gap; };
  const BIAS_Y = 40;
  function graph(k, P = P0, opts = {}) {
    const st = STEPS[k], svg = $("#ns-graph");
    const css = M.css, ink = css("--ink"), ink2 = css("--ink-2"), bg = css("--bg"), neg = css("--neg"), pos = css("--pos"), acc = css("--accent"), line = css("--line-strong");
    const F = opts.F || R.F, back = st.dir === "back", active = st.layer;     // layer index 1..3 whose weights are in play
    let s = `<defs><marker id="ns-arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="${acc}"/></marker></defs>`;
    const maxW = Math.max(...["W1", "W2", "W3"].flatMap(w => P[w].flat().map(Math.abs)));
    for (let l = 0; l < 3; l++) {
      const W = P["W" + (l + 1)], b = P["b" + (l + 1)], on = active === l + 1 || active === "all";
      for (let i = 0; i < LAYER_N[l]; i++) for (let j = 0; j < LAYER_N[l + 1]; j++) {
        const v = W[i][j], x1 = COLS[l] + 26, y1 = nodeY(l, i), x2 = COLS[l + 1] - 26, y2 = nodeY(l + 1, j);
        const hot = on && (S.j === j || active === "all" || st.allEdges);
        s += `<line class="ns-e${on ? (back ? " flow back" : " flow") : ""}" x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${v < 0 ? neg : pos}" stroke-width="${(0.6 + 4.2 * Math.abs(v) / maxW).toFixed(2)}" stroke-opacity="${on ? (hot ? 0.95 : 0.5) : 0.18}"><title>weight from ${l ? "layer " + l + " neuron " + (i + 1) : FEAT[i]} to ${l === 2 ? "output " + SPEC[j] : "layer " + (l + 1) + " neuron " + (j + 1)}: ${f(v)}</title></line>`;
      }
      // the bias: a constant 1 feeding every neuron of the next layer through its bias weight
      const bx = (COLS[l] + COLS[l + 1]) / 2 - 20;
      for (let j = 0; j < LAYER_N[l + 1]; j++) s += `<line x1="${bx}" y1="${BIAS_Y + 12}" x2="${COLS[l + 1] - 26}" y2="${nodeY(l + 1, j)}" stroke="${b[j] < 0 ? neg : pos}" stroke-width="1.2" stroke-dasharray="3 3" stroke-opacity="${on ? 0.75 : 0.18}"><title>bias of ${l === 2 ? SPEC[j] : "layer " + (l + 1) + " neuron " + (j + 1)}: ${f(b[j])}</title></line>`;
      s += `<g class="ns-bias"><rect x="${bx - 17}" y="${BIAS_Y - 12}" width="34" height="24" rx="12" fill="${bg}" stroke="${on ? ink : line}"/><text x="${bx}" y="${BIAS_Y + 4}" text-anchor="middle" fill="${ink}">+1</text></g>`;
    }
    // node values: what the current step has computed for each layer
    const vals = [F.x[0], st.show1 === "z" ? F.z1[0] : F.a1[0], st.show2 === "z" ? F.z2[0] : F.a2[0], st.showOut === "z" ? F.z3[0] : F.p[0]];
    const reached = st.reach ?? 4;
    const dl = back ? { 3: R.g.d3[0], 2: R.g.d2[0], 1: R.g.d1[0] } : {};
    for (let l = 0; l < 4; l++) for (let i = 0; i < LAYER_N[l]; i++) {
      const x = COLS[l], y = nodeY(l, i), here = l === st.node, has = l < reached, sel = here && i === S.j;
      const lab = l === 0 ? `x${sub[i]}` : l === 3 ? SPEC[i].slice(0, 4) : `${l === 1 ? "h" : "g"}${sub[i]}`;
      s += `<g class="ns-n${here ? " here" : ""}" data-l="${l}" data-i="${i}" ${here ? `tabindex="0" role="button" aria-pressed="${sel}" aria-label="${l === 3 ? SPEC[i] : "neuron " + (i + 1)}: work this one out"` : ""}>`;
      s += `<circle cx="${x}" cy="${y}" r="25" fill="${sel ? M.mix(bg, acc, 0.16) : bg}" stroke="${here ? acc : has ? ink : line}" stroke-width="${here ? 3 : 1.6}"/>`;
      s += `<text x="${x}" y="${y - 5}" text-anchor="middle" class="nl" fill="${ink2}">${lab}</text>`;
      s += `<text x="${x}" y="${y + 12}" text-anchor="middle" class="nv" fill="${has ? ink : ink2}">${has ? f(vals[l][i], 2) : "?"}</text>`;
      if (back && dl[l] && l >= st.node) s += `<text x="${x}" y="${y + 42}" text-anchor="middle" class="nd" fill="${acc}">δ ${f(dl[l][i], 3)}</text>`;
      s += `</g>`;
    }
    const heads = ["inputs (standardised)", `hidden 1 · ${fname(S.acts[0])}`, `hidden 2 · ${fname(S.acts[1])}`, "output · softmax"];
    heads.forEach((h, l) => { s += `<text x="${l ? COLS[l] : 8}" y="${372}" text-anchor="${l ? "middle" : "start"}" class="nh" fill="${ink2}">${h}</text>`; });
    if (reached >= 4 && st.node >= 3 || back) s += `<text x="${COLS[3] + 52}" y="${nodeY(3, R.y) + 4}" class="nd" fill="${acc}">← target</text>`;
    if (back) s += `<line x1="${COLS[3] - 10}" y1="22" x2="${COLS[0] + 10}" y2="22" stroke="${acc}" stroke-width="2" marker-end="url(#ns-arr)"/><text x="${(COLS[0] + COLS[3]) / 2}" y="16" text-anchor="middle" class="nd" fill="${acc}">backward: the error flows right to left</text>`;
    svg.innerHTML = s;
    svg.querySelectorAll(".ns-n.here").forEach(g => {
      const pick = () => { S.j = +g.dataset.i; show(walk.k); const n = $(`#ns-graph .ns-n.here[data-i="${S.j}"]`); if (n) n.focus(); };
      g.addEventListener("click", pick); g.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pick(); } });
    });
  }

  // ------------------------------------------------------------------ the activation curve, with this layer's points
  // An SVG, so motion.js can bend it: the path starts as the straight line a = z (no activation) and morphs into f(z);
  // each neuron's dot rides from (z, z) up or down to (z, f(z)). Only positions move; no number is ever shown mid-way.
  const CW = 300, CH = 160;
  function curveGeo(act) {
    const lo = -4, hi = 4, yl = act === "sigmoid" ? -0.2 : act === "tanh" ? -1.2 : -1, yh = act === "sigmoid" ? 1.2 : act === "tanh" ? 1.2 : 4;
    const X = z => 8 + (CW - 16) * (z - lo) / (hi - lo), Y = v => 8 + (CH - 16) * (1 - (Math.max(yl - 0.4, Math.min(yh + 0.4, v)) - yl) / (yh - yl));
    const path = fn => Array.from({ length: 81 }, (_, k) => { const z = lo + (hi - lo) * k / 80; return `${k ? "L" : "M"}${X(z).toFixed(2)},${Y(fn(z)).toFixed(2)}`; }).join(" ");
    return { lo, hi, yl, yh, X, Y, line: path(z => z), bent: path(z => N.f[act](z)) };
  }
  function curve(el, act, zs, slope) {
    const G = curveGeo(act), css = M.css, acc = css("--accent"), hand = css("--a-hand");
    let s = `<svg viewBox="0 0 ${CW} ${CH}" class="ns-curve-svg" aria-hidden="true"><line x1="${G.X(G.lo)}" y1="${G.Y(0)}" x2="${G.X(G.hi)}" y2="${G.Y(0)}" stroke="${css("--line")}"/><line x1="${G.X(0)}" y1="${G.Y(G.yl)}" x2="${G.X(0)}" y2="${G.Y(G.yh)}" stroke="${css("--line")}"/>`;
    s += `<path class="ns-c" d="${G.bent}" fill="none" stroke="${css("--ink")}" stroke-width="2" stroke-linejoin="round"/>`;
    zs.forEach((z, i) => {
      const a = N.f[act](z), zc = Math.max(G.lo, Math.min(G.hi, z));
      if (slope) { const sl = N.df[act](z, a); s += `<line class="ns-sl" x1="${G.X(zc - 0.8)}" y1="${G.Y(a - 0.8 * sl)}" x2="${G.X(zc + 0.8)}" y2="${G.Y(a + 0.8 * sl)}" stroke="${acc}" stroke-width="1.6"/>`; }
      s += `<circle class="ns-pt" data-y0="${G.Y(zc)}" cx="${G.X(zc)}" cy="${G.Y(Math.max(G.yl, Math.min(G.yh, a)))}" r="${i === S.j ? 5.5 : 4}" fill="${i === S.j ? acc : hand}"/>`;
    });
    el.innerHTML = s + "</svg>";
    return G;
  }
  function bend(el, G, slope) {                                         // the morph, then the dots, then the slopes
    const MO = window.MO; if (!MO || !MO.on()) return;
    MO.morph(el.querySelector(".ns-c"), G.line, G.bent, { delay: 150 });
    const pts = Array.from(el.querySelectorAll(".ns-pt"));
    pts.forEach(c => MO.anime.animate(c, { cy: { from: +c.dataset.y0 }, delay: 260 + 70 * pts.indexOf(c), ease: MO.spring({ bounce: 0.35, duration: 800 }) }));
    if (slope) MO.draw(el.querySelectorAll(".ns-sl"), { start: 700, gap: 90, duration: 420 });
  }

  // ------------------------------------------------------------------ the steps
  const STEPS = [
    { title: "The inputs", group: "Forward", kind: "fwd", node: 0, reach: 1, layer: 0 },
    { title: "Hidden layer 1: weighted sums", group: "Forward", kind: "fwd", node: 1, reach: 2, layer: 1, show1: "z" },
    { title: "Hidden layer 1: activation", group: "Forward", kind: "fwd", node: 1, reach: 2, layer: 0 },
    { title: "Hidden layer 2: weighted sums", group: "Forward", kind: "fwd", node: 2, reach: 3, layer: 2, show2: "z" },
    { title: "Hidden layer 2: activation", group: "Forward", kind: "fwd", node: 2, reach: 3, layer: 0 },
    { title: "Output scores", group: "Forward", kind: "fwd", node: 3, reach: 4, layer: 3, showOut: "z" },
    { title: "Softmax: scores to chances", group: "Forward", kind: "fwd", node: 3, reach: 4, layer: 0 },
    { title: "The loss: how wrong?", group: "Error", kind: "err", node: 3, reach: 4, layer: 0 },
    { title: "Output layer: delta and slopes", group: "Backward", kind: "back", dir: "back", node: 3, layer: 3, allEdges: true },
    { title: "Hidden layer 2: delta and slopes", group: "Backward", kind: "back", dir: "back", node: 2, layer: 2, allEdges: true },
    { title: "Hidden layer 1: delta and slopes", group: "Backward", kind: "back", dir: "back", node: 1, layer: 1, allEdges: true },
    { title: "One gradient descent step", group: "Learn", kind: "learn", node: 3, layer: "all", upd: true },
    { title: "Gradient descent on all 120 flowers", group: "Learn", kind: "learn", node: 3, layer: "all", upd: "all" },
    { title: "Stochastic gradient descent", group: "Learn", kind: "learn", node: 3, layer: "all", sgd: true },
  ];
  const ord = ["first", "second", "third", "fourth"];
  const box = $("#ns-step");
  function card(title, html) { return `<section class="ns-card"><h4>${title}</h4>${html}</section>`; }
  let lastK = -1;
  function show(k) {
    const fresh = k !== lastK; lastK = k;
    const st = STEPS[k], F = R.F, g = R.g, x = R.x, y = R.y, j = Math.min(S.j, (st.node ? LAYER_N[st.node] : 4) - 1);
    S.j = j;
    if (!st.sgd) stopSgd();
    graph(k, st.upd === true ? R.P1 : st.upd === "all" ? R.Pa : P0, st.upd === true ? { F: R.F1 } : {});
    if (fresh) flow(st);
    let h = `<h3 class="ns-t"><span class="ns-g" data-g="${st.kind}">${st.group}</span> ${st.title}</h3>`;
    const W = P0, raw = D.train.raw[S.ex];
    if (k === 0) {
      h += `<p>One flower from the training set: a ${SPEC[y]}. The network gets its four measurements, each moved and scaled so that the training flowers average 0 with spread 1. That keeps every input on the same footing.</p>`;
      h += M.tex(String.raw`x_i = \frac{\text{raw}_i - \text{mean}_i}{\text{sd}_i}`);
      h += card("Every input, worked out", FEAT.map((n, i) => M.tex(String.raw`x${sub[i]} = \frac{${tn(raw[i], 1)} - ${tn(D.mean[i])}}{${tn(D.sd[i])}} = ${tn(x[i])} \quad \text{(${n}, cm)}`, false)).join(""));
      h += card("As a row vector", M.tex(String.raw`\mathbf{x} = ${pm(x)}`));
    } else if (k === 1 || k === 3 || k === 5) {
      const l = (k + 1) / 2, prev = l === 1 ? x : l === 2 ? F.a1[0] : F.a2[0], Wl = W["W" + l], bl = W["b" + l], z = F["z" + l][0];
      const pn = l === 1 ? "\\mathbf{x}" : `\\mathbf{a}^{(${l - 1})}`, nm = l === 3 ? SPEC[j] : `neuron ${j + 1}`;
      h += `<p>Every neuron of this layer multiplies each incoming value by its own weight, adds them up and adds its bias. For all neurons at once that is one matrix product: the row of incoming values times the weight matrix, plus the row of biases. Column ${j + 1} of the matrix holds the weights into ${nm}. Click a neuron in the picture to work out another.</p>`;
      h += M.tex(String.raw`\mathbf{z}^{(${l})} = ${pn}\, W^{(${l})} + \mathbf{b}^{(${l})}`);
      h += card("The matrix product with the real numbers", M.tex(`${pm(prev)} ${pm(Wl)} + ${pm(bl)} = ${pm(z)}`));
      h += card(`${nm[0].toUpperCase() + nm.slice(1)}, term by term`, M.tex(M.dotTex(prev, Wl.map(r => r[j]), { bias: bl[j], lhs: `z^{(${l})}_{${j + 1}}`, out: z[j] })) +
        `<p class="small">Each term is one input times one weight (one line in the picture); the dashed line from +1 is the bias.</p>`);
    } else if (k === 2 || k === 4) {
      const l = k / 2, act = S.acts[l - 1], z = F["z" + l][0], a = F["a" + l][0];
      h += `<p>Each weighted sum goes through the activation function you chose for this layer, <b>${fname(act)}</b>. Without it, two layers would collapse into one: a matrix times a matrix is still just a matrix. The bend is what lets the network draw curved borders between species. Change it with the buttons above the picture.</p>`;
      h += M.tex(String.raw`\mathbf{a}^{(${l})} = f_{${l}}\big(\mathbf{z}^{(${l})}\big), \qquad ${ACT_TEX[act][0]}`);
      h += `<div class="ns-two">${card("Neuron by neuron", z.map((v, i) => M.tex(String.raw`a^{(${l})}_{${i + 1}} = ${act === "relu" ? "\\mathrm{ReLU}" : act === "leaky" ? "\\mathrm{leaky}" : act === "tanh" ? "\\tanh" : "\\sigma"}(${tn(v)}) = ${tn(a[i])}`, false)).join(""))}
        ${card(`The ${fname(act)} curve, this layer's neurons on it`, `<div class="ns-curve" role="img" aria-label="The ${fname(act)} curve with this layer's ${z.length} weighted sums marked on it"></div>`)}</div>`;
      h += card("As a row vector", M.tex(String.raw`\mathbf{a}^{(${l})} = ${pm(a)}`));
    } else if (k === 6) {
      const z = F.z3[0], p = F.p[0], mx = Math.max(...z), e = z.map(v => Math.exp(v - mx)), se = e.reduce((s, v) => s + v, 0);
      h += `<p>The three output scores can be any size and sign. Softmax turns them into chances that are positive and add up to 1: raise e to each score, then divide by the total. (Subtracting the largest score first, ${f(mx)}, changes nothing in the answer and keeps e from overflowing.)</p>`;
      h += M.tex(String.raw`p_k = \frac{e^{z_k}}{\sum_m e^{z_m}} = \frac{e^{z_k - \max z}}{\sum_m e^{z_m - \max z}}`);
      h += card("Every chance, worked out", SPEC.map((n, i) => M.tex(String.raw`p_{\text{${n}}} = \frac{e^{${tn(z[i])} - ${tn(mx)}}}{${e.map(v => tn(v, 4)).join(" + ")}} = \frac{${tn(e[i], 4)}}{${tn(se, 4)}} = ${tn(p[i], 4)}`, false)).join(""));
      h += `<p>The network says <b>${SPEC[p.indexOf(Math.max(...p))]}</b> with ${(100 * Math.max(...p)).toFixed(1)}%. The flower is a ${SPEC[y]}. The weights are still random, so this is a guess.</p>`;
    } else if (k === 7) {
      const p = F.p[0];
      h += `<p>The loss puts one number on how wrong the network is: minus the log of the chance it gave the right answer (cross-entropy). A sure, right answer (chance 1) costs 0; a chance near 0 costs a lot.</p>`;
      h += M.tex(String.raw`L = -\log p_{\text{correct}} = -\log p_{\text{${SPEC[y]}}} = -\log(${tn(p[y], 4)}) = ${tn(R.loss, 4)}`);
      h += card("Compare", `<p class="small">Guessing evenly (⅓ each) would cost −log(1/3) = ${f(Math.log(3), 4)}. A chance of 0.9 would cost ${f(-Math.log(0.9), 4)}.</p>`);
    } else if (k === 8) {
      const oh = [0, 1, 2].map(i => (i === y ? 1 : 0));
      h += `<p>Now run it backwards. First: how should each output score move to lower the loss? For softmax with cross-entropy the answer is beautifully simple: chance minus target. Then each weight into the output gets its slope: the delta of the neuron it feeds times the value it carried.</p>`;
      h += M.tex(String.raw`\boldsymbol{\delta}^{(3)} = \frac{\partial L}{\partial \mathbf{z}^{(3)}} = \mathbf{p} - \mathbf{y} = ${pm(F.p[0])} - ${pm(oh)} = ${pm(g.d3[0])}`);
      h += card("The weight slopes: an outer product", M.tex(String.raw`\frac{\partial L}{\partial W^{(3)}} = \mathbf{a}^{(2)\top} \boldsymbol{\delta}^{(3)} = ${pm(F.a2[0].map(v => [v]))} ${pm(g.d3[0])} = ${pm(g.W3)}`) +
        M.tex(String.raw`\frac{\partial L}{\partial \mathbf{b}^{(3)}} = \boldsymbol{\delta}^{(3)} = ${pm(g.b3)}`) +
        `<p class="small">Row i, column k is the value of hidden neuron gᵢ times the delta of output k (${SPEC.join(", ")}). For example row 1, column ${j + 1}: ${f(F.a2[0][0])} × ${f(g.d3[0][j])} = ${f(g.W3[0][j], 4)}.</p>`);
    } else if (k === 9 || k === 10) {
      const l = k === 9 ? 2 : 1, up = l + 1, e = g["e" + l][0], d = g["d" + l][0], a = F["a" + l][0], z = F["z" + l][0], act = S.acts[l - 1], du = g["d" + up][0];
      const inp = l === 1 ? x : F.a1[0], inName = l === 1 ? "\\mathbf{x}" : "\\mathbf{a}^{(1)}", slope = z.map((v, i) => N.df[act](v, a[i]));
      h += `<p>The delta of layer ${up} is sent back along the same weights, now read the other way (the transposed matrix): each neuron of layer ${l} collects how much it pushed every neuron above it. Then it is multiplied by the slope of its own activation, ${fname(act)}, at the point where the neuron sat. ${act === "relu" ? "A ReLU neuron that was switched off (z ≤ 0) has slope 0 and passes no error back." : act === "sigmoid" ? "A sigmoid's slope is at most 0.25, so the error shrinks every time it passes one." : ""}</p>`;
      h += M.tex(String.raw`\boldsymbol{\delta}^{(${l})} = \big(\boldsymbol{\delta}^{(${up})}\, W^{(${up})\top}\big) \odot f_{${l}}'\big(\mathbf{z}^{(${l})}\big), \qquad ${ACT_TEX[act][1]}`);
      h += card(`Carried back through W${up === 2 ? "²" : "³"}`, M.tex(String.raw`\boldsymbol{\delta}^{(${up})} W^{(${up})\top} = ${pm(du)} ${pm(N.T(P0["W" + up]))} = ${pm(e)}`) +
        M.tex(M.dotTex(du, P0["W" + up][j], { lhs: `e_{${j + 1}}`, out: e[j] }), false));
      h += `<div class="ns-two">${card("Times the slope", M.tex(String.raw`${pm(e)} \odot ${pm(slope)} = ${pm(d)}`) + `<p class="small">⊙ multiplies number by number.</p>`)}
        ${card(`The slopes on the ${fname(act)} curve`, `<div class="ns-curve" role="img" aria-label="The ${fname(act)} curve with each neuron's slope drawn as a short line"></div>`)}</div>`;
      h += card("The weight slopes", M.tex(String.raw`\frac{\partial L}{\partial W^{(${l})}} = {${inName}}^{\top} \boldsymbol{\delta}^{(${l})} = ${pm(g["W" + l])}, \qquad \frac{\partial L}{\partial \mathbf{b}^{(${l})}} = ${pm(g["b" + l])}`));
      if (l === 1) h += `<p class="ok-line" id="ns-fd"></p>`;
    } else if (k === 11) {
      const lr = LR;
      h += `<p>Every weight and bias now moves a little against its slope: down if raising it would raise the loss, up if it would lower it. The learning rate η = ${lr} sets how far. That is <b>gradient descent</b>. The picture shows the new weights.</p>`;
      h += M.tex(String.raw`w \leftarrow w - \eta\, \frac{\partial L}{\partial w}`);
      h += card("The output layer, every number", M.tex(String.raw`W^{(3)} - ${lr} \times \frac{\partial L}{\partial W^{(3)}} = ${pm(P0.W3)} - ${lr} \times ${pm(R.g.W3)} = ${pm(R.P1.W3)}`) +
        M.tex(String.raw`W^{(2)}_{\text{new}} = ${pm(R.P1.W2)} \qquad W^{(1)}_{\text{new}} = ${pm(R.P1.W1)}`));
      h += card("Did it help?", `<p>Run the same flower forward again: the chance of <b>${SPEC[y]}</b> goes from ${(100 * F.p[0][y]).toFixed(1)}% to ${(100 * R.F1.p[0][y]).toFixed(1)}%, and the loss from ${f(R.loss, 4)} to ${f(R.loss1, 4)}.</p>`);
    } else if (k === 12) {
      h += `<p>One flower is a noisy guide: a step that suits it may hurt the others. Plain (full-batch) gradient descent runs all ${D.train.y.length} training flowers forward and backward, <b>averages</b> their slopes, and only then takes one step. The deltas get the 1/n of the average built in.</p>`;
      h += M.tex(String.raw`L = \frac{1}{n}\sum_{i=1}^{n} -\log p^{(i)}_{\text{correct}}, \qquad \frac{\partial L}{\partial W} = \frac{1}{n}\sum_{i=1}^{n} \frac{\partial L_i}{\partial W}, \qquad n = ${D.train.y.length}`);
      h += card("The averaged slope of the output weights", M.tex(String.raw`\frac{\partial L}{\partial W^{(3)}} = ${pm(R.ga.W3)}`) + `<p>The loss over all ${D.train.y.length} flowers goes from ${f(R.lossAll, 4)} to ${f(R.lossAll1, 4)} after this one step.</p>`);
      h += card(`${EPOCHS} steps (one per pass over the data, an epoch)`, `<canvas id="ns-gd" role="img" aria-label="Training loss over ${EPOCHS} full-batch gradient descent steps"></canvas><p class="status" id="ns-gd-cap"></p>`);
    } else if (k === 13) {
      h += `<p><b>Stochastic gradient descent</b> (SGD) shuffles the flowers, cuts them into minibatches of ${BATCH}, and takes a step after every minibatch, using that batch's average slope. One pass over the data is now ${Math.ceil(D.train.y.length / BATCH)} steps instead of 1. Each step is noisier, but there are many more of them. Press Play to watch the weights change batch by batch.</p>`;
      h += M.tex(String.raw`\text{for each minibatch } B:\quad w \leftarrow w - \eta\, \frac{1}{|B|}\sum_{i \in B} \frac{\partial L_i}{\partial w}, \qquad |B| = ${BATCH},\ \eta = ${LR_SGD}`);
      h += `<div class="row-btns"><button type="button" class="btn primary press" id="ns-sgd-play">Play ${EPOCHS} epochs of SGD</button></div>`;
      h += card("The batch being used", `<div id="ns-batch" class="ns-batch"></div>`);
      h += card("Loss on all training flowers, after each epoch", `<canvas id="ns-sgd" role="img" aria-label="Training loss per epoch: full-batch gradient descent against stochastic gradient descent"></canvas><p class="legend"><span><i style="background:var(--a-hand)"></i>full-batch gradient descent (1 step an epoch)</span><span><i style="background:var(--accent)"></i>SGD (${Math.ceil(D.train.y.length / BATCH)} steps an epoch)</span><span><i style="background:var(--line-strong)"></i>each minibatch's own loss</span></p><p class="status" id="ns-sgd-cap" aria-live="polite"></p>`);
    }
    box.innerHTML = h;
    M.texAll(box);
    box.querySelectorAll(".ns-curve").forEach(cv => { const l = k <= 4 ? k / 2 : k === 9 ? 2 : 1, G = curve(cv, S.acts[l - 1], R.F["z" + l][0], k >= 9); if (fresh) bend(cv, G, k >= 9); });
    if (fresh) enter(k);
    if (k === 10) fdCheck();
    if (k === 12) { const G = N.gd(P0, D.train.x, D.train.y, S.acts, LR, EPOCHS); const gc = { v: G.curve, colour: M.css("--a-hand"), dots: true }; (window.MO ? window.MO.tween : f => f(1))(p => M.chart($("#ns-gd"), [gc], { xlabel: "epoch", h: 180, max: Math.max(...G.curve), p }), { duration: 1100, delay: 250 }); $("#ns-gd-cap").textContent = `Loss ${f(G.curve[0], 3)} → ${f(G.curve[EPOCHS], 3)}; ${Math.round(100 * N.accuracy(G.P, D.test.x, D.test.y, S.acts))}% of the 30 held-out flowers right.`; }
    if (k === 13) sgdView();
  }

  // motion (js/motion.js on anime.js): the weights in play draw themselves in the direction the numbers move, the
  // neurons that just got their values pop, and the step's cards rise in one after another
  function flow(st) {
    const MO = window.MO; if (!MO || !MO.on()) return;
    const svg = $("#ns-graph"), back = st.dir === "back";
    const edges = Array.from(svg.querySelectorAll("line.ns-e.flow"));
    if (edges.length) MO.draw(back ? edges.reverse() : edges, { dir: back ? "back" : "fwd", gap: st.layer === "all" ? 4 : 14, duration: back ? 700 : 560 });
    const here = Array.from(svg.querySelectorAll(".ns-n.here circle"));
    MO.pop(here, { start: edges.length ? 260 : 0, gap: 70 });
    const nd = Array.from(svg.querySelectorAll("text.nd"));
    if (back) MO.reveal(nd, { y: 6, gap: 45, start: 300 });
  }
  function enter(k) {
    const MO = window.MO; if (!MO) return;
    MO.words(box.querySelector(".ns-t"), { gap: 30 });
    MO.reveal(Array.from(box.children).filter(el => !el.classList.contains("ns-t")), { start: 60, gap: 45, y: 14 });
  }

  // the finite-difference check: nudge one weight, rerun, compare with the slope the backward pass gave
  function fdCheck() {
    const e = 1e-6, P = N.copy(P0), y = R.y, i = 2, jj = S.j;
    P.W1[i][jj] += e; const a = N.loss(N.forward(P, R.x, S.acts), y); P.W1[i][jj] -= 2 * e; const b = N.loss(N.forward(P, R.x, S.acts), y);
    const num = (a - b) / (2 * e);
    $("#ns-fd").innerHTML = `${window.TB.tick}<span>Check: nudging the weight from ${FEAT[i]} into neuron ${jj + 1} by ±0.000001 changes the loss at a rate of ${num.toFixed(8)}; the backward pass said ${R.g.W1[i][jj].toFixed(8)}.</span>`;
  }

  // ------------------------------------------------------------------ SGD, animated batch by batch
  let sgdTimer = null;
  function stopSgd() { clearInterval(sgdTimer); sgdTimer = null; const b = $("#ns-sgd-play"); if (b) b.textContent = `Play ${EPOCHS} epochs of SGD`; }
  function sgdView() {
    const G = N.gd(P0, D.train.x, D.train.y, S.acts, LR, EPOCHS), frames = [];
    const run = N.sgd(P0, D.train.x, D.train.y, S.acts, LR_SGD, EPOCHS, BATCH, 1, b => frames.push({ epoch: b.epoch, idx: b.idx, loss: b.loss, P: b.P }));
    const per = Math.ceil(D.train.y.length / BATCH);
    function draw(n) {    // n = updates done
      const ep = Math.floor(n / per), fr = frames[Math.min(n, frames.length - 1)];
      const P = n >= frames.length ? run.P : fr.P;
      graph(13, P, { F: N.forward(P, R.x, S.acts) });
      M.chart($("#ns-sgd"), [{ v: run.mb.slice(0, Math.max(1, n)), colour: M.css("--line-strong"), w: 1, n: EPOCHS * per + 1 }, { v: G.curve.slice(0, ep + 1), colour: M.css("--a-hand"), dots: true, n: EPOCHS + 1 }, { v: run.curve.slice(0, ep + 1), colour: M.css("--accent"), dots: true, n: EPOCHS + 1 }],
        { max: Math.max(...run.mb, ...G.curve), xlabel: "epoch", h: 200 });
      const b = n < frames.length ? fr : null;
      $("#ns-batch").innerHTML = b ? b.idx.map(i => `<span class="mx-chip"><small>#${i + 1}</small>${SPEC[D.train.y[i]].slice(0, 4)}</span>`).join("") + `<p class="small">Epoch ${b.epoch + 1}, minibatch ${n % per + 1} of ${per}: these ${b.idx.length} flowers' loss is ${f(b.loss, 3)}.</p>` : `<p class="small">Done: ${frames.length} steps.</p>`;
      $("#ns-sgd-cap").textContent = `After ${ep} epoch${ep === 1 ? "" : "s"}: SGD ${f(run.curve[ep], 3)}, full batch ${f(G.curve[ep], 3)}.` + (ep === EPOCHS ? ` Held-out flowers right: SGD ${Math.round(100 * N.accuracy(run.P, D.test.x, D.test.y, S.acts))}%, full batch ${Math.round(100 * N.accuracy(G.P, D.test.x, D.test.y, S.acts))}%.` : "");
    }
    draw(0);
    $("#ns-sgd-play").addEventListener("click", () => {
      if (sgdTimer) { stopSgd(); return; }
      if (M.reduce()) { draw(frames.length); return; }
      let n = 0; $("#ns-sgd-play").textContent = "Stop";
      sgdTimer = setInterval(() => { n += 3; draw(Math.min(n, frames.length)); if (n >= frames.length) stopSgd(); }, 40);
    });
  }

  // ------------------------------------------------------------------ controls
  const flowerSel = $("#ns-flower");
  flowerSel.innerHTML = D.train.raw.map((r, i) => `<option value="${i}">#${i + 1} ${SPEC[D.train.y[i]]} (${r.join(", ")})</option>`).join("");
  flowerSel.value = S.ex;
  flowerSel.addEventListener("change", () => { S.ex = +flowerSel.value; compute(); show(walk.k); });
  $$("[data-act]").forEach(b => {
    b.setAttribute("aria-pressed", S.acts[+b.dataset.layer] === b.dataset.act);
    b.addEventListener("click", () => {
      S.acts[+b.dataset.layer] = b.dataset.act;
      $$(`[data-act][data-layer="${b.dataset.layer}"]`).forEach(x => x.setAttribute("aria-pressed", x === b));
      compute(); show(walk.k);
    });
  });
  compute();
  const walk = M.walker($("#ns-walk"), STEPS, show, { ms: 3200 });
  window.TT && window.TT.onTheme && window.TT.onTheme.push(() => show(walk.k));
  let rt; addEventListener("resize", () => { clearTimeout(rt); rt = setTimeout(() => show(walk.k), 150); });

  // ------------------------------------------------------------------ try it: train your own
  const tv = k => +$("#nt-" + k).value;
  ["lr", "batch", "epochs"].forEach(k => $("#nt-" + k).addEventListener("input", () => { $("#ntv-" + k).textContent = $("#nt-" + k).value; }));
  $("#nt-run").addEventListener("click", () => {
    const lr = tv("lr"), batch = tv("batch"), ep = tv("epochs");
    const G = N.gd(P0, D.train.x, D.train.y, S.acts, lr, ep), Sg = N.sgd(P0, D.train.x, D.train.y, S.acts, lr, ep, batch, 1);
    M.chart($("#nt-chart"), [{ v: G.curve, colour: M.css("--a-hand") }, { v: Sg.curve, colour: M.css("--accent") }], { xlabel: "epoch", h: 220, max: Math.max(...G.curve, ...Sg.curve) });
    const acc = P => Math.round(100 * N.accuracy(P, D.test.x, D.test.y, S.acts));
    $("#nt-cap").textContent = `${fname(S.acts[0])} then ${fname(S.acts[1])}, learning rate ${lr}, ${ep} epochs. Full batch: loss ${f(G.curve[ep], 3)}, ${acc(G.P)}% of held-out flowers right (${ep} steps). SGD with batches of ${batch}: loss ${f(Sg.curve[ep], 3)}, ${acc(Sg.P)}% right (${Sg.mb.length} steps).`;
  });
  $("#nt-run").click();
})();
