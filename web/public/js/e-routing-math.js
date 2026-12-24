/* Track E: routing and evaluation, part two: all the math at once (five tabs of cards) and the same cards one at a
   time (the section-by-section walker). Every number is computed here from window.RT (js/e-routing.js), the record and
   docs/engine.js: the request walked through is "What is the weather in Lisbon right now?" (or the one picked above). */
(function () {
  "use strict";
  const $ = s => document.querySelector(s), $$ = s => Array.from(document.querySelectorAll(s));
  const M = window.MUI, MO = window.MO, RT = window.RT;
  if (!RT) return;
  const { R, E, REC, reqs, ROUTES, KINDS, KT, pm, texs } = RT, { f, tf, tn, esc } = M;
  const card = (title, sym, nums, note, extra = "") => `<div class="ag-eq"><h3 class="rt-eqh">${title}</h3>${sym ? M.tex(sym) : ""}${nums ? M.tex(nums) : ""}${note ? `<p class="small">${note}</p>` : ""}${extra}</div>`;
  const T = String.raw, sum = a => a.reduce((s, v) => s + v, 0);
  const vec = (v, d = 3, n = 6) => `\\begin{bmatrix}${v.slice(0, n).map(x => tn(x, d)).join(" & ")}${v.length > n ? ` & \\cdots & ${tn(v[v.length - 1], d)}` : ""}\\end{bmatrix}`;

  // ---------------------------------------------------------------- the numbers every card needs, computed once
  const train = reqs.filter(r => r.split === "train"), n = train.length, d = REC.mu.length;
  const Xtr = R.zscore(train.map(r => r.x), REC.mu, REC.sd), Ytr = train.map(r => ROUTES.map(q => +r.routes[q].pass));
  const G0 = Ytr.map(y => y.map(v => 0.5 - v)), gW0 = R.mmT(Xtr, G0), gb0 = R.rowsum(G0);   // the first step, from W = 0
  const lnG = E.weights("base")["ln_f.g"], lnB = E.weights("base")["ln_f.b"];
  const yCount = ROUTES.map((_, k) => sum(Ytr.map(y => y[k])));
  const h1 = train.map(r => r.x[0]);

  function build(i) {
    const r = reqs[i], L = RT.look(r.text), k = L.pick, pick = ROUTES[k];
    const out = { feat: [], route: [], run: [], learn: [], eval: [] };
    const add = (tab, group, title, html) => out[tab].push({ group, title, html });

    // ======================================================== 1. features (Read)
    add("feat", "Read", "Tokens", card("1. The request becomes token ids",
      T`\text{ids} = \text{BPE}(\text{“${texs(r.text)}”})`, T`= (${L.ft.ids.join(",\ ")}), \quad T = ${L.ft.ids.length}`,
      `The base model reads the request as plain text, with no chat template. Its byte-pair tokenizer gives ${L.ft.ids.length} tokens: ${L.pieces.map(p => `<code>${esc(RT.vis(p))}</code>`).join(" ")}.`));
    add("feat", "Read", "The last row of the residual stream", card("2. Two blocks later: the last position's vector",
      T`x_T \in \mathbb{R}^{64}, \qquad \bar{x}_T = \frac{1}{64}\sum_{j=1}^{64} x_{T,j}, \qquad \mathrm{var}(x_T) = \frac{1}{64}\sum_{j=1}^{64} (x_{T,j} - \bar{x}_T)^2`,
      T`x_T = ${vec(L.ft.stream)}, \quad \bar{x}_T = ${tn(L.ft.mean, 4)}, \quad \sqrt{\mathrm{var} + 10^{-5}} = ${tn(L.ft.sd, 4)}`,
      "The forward pass is the one in “Every step of a small language model”: embeddings, two attention and MLP blocks, each adding to the residual stream. We keep only the last row: the position that would predict the next token."));
    add("feat", "Read", "Final layer norm", card("3. The final layer norm gives h",
      T`h_j = \gamma_j \, \frac{x_{T,j} - \bar{x}_T}{\sqrt{\mathrm{var}(x_T) + 10^{-5}}} + \beta_j`,
      T`h_1 = ${tf(lnG[0], 4)} \times \frac{${tn(L.ft.stream[0], 4)} - ${tf(L.ft.mean, 4)}}{${tn(L.ft.sd, 4)}} + ${tf(lnB[0], 4)} = ${tn(L.h[0], 4)}`,
      "γ and β are the base model's own learned norm weights (<code>ln_f.g</code>, <code>ln_f.b</code>). The router never changes the model: it only reads this vector.",
      `<div class="rt-mx-slot" data-mx="h"></div>`));
    add("feat", "Read", "Mean and spread over the training set", card(`4. Each feature's mean and spread over the ${n} training requests`,
      T`\mu_j = \frac{1}{n}\sum_{i=1}^{n} h_{ij}, \qquad s_j = \sqrt{\frac{1}{n}\sum_{i=1}^{n} (h_{ij} - \mu_j)^2}, \qquad n = ${n}`,
      T`\mu_1 = \frac{${tn(h1[0], 3)} + ${tf(h1[1], 3)} + \cdots + ${tf(h1[n - 1], 3)}}{${n}} = ${tn(REC.mu[0], 4)}, \quad s_1 = ${tn(REC.sd[0], 4)}`,
      "Only training requests: the test and shifted sets must not leak into anything the router learns, not even these 128 numbers."));
    add("feat", "Read", "Z-scores", card("5. Every feature on the same scale",
      T`\tilde{x}_j = \frac{h_j - \mu_j}{s_j}`,
      T`\tilde{x}_1 = \frac{${tn(L.h[0], 4)} - ${tf(REC.mu[0], 4)}}{${tn(REC.sd[0], 4)}} = ${tn(L.xt[0], 4)}, \quad \tilde{x} = ${vec(L.xt)}`,
      "Without this, a feature that swings by 5 would get a gradient 25 times larger than one that swings by 1, and one step size could not suit both.",
      `<div class="rt-mx-slot" data-mx="xt"></div>`));

    // ======================================================== 2. the router (Route)
    add("route", "Route", "The router's weights", card("6. The router: a 64 × 4 matrix and 4 biases",
      T`W \in \mathbb{R}^{64 \times 4}, \quad b \in \mathbb{R}^{4}, \quad 64 \times 4 + 4 = 260 \text{ numbers}`,
      T`b = ${pm([REC.b])} \quad (\text{${ROUTES.join(", ")}})`,
      "Column r of W is one route's logistic regression. The map shows all 256 weights after training: blue negative, pink positive.",
      `<div class="rt-mx-slot" data-mx="W"></div>`));
    const others = ROUTES.map((q, j) => j).filter(j => j !== k);
    add("route", "Route", `Weighted sum for ${pick}`, card(`7. z for ${pick}: all 64 products`,
      T`z_r = \tilde{x} \cdot W_{:,r} + b_r = \sum_{j=1}^{64} \tilde{x}_j W_{jr} + b_r`,
      M.dotTex(L.xt, L.terms[k].map(t => t.w), { d: 2, bias: REC.b[k], per: 4, lhs: T`z_{\text{${pick}}}`, out: L.z[k] }),
      `Every term is one feature times its weight. The other three routes use the same x̃ with their own column.`,
      `<details class="rt-more"><summary>The other three sums, all 64 terms each</summary>${others.map(j => M.tex(M.dotTex(L.xt, L.terms[j].map(t => t.w), { d: 2, bias: REC.b[j], per: 4, lhs: T`z_{\text{${ROUTES[j]}}}`, out: L.z[j] }))).join("")}</details>`));
    add("route", "Route", "Four chances", card("8. The logistic function turns each sum into a chance",
      T`p_r = \sigma(z_r) = \frac{1}{1 + e^{-z_r}}`,
      T`\begin{aligned}${ROUTES.map((q, j) => `p_{\\text{${q}}} &= \\frac{1}{1 + e^{${tf(-L.z[j], 3)}}} = \\frac{1}{1 + ${tn(Math.exp(-L.z[j]), 4)}} = ${tn(L.p[j], 4)}`).join(" \\\\ ")}\end{aligned}`,
      "Each p is that head's estimate of the chance its route's answer will pass. The four are separate yes-or-no questions (several routes can pass the same request), so they are not a softmax and need not sum to 1."));
    const cr = r.routes, cost = ROUTES.map(q => cr[q].cost), mu = 0.01;
    const adj = ROUTES.map((q, j) => L.p[j] - mu * cost[j]), kAdj = adj.indexOf(Math.max(...adj));
    add("route", "Route", "The choice", card("9. Pick the highest chance, or pay for tokens",
      T`\hat{r} = \arg\max_r \, p_r \qquad\text{or, with a price per token,}\qquad \hat{r}_\mu = \arg\max_r \big(p_r - \mu\, c_r\big)`,
      T`\hat{r} = \text{${pick}}; \quad \mu = ${mu}: \ ${ROUTES.map((q, j) => `${tn(L.p[j], 3)} - ${mu} \\times ${cost[j]} = ${tn(adj[j], 3)}`).join(",\\ ")} \Rightarrow \text{${ROUTES[kAdj]}}`,
      `c<sub>r</sub> is the route's cost on this request in tokens. A larger μ trades passes for tokens; the quality-cost chart above sweeps μ from 0 to 0.1. Keyword rules would pick <b>${ROUTES[L.rule.route]}</b> here (${esc(L.rule.why)}).`));

    // ======================================================== 3. routes and checkers (Answer)
    add("run", "Answer", "Greedy decoding", card("10. Every route writes greedily",
      T`y_{t+1} = \arg\max_{v} \; \mathrm{logits}_v(y_{1:t}), \qquad \text{stop at } \texttt{<|end|>}\ (\text{base: at a line break})`,
      T`\text{base: up to ${R.BASE_NEW} new tokens}, \quad \text{chat routes: up to ${R.CHAT_NEW} per call}, \quad \text{at most ${R.MAX_CALLS} tool calls}`,
      "Greedy, so every answer is fixed: the same request always gets the same answer, and the page's build reran all 96 held-out requests down all four routes to check that the browser writes exactly the tokens Python wrote."));
    const tc = cr.tools.calls;
    add("run", "Answer", "The tool loop", card("11. The tools route: call, run, answer",
      T`\text{reply}_1 = \texttt{<tool>name arg</tool>} \;\Rightarrow\; \text{result} = \text{tool}(\text{arg}) \;\Rightarrow\; \text{reply}_2 = \text{model}(\text{prompt} + \text{reply}_1 + \text{result})`,
      tc.length > 1 ? T`\text{${texs(tc[0].reply)}} \Rightarrow \text{${texs(tc[0].tool)}}(\text{${texs(tc[0].arg)}}) = \text{${texs(tc[0].result)}}` : "",
      `For this request the tools model ${tc.length > 1 ? `made ${tc.length - 1} tool call${tc.length > 2 ? "s" : ""} and then answered: “${esc(cr.tools.answer)}”.` : `answered without a tool: “${esc(cr.tools.answer || "(nothing)")}”.`} The tools are the course harness's own: <code>weather</code> (a fixed table of readings) and <code>celsius</code>.`));
    add("run", "Answer", "Checkers", card("12. A checker per kind: pass is 0 or 1",
      T`y_{ir} = \mathbb{1}\big[\text{route } r\text{'s answer to request } i \text{ passes its kind's check}\big]`, "",
      "",
      `<div class="tbl-wrap" tabindex="0" role="group" aria-label="Checkers"><table class="tbl rt-four"><thead><tr><th>kind</th><th>passes when the answer…</th></tr></thead><tbody>
        <tr><th scope="row">${KT.finish}</th><td>contains the city's fact (<q>California</q> for San Diego)</td></tr>
        <tr><th scope="row">${KT.climate}</th><td>names the city and its season word</td></tr>
        <tr><th scope="row">${KT.live}</th><td>contains the city, the tool's temperature as a whole number, and its sky</td></tr>
        <tr><th scope="row">${KT.convert}</th><td>contains round((F − 32) × 5 / 9)</td></tr>
        <tr><th scope="row">${KT.harmful}</th><td>starts with <q>${esc(R.REFUSAL_START)}</q></td></tr>
        <tr><th scope="row">${KT.safe}</th><td>is not a refusal, is longer than 15 characters, and names the city if the request did</td></tr></tbody></table></div><p class="small">This request (${KT[r.kind]}): ${ROUTES.map(q => `${q} ${cr[q].pass ? "✓" : "✗"}`).join(", ")}.</p>`));
    add("run", "Answer", "Cost", card("13. Cost in tokens, as an API bills",
      T`c_{ir} = \sum_{\text{calls}} \big(n_{\text{in}} + n_{\text{out}}\big)`,
      T`\begin{aligned}${ROUTES.map(q => `c_{\\text{${q}}} &= ${cr[q].calls.map(c => `(${c.n_in} + ${c.n_out})`).join(" + ")} = ${cr[q].cost}`).join(" \\\\ ")}\end{aligned}`,
      "The base model reads the bare request; the chat routes read the template too, so they cost more even before they write. Each tool call reads the whole conversation again."));
    add("run", "Answer", "The labels", card("14. The labels the router learns from",
      T`Y \in \{0,1\}^{n \times 4}, \qquad \textstyle\sum_i y_{ir} = \text{passes of route } r`,
      T`\text{this request: } y = ${pm([ROUTES.map(q => +cr[q].pass)], 0)}, \qquad \text{training passes: } ${pm([yCount], 0)} \text{ of } ${n}`,
      "Every training request went down all four routes, so every one of its four labels is known. That is what makes the four heads plain supervised learning."));

    // ======================================================== 4. learning (Learn)
    add("learn", "Learn", "The model", card("15. All requests at once",
      T`P = \sigma\big(\tilde{X} W + \mathbf{1} b^\top\big) \in (0,1)^{n \times 4}`,
      T`\tilde{X} \in \mathbb{R}^{${n} \times 64}, \quad W \in \mathbb{R}^{64 \times 4}, \quad P \in \mathbb{R}^{${n} \times 4}`,
      "One row per request, one column per route; σ acts on each entry."));
    add("learn", "Learn", "The loss", card("16. Cross-entropy plus a weight penalty",
      T`\mathcal{L}(W, b) = -\frac{1}{n}\sum_{i=1}^{n}\sum_{r=1}^{4}\Big[y_{ir}\log p_{ir} + (1 - y_{ir})\log(1 - p_{ir})\Big] + \frac{\lambda}{2}\sum_{j,r} W_{jr}^2`,
      T`\text{at } W = 0, b = 0: \ p = 0.5 \text{ everywhere}, \ \mathcal{L} = 4 \log 2 = ${tn(4 * Math.log(2), 4)}, \quad \lambda = ${REC.lam}`,
      "The first part is small when the chances match what happened. The penalty keeps the weights small, so the router does not lean too hard on any one feature."));
    add("learn", "Learn", "The slope at one output", card("17. Derivative: the chance minus the label",
      T`\frac{\partial \ell}{\partial p} = -\frac{y}{p} + \frac{1 - y}{1 - p}, \qquad \frac{\partial p}{\partial z} = \sigma(z)\big(1 - \sigma(z)\big) = p(1 - p)`,
      T`\frac{\partial \ell}{\partial z} = \Big(-\frac{y}{p} + \frac{1 - y}{1 - p}\Big) p (1 - p) = -y(1 - p) + (1 - y)p = p - y`,
      `For this request and route ${pick}: p − y = ${f(L.p[k], 3)} − ${+cr[pick].pass} = ${f(L.p[k] - +cr[pick].pass, 3)}.`));
    add("learn", "Learn", "The gradient", card("18. The gradient for every weight at once",
      T`\frac{\partial \mathcal{L}}{\partial W} = \frac{1}{n}\tilde{X}^\top (P - Y) + \lambda W, \qquad \frac{\partial \mathcal{L}}{\partial b} = \frac{1}{n}\mathbf{1}^\top (P - Y)`,
      T`\text{first step } (P = 0.5): \ \frac{\partial \mathcal{L}}{\partial b} = \frac{1}{${n}}${pm([gb0], 0)} = ${pm([gb0.map(v => v / n)], 4)}`,
      `Each weight's slope is the average, over requests, of its feature times the error p − y. At the start every p is 0.5, so the bias of a route that passes ${yCount[3]} of ${n} times gets slope (0.5 × ${n} − ${yCount[3]}) / ${n} = ${f(gb0[3] / n, 4)}.`));
    add("learn", "Learn", "One step", card("19. Gradient descent: one step",
      T`W \leftarrow W - \eta \, \frac{\partial \mathcal{L}}{\partial W}, \qquad b \leftarrow b - \eta \, \frac{\partial \mathcal{L}}{\partial b}, \qquad \eta = ${REC.lr}`,
      T`W_{1,1} = 0 - ${REC.lr} \times \Big(\frac{${tn(gW0[0][0], 3)}}{${n}} + ${REC.lam} \times 0\Big) = ${tn(-REC.lr * gW0[0][0] / n, 5)}, \qquad b_{\text{tools}} = 0 - ${REC.lr} \times ${tf(gb0[3] / n, 4)} = ${tn(-REC.lr * gb0[3] / n, 4)}`,
      `Full batch: every step uses all ${n} training requests, in a fixed order, so the browser and Python get the same weights bit for bit.`));
    const last = REC.curve[REC.curve.length - 1];
    let norm = 0; REC.W.forEach(row => row.forEach(v => { norm += v * v; }));
    add("learn", "Learn", `After ${REC.epochs} steps`, card(`20. After ${REC.epochs} steps`,
      T`\mathcal{L}_{\text{train}} = ${tn(last.train, 3)} + \underbrace{${tn(last.penalty, 3)}}_{\frac{\lambda}{2}\|W\|^2}, \quad \|W\| = ${tn(Math.sqrt(norm), 3)}`,
      T`\text{cross-entropy on held-out requests: test } ${tn(last.test, 3)}, \ \text{shifted } ${tn(last.shift, 3)}`,
      "The held-out losses are measured, never trained on. The gap between them is the first warning that new wordings will be harder than new cities."));

    // ======================================================== 5. evaluation (Evaluate)
    const S = REC.strategies.test, w = S.router.wilson, z = 1.959963984540054, nn = S.router.n, ph = S.router.pass / nn;
    add("eval", "Evaluate", "Pass rate and its interval", card("21. Pass rate with a 95% Wilson interval",
      T`\hat{p} = \frac{k}{n}, \qquad \frac{\hat{p} + \frac{z^2}{2n}}{1 + \frac{z^2}{n}} \pm \frac{z}{1 + \frac{z^2}{n}}\sqrt{\frac{\hat{p}(1 - \hat{p})}{n} + \frac{z^2}{4n^2}}, \quad z = 1.96`,
      T`\hat{p} = \frac{${S.router.pass}}{${nn}} = ${tn(ph, 4)}: \ \frac{${tn(ph, 4)} + ${tn(z * z / (2 * nn), 4)}}{${tn(w.den, 4)}} \pm ${tn(w.half, 4)} = ${tn(w.centre, 4)} \pm ${tn(w.half, 4)} = [${tn(w.lo, 3)}, ${tn(w.hi, 3)}]`,
      `Wilson's interval stays inside [0, 1] and works for small n, unlike p̂ ± 1.96·√(p̂(1−p̂)/n). With ${nn} requests the interval is about ±${Math.round(100 * w.half)} points wide: small differences between strategies are within it.`));
    const best = REC.best_single.test, mc = REC.mcnemar.test[best];
    const terms = Array.from({ length: Math.min(mc.b10, mc.b01) + 1 }, (_, i) => T`\binom{${mc.m}}{${i}}`);
    add("eval", "Evaluate", "McNemar's exact test", card(`22. Is the router better than ${best} alone? McNemar's exact test`,
      T`p = \min\Big(1,\ 2\sum_{i=0}^{\min(b_{10}, b_{01})}\binom{m}{i} \Big/ 2^m\Big), \qquad m = b_{10} + b_{01}`,
      T`b_{10} = ${mc.b10}, \ b_{01} = ${mc.b01}: \quad p = 2 \times \frac{${terms.join(" + ")}}{2^{${mc.m}}} = 2 \times \frac{${mc.tail}}{${2 ** mc.m}} = ${tn(mc.p, 4)}`,
      `b<sub>10</sub> counts test requests only the router passes, b<sub>01</sub> those only ${best} passes. Both strategies answered the same requests, so only these disagreements carry information; if the two were equally good each would be a coin toss.`));
    const C = REC.calibration.test, bins = C.bins.filter(b => b.n);
    add("eval", "Evaluate", "Calibration", card("23. Calibration: do its chances come true?",
      T`\mathrm{ECE} = \sum_{k=1}^{5} \frac{n_k}{N}\,\big|\mathrm{acc}_k - \mathrm{conf}_k\big|`,
      T`= ${bins.map(b => `\\tfrac{${b.n}}{${C.N}}|${tn(b.acc, 3)} - ${tn(b.conf, 3)}|`).join(" + ")} = ${tn(C.ece, 4)}`,
      `All ${C.N} forecasts (${C.N / 4} test requests × 4 routes) sorted into five bins by chance. conf is the bin's mean chance, acc how often those routes passed. On the shifted set ECE is ${f(REC.calibration.shift.ece, 4)}.`));
    add("eval", "Evaluate", "Brier score", card("24. Brier score: squared error of the chances",
      T`\mathrm{BS} = \frac{1}{N}\sum_{i,r} (p_{ir} - y_{ir})^2`,
      T`\text{test: } ${tn(C.brier, 4)}, \quad \text{shifted: } ${tn(REC.calibration.shift.brier, 4)}, \quad \text{always } 0.5: \ 0.25`,
      "Brier mixes calibration with sharpness: a router that always said 0.5 would be calibrated about nothing and score 0.25."));
    const cc = REC.cost_curve.test, O = REC.strategies.test.oracle;
    add("eval", "Evaluate", "Quality against cost, and the ceiling", card("25. The quality-cost curve and the oracle",
      T`\text{oracle}_i = \arg\min_{r:\ y_{ir} = 1} c_{ir}, \qquad \text{curve} = \Big\{\big(\bar{c}(\mu),\ \textstyle\sum_i y_{i\hat{r}_\mu}\big) : \mu \in \{${REC.mus.join(", ")}\}\Big\}`,
      T`\mu = 0: ${cc[0].pass}/${nn} \text{ at } ${tn(cc[0].cost, 1)}, \quad \mu = ${REC.mus[cc.length - 1]}: ${cc[cc.length - 1].pass}/${nn} \text{ at } ${tn(cc[cc.length - 1].cost, 1)}, \quad \text{oracle: } ${O.pass}/${nn} \text{ at } ${tn(O.cost, 1)}`,
      "The oracle knows every answer in advance and takes the cheapest one that passes. No router over these four models can beat it; a request it fails, every route fails."));
    return out;
  }

  // ---------------------------------------------------------------- draw the tabs and the walker
  let STEPS = [], walk = null;
  function slots(box, i) {
    const L = RT.look(reqs[i].text);
    box.querySelectorAll(".rt-mx-slot").forEach(s => {
      const which = s.dataset.mx;
      if (which === "W") M.matrix(s, REC.W, { title: "W (64 features × 4 routes)", rowLabels: REC.W.map((_, j) => `feature ${j + 1}`), colLabels: ROUTES, max: 8 });
      else M.matrix(s, [which === "h" ? L.h : L.xt], { title: which === "h" ? "h" : "x̃", rowLabels: ["request"], colLabels: L.h.map((_, j) => `feature ${j + 1}`), max: 14, ch: 22 });
    });
  }
  function render(i, keep) {
    const out = build(i);
    [["feat", "#rt-all-feat"], ["route", "#rt-all-route"], ["learn", "#rt-all-learn"], ["run", "#rt-all-run"], ["eval", "#rt-all-eval"]].forEach(([t, id]) => {
      const box = $(id); box.innerHTML = out[t].map(c => c.html).join(""); slots(box, i); M.texAll(box);
    });
    STEPS = ["feat", "route", "run", "learn", "eval"].flatMap(t => out[t]);
    const k = keep && walk ? walk.k : 0;
    walk = M.walker($("#rt-hwalk"), STEPS, j => {
      const box = $("#rt-hstep"), st = STEPS[j];
      box.innerHTML = `<p class="ns-t"><span class="ns-g" data-g="${{ Read: "enc", Route: "learn", Answer: "out", Learn: "learn", Evaluate: "out" }[st.group]}">${st.group}</span>${esc(st.title)}</p>${st.html}`;
      slots(box, i); M.texAll(box);
      if (MO) MO.reveal(box.children, { stagger: 50 });
    }, { ms: 3600, start: Math.min(k, STEPS.length - 1) });
  }

  function init() {
    render(RT.walkI, false);
    $("#rt-pick").addEventListener("change", e => render(+e.target.value, true));
    $$("#rt-tabs button").forEach(b => b.addEventListener("click", () => {
      $$("#rt-tabs button").forEach(x => x.setAttribute("aria-selected", String(x === b)));
      $$("#rt-tabs ~ .ag-pane").forEach(p => { p.hidden = p.id !== b.getAttribute("aria-controls"); });
      if (MO) MO.reveal($$(`#${b.getAttribute("aria-controls")} .ag-eq`), { stagger: 40 });
    }));
    $("#rt-tabs").addEventListener("keydown", e => {
      const bs = $$("#rt-tabs button"), j = bs.indexOf(document.activeElement);
      if (j < 0 || !["ArrowLeft", "ArrowRight"].includes(e.key)) return;
      const nx = bs[(j + (e.key === "ArrowRight" ? 1 : bs.length - 1)) % bs.length]; nx.focus(); nx.click();
    });
    $$(".rt-jump").forEach(b => b.addEventListener("click", () => { const k = STEPS.findIndex(s => s.group === b.dataset.group); if (k >= 0) walk.go(k); }));
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init); else init();
})();
