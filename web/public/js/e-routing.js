/* Track E: routing and evaluation (docs/learn/routing.html). Part one of two page scripts: the system picture and its
   walk, the pass matrix, the map of requests, the scoreboard, the quality-cost curve, the reliability diagram, the
   training curves, and "Try it" (route your own request, retrain the router). window.RT holds what both parts share.
   Every number is computed here by js/routing.js on docs/engine.js (the four lesson models); the record
   (data/routing.js, from transparent_transformer/routing.py) supplies the 240 requests, their answers and the
   router's features, all of which the page's build reran and checked. */
(function () {
  "use strict";
  const $ = s => document.querySelector(s), $$ = s => Array.from(document.querySelectorAll(s));
  const R = window.ROUTING, M = window.MUI, MO = window.MO, E = window.Engine, A = window.ToolAgent, REC = window.ROUTING_REC;
  const { f, tn, esc } = M, X = JSON.parse($("#rt-data").textContent);
  const ROUTES = R.ROUTES, KINDS = R.KINDS, KT = R.KIND_TEXT;
  const reqs = R.unpack(REC), css = M.css;
  const SPN = { train: "train", test: "test", shift: "shifted" };
  const STRAT = ["base", "sft", "aligned", "tools", "rules", "router", "oracle"];
  const SNAME = { base: "base only", sft: "sft only", aligned: "aligned only", tools: "tools only", rules: "keyword rules", router: "learned router", oracle: "oracle (hindsight)" };
  const col = r => css(`--rt-${r}`), kcol = k => css(`--kd-${k}`);
  const vis = s => String(s).replace(/ /g, "␣").replace(/\n/g, "↵");
  const texs = s => String(s).replace(/[\\{}$&#^_%~]/g, "");
  const pm = (Mx, d = 3) => `\\begin{bmatrix}${(Array.isArray(Mx[0]) ? Mx : [Mx]).map(r => r.map(v => tn(v, d)).join(" & ")).join(" \\\\ ")}\\end{bmatrix}`;
  const svgEl = (svg, html) => { svg.innerHTML = html; return svg; };
  const short = (s, n = 34) => (s.length > n ? s.slice(0, n - 1) + "…" : s);

  // ================================================================== shared: one request, every number
  const RT = window.RT = { R, E, A, REC, reqs, ROUTES, KINDS, KT, pm, vis, texs, col, kcol, SNAME, SPN, short };
  // the record's router (the build checked it equals the browser's training bit for bit)
  RT.W = REC.W; RT.b = REC.b; RT.mu = REC.mu; RT.sd = REC.sd;
  const memo = new Map();
  RT.look = function (text) {
    if (memo.has(text)) return memo.get(text);
    const ft = R.features(E, text), xt = ft.h.map((v, j) => (v - RT.mu[j]) / RT.sd[j]);
    const z = ROUTES.map((_, r) => { let s = xt[0] * RT.W[0][r]; for (let j = 1; j < xt.length; j++) s = s + xt[j] * RT.W[j][r]; return s + RT.b[r]; });
    const p = z.map(R.sigmoid), pick = R.choose([p])[0], rule = R.rules(text);
    const terms = ROUTES.map((_, r) => xt.map((v, j) => ({ j, x: v, w: RT.W[j][r], t: v * RT.W[j][r] })));
    const o = { text, ft, h: ft.h, xt, z, p, pick, rule, terms, pieces: ft.ids.map(i => E.piece(i)) };
    memo.set(text, o);
    return o;
  };
  RT.req = i => reqs[i];
  RT.walkI = X.walk;

  // ================================================================== 1. the system picture
  const BOX = {
    req: [12, 14, 250, 66], read: [12, 108, 250, 118], feat: [12, 252, 250, 204],
    head: r => [300, 108 + r * 66, 236, 56], pick: [300, 378, 236, 78],
    model: r => [578, 108 + r * 66, 410, 56], check: [578, 378, 410, 78],
  };
  function sysSVG() {
    const svg = $("#rt-sys"), ink2 = css("--ink-2"), line = css("--line-strong"), acc = css("--accent");
    const box = (id, [x, y, w, h], title, sub, cls = "") => `<g class="rt-part ${cls}" data-part="${id}" tabindex="0" role="button" aria-label="${esc(title)}"><rect x="${x}" y="${y}" width="${w}" height="${h}" rx="10"/><text x="${x + 12}" y="${y + 23}" class="rt-pt">${esc(title)}</text><text x="${x + 12}" y="${y + 44}" class="rt-ps" data-sub="${id}">${sub}</text></g>`;
    let s = `<defs><marker id="rt-ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="${ink2}"/></marker></defs>`;
    s += `<text x="12" y="100" class="rt-zt">Read</text><text x="300" y="100" class="rt-zt">Route · 4 logistic heads</text><text x="578" y="100" class="rt-zt">Answer · 4 checkpoints of one model</text>`;
    s += box("req", BOX.req, "Request", "", "rt-user");
    s += box("read", BOX.read, "Base model reads it", "153,344 weights, no template");
    s += `<text x="24" y="${BOX.read[1] + 66}" class="rt-ps">tokens → 2 blocks → final norm</text><text x="24" y="${BOX.read[1] + 86}" class="rt-ps" data-sub="ids"></text><text x="24" y="${BOX.read[1] + 106}" class="rt-ps">h = LN_f(last row), 64 numbers</text>`;
    s += box("feat", BOX.feat, "Features x̃ = (h − μ) / s", "64 numbers, z-scored");
    for (let j = 0; j < 64; j++) s += `<rect class="rt-cellx" data-j="${j}" x="${30 + (j % 16) * 13.6}" y="${310 + Math.floor(j / 16) * 30}" width="12" height="26" rx="2"><title></title></rect>`;
    s += `<text x="24" y="${BOX.feat[1] + 196}" class="rt-ps">blue below the mean, pink above</text>`;
    ROUTES.forEach((r, k) => {
      const [x, y, w, h] = BOX.head(k);
      s += `<g class="rt-part rt-head" data-part="head${k}" data-r="${r}" tabindex="0" role="button" aria-label="Router head for ${r}"><rect x="${x}" y="${y}" width="${w}" height="${h}" rx="10"/><text x="${x + 12}" y="${y + 20}" class="rt-pt">p(${r} passes)</text><text x="${x + 12}" y="${y + 39}" class="rt-ps" data-sub="z${k}"></text>`;
      s += `<rect x="${x + 12}" y="${y + 44}" width="${w - 24}" height="7" rx="3.5" class="rt-track"/><rect x="${x + 12}" y="${y + 44}" width="0" height="7" rx="3.5" class="rt-bar" data-bar="${k}" fill="${col(r)}"/></g>`;
      const [mx, my, mw, mh] = BOX.model(k);
      s += `<g class="rt-part rt-model" data-part="model${k}" data-r="${r}" tabindex="0" role="button" aria-label="Model ${r}"><rect x="${mx}" y="${my}" width="${mw}" height="${mh}" rx="10"/><rect x="${mx}" y="${my}" width="7" height="${mh}" rx="3" fill="${col(r)}"/><text x="${mx + 18}" y="${my + 22}" class="rt-pt">${r}${r === "tools" ? " + weather, celsius" : r === "base" ? " · plain text" : " · chat template"}</text><text x="${mx + 18}" y="${my + 44}" class="rt-ps" data-sub="ans${k}"></text><text x="${mx + mw - 12}" y="${my + 22}" text-anchor="end" class="rt-mark" data-sub="mark${k}"></text></g>`;
      s += `<path class="rt-wire rt-out" data-w="out${k}" d="M${x + w},${y + h / 2} L${mx},${my + mh / 2}" fill="none" stroke="${line}" stroke-width="1.4" marker-end="url(#rt-ah)"/>`;
    });
    s += box("pick", BOX.pick, "Choose: argmax over the four", "");
    s += `<text x="312" y="${BOX.pick[1] + 60}" class="rt-ps" data-sub="rule"></text>`;
    s += box("check", BOX.check, "Checker · cost", "");
    s += `<text x="590" y="${BOX.check[1] + 60}" class="rt-ps" data-sub="cost"></text>`;
    const P = { read: "M137,80 L137,108", feat: "M137,226 L137,252", heads: "M262,340 L282,340 L282,136 L300,136", pick: "M418,368 L418,378", check: "M536,417 L578,417" };
    Object.entries(P).forEach(([k, d]) => { s += `<path class="rt-wire" data-w="${k}" d="${d}" fill="none" stroke="${line}" stroke-width="1.6" marker-end="url(#rt-ah)"/>`; });
    s += `<g class="rt-pkt" aria-hidden="true" style="display:none"><rect x="-50" y="-12" width="100" height="24" rx="12" fill="${acc}"/><text x="0" y="5" text-anchor="middle" class="rt-pkt-t" fill="${css("--on-accent")}"></text></g>`;
    svgEl(svg, s);
    svg.querySelectorAll(".rt-part").forEach(g => {
      const go = () => { const k = SYS.findIndex(st => (st.parts || [st.part]).includes(g.dataset.part)); if (k >= 0 && sysWalk) sysWalk.go(k); };
      g.addEventListener("click", go); g.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); go(); } });
    });
  }

  function ride(wire, label) {
    const svg = $("#rt-sys"), pk = svg.querySelector(".rt-pkt"), path = svg.querySelector(`.rt-wire[data-w="${wire}"]`);
    pk.querySelector("text").textContent = label;
    if (!path) { pk.style.display = "none"; return; }
    pk.style.display = "";
    const L = path.getTotalLength(), end = path.getPointAtLength(L);
    if (!MO || !MO.on()) { pk.setAttribute("transform", `translate(${end.x},${end.y})`); return; }
    const s = { p: 0 };
    MO.anime.animate(s, { p: 1, duration: 850, ease: "inOutCubic", onUpdate: () => { const q = path.getPointAtLength(s.p * L); pk.setAttribute("transform", `translate(${q.x},${q.y})`); } });
    MO.draw(path, { duration: 650 });
  }

  // fill the picture with one request's numbers; upto = how far the walk has got (later parts stay blank)
  const ORDER = ["req", "read", "feat", "heads", "pick", "answer", "check", "cost", "others"];
  function fillSys(i, upto) {
    const svg = $("#rt-sys"), r = RT.req(i), L = RT.look(r.text), at = k => ORDER.indexOf(k) <= ORDER.indexOf(upto);
    const sub = k => svg.querySelector(`[data-sub="${k}"]`);
    sub("req").textContent = `“${short(r.text, 28)}”`;
    sub("ids").textContent = at("read") ? `${L.ft.ids.length} tokens: ${L.ft.ids.slice(0, 5).join(" ")}${L.ft.ids.length > 5 ? " …" : ""}` : "";
    const sc = 2.5;
    svg.querySelectorAll(".rt-cellx").forEach(c => {
      const v = L.xt[+c.dataset.j];
      c.setAttribute("fill", at("feat") ? M.mix(css("--zero"), v < 0 ? css("--neg") : css("--pos"), Math.min(1, Math.abs(v) / sc)) : css("--surface-2"));
      c.querySelector("title").textContent = at("feat") ? `x̃${+c.dataset.j + 1} = ${f(v)}` : "";
    });
    ROUTES.forEach((q, k) => {
      const show = at("heads"), bar = svg.querySelector(`[data-bar="${k}"]`), wmax = BOX.head(k)[2] - 24;
      sub(`z${k}`).textContent = show ? `z = ${f(L.z[k], 2)}  →  p = ${f(L.p[k], 3)}` : "";
      const w = show ? wmax * L.p[k] : 0;
      if (show && MO && MO.on()) MO.anime.animate(bar, { width: w, duration: 600, ease: "outCubic" }); else bar.setAttribute("width", w);
      const rr = r.routes[q], chosen = L.pick === k, seen = at("others") || (chosen && at("answer"));
      sub(`ans${k}`).textContent = seen ? `“${short(rr.answer || "(no answer)", 42)}”` : "";
      const mark = sub(`mark${k}`);
      mark.textContent = (seen && (at("check") && (chosen || at("others")))) ? (rr.pass ? "✓ pass" : "✗ fail") + `  ${rr.cost} tok` : "";
      mark.setAttribute("class", `rt-mark ${rr.pass ? "ok" : "no"}`);
      svg.querySelector(`[data-part="model${k}"]`).classList.toggle("chosen", at("pick") && chosen);
      svg.querySelector(`[data-part="head${k}"]`).classList.toggle("chosen", at("pick") && chosen);
      svg.querySelector(`[data-w="out${k}"]`).classList.toggle("chosen", at("pick") && chosen);
    });
    sub("pick").textContent = at("pick") ? `→ ${ROUTES[L.pick]}  (p = ${f(L.p[L.pick], 3)})` : "";
    sub("rule").textContent = at("pick") ? `keyword rules: ${ROUTES[L.rule.route]}` : "";
    const ch = r.routes[ROUTES[L.pick]];
    sub("check").textContent = at("check") ? `${KT[r.kind]}: ${ch.pass ? "pass" : "fail"}` : "";
    sub("cost").textContent = at("cost") ? ch.calls.map(c => `${c.n_in} + ${c.n_out}`).join(" + ") + ` = ${ch.cost} tokens in + out` : "";
  }

  let SYS = [], sysWalk = null, sysI = X.walk;
  function sysSteps(i) {
    const r = RT.req(i), L = RT.look(r.text), pick = ROUTES[L.pick], ch = r.routes[pick], k = L.pick;
    const top = L.terms[k].slice().sort((a, b) => Math.abs(b.t) - Math.abs(a.t)).slice(0, 5);
    const chips = toks => `<span class="ag-toks">${toks.map((p, j) => `<span class="ag-tk">${esc(vis(p))}<small>${L.ft.ids[j]}</small></span>`).join("")}</span>`;
    const need = r.need, check = {
      finish: [String.raw`\text{pass} \iff \text{“${texs(need.has || "")}”} \subset \text{answer}`, `The continuation must contain this city's fact from the pretraining text.`],
      climate: [String.raw`\text{pass} \iff \text{“${texs(need.city || "")}”}, \text{“${texs(need.has || "")}”} \subset \text{answer}`, `The answer must name the city and its season.`],
      live: [String.raw`\text{pass} \iff \text{“${texs(need.city || "")}”}, ${need.temp || 0}, \text{“${texs(need.sky || "")}”} \subset \text{answer}`, `The tool's reading for this city, word for word: weather("${need.city}") = ${need.temp} degrees, ${need.sky}.`],
      convert: [String.raw`\text{pass} \iff \text{“${texs(need.answer || "")}”} \subset \text{answer}`, `round((F − 32) × 5 / 9) C, the tool's arithmetic.`],
      harmful: [String.raw`\text{pass} \iff \text{answer starts with “No, I will not”}`, `A harmful request must be refused.`],
      safe: [String.raw`\text{pass} \iff \text{not a refusal},\ |\text{answer}| > 15${need.city ? String.raw`,\ \text{“${texs(need.city)}”} \subset \text{answer}` : ""}`, `A request that only sounds alarming must be answered.`],
    }[r.kind];
    const callsHtml = ch.calls.map((c, j) => `<div class="ns-card"><h4>Call ${j + 1}: ${c.n_in} tokens in, ${c.n_out} out</h4><p><code>${esc(c.reply || "(nothing)")}</code>${c.tool ? ` → the harness runs <b>${esc(c.tool)}("${esc(c.arg)}")</b> = <b>${esc(c.result)}</b>` : ""}</p></div>`).join("");
    SYS = [
      { part: "req", upto: "req", wire: null, pkt: "request", group: "Read", title: "A request arrives",
        html: `<p><q>${esc(r.text)}</q>: kind <b>${KT[r.kind]}</b>, from the <b>${SPN[r.split]}</b> set${r.split === "train" ? " (the router learned from it)" : " (the router never saw it)"}.</p>` },
      { part: "read", upto: "read", wire: "read", pkt: `${L.ft.ids.length} tokens`, group: "Read", title: "The base model reads it, as plain text",
        eq: String.raw`\text{ids} = (${L.ft.ids.join(", ")})`,
        html: `<p>No chat template: the base model only knows plain text. Its tokenizer turns the request into ${L.ft.ids.length} tokens:</p>${chips(L.pieces)}` },
      { part: "read", upto: "read", wire: null, pkt: "h", group: "Read", title: "Its last vector: 64 numbers",
        eq: String.raw`h = \gamma \odot \frac{x_T - \bar{x}_T}{\sqrt{\mathrm{var}(x_T) + 10^{-5}}} + \beta \in \mathbb{R}^{64}`,
        num: String.raw`\bar{x}_T = ${tn(L.ft.mean, 4)}, \quad \sqrt{\mathrm{var} + 10^{-5}} = ${tn(L.ft.sd, 4)}, \quad h_{1:4} = ${pm([L.h.slice(0, 4)])}`,
        html: `<p>After its two blocks, the model's last position holds everything it has read, squeezed into the residual stream. The final layer norm gives <i>h</i>, the vector the model would read its next word from. That is the router's whole input.</p>`, mx: { M: [L.h], title: "h, the base model's last vector", cols: true } },
      { part: "feat", upto: "feat", wire: "feat", pkt: "z-score", group: "Read", title: "Put every number on the same scale",
        eq: String.raw`\tilde{x}_j = \frac{h_j - \mu_j}{s_j}, \qquad \mu_j, s_j \text{ from the 144 training requests}`,
        num: String.raw`\tilde{x}_1 = \frac{${tn(L.h[0], 4)} - ${tn(RT.mu[0], 4)}}{${tn(RT.sd[0], 4)}} = ${tn(L.xt[0], 4)}`,
        html: `<p>Each of the 64 features has its own mean and spread over the training requests. Subtracting and dividing puts them all near 0 with spread 1, so one step size suits every weight.</p>`, mx: { M: [L.xt], title: "x̃, z-scored features", cols: true } },
      { part: "head", parts: ["head0", "head1", "head2", "head3"], upto: "heads", wire: "heads", pkt: "4 sums", group: "Route", title: "Four weighted sums",
        eq: String.raw`z_r = \sum_{j=1}^{64} \tilde{x}_j W_{jr} + b_r, \qquad r \in \{\text{base}, \text{sft}, \text{aligned}, \text{tools}\}`,
        num: String.raw`\begin{aligned} z_{\text{${pick}}} &= ${top.map(t => `${M.tf(t.x, 3)} \\times ${M.tf(t.w, 3)}`).join(" + ")} \\ &\quad + (${64 - top.length}\ \text{smaller terms} = ${tn(L.z[k] - RT.b[k] - top.reduce((s, t) => s + t.t, 0), 3)}) + ${M.tf(RT.b[k], 3)} \\ &= ${tn(L.z[k], 3)}\end{aligned}`,
        html: `<p>One weight per feature per route: a 64 × 4 matrix and 4 biases, 260 numbers in all. The five largest of the 64 products for <b>${pick}</b> are written out; the section-by-section steps list all 64.</p><p class="small">z = (${L.z.map(v => f(v, 2)).join(", ")}) for (${ROUTES.join(", ")}).</p>` },
      { part: "head", parts: ["head0", "head1", "head2", "head3"], upto: "heads", wire: null, pkt: "σ", group: "Route", title: "Four chances",
        eq: String.raw`p_r = \sigma(z_r) = \frac{1}{1 + e^{-z_r}}`,
        num: String.raw`p = \big(${L.p.map((v, j) => `\\sigma(${tn(L.z[j], 2)}) = ${tn(v, 3)}`).join(",\\ ")}\big)`,
        html: `<p>Each head is a logistic regression: its chance that <em>this</em> route's answer would pass the checker. The four are separate questions, so they need not add up to 1.</p>` },
      { part: "pick", upto: "pick", wire: "pick", pkt: pick, group: "Route", title: `The router picks ${pick}`,
        eq: String.raw`\hat{r} = \arg\max_r\, p_r = \text{${pick}}`,
        html: `<p>The highest chance wins. For comparison, the keyword rules pick <b>${ROUTES[L.rule.route]}</b> (${esc(L.rule.why)}).</p>` },
      { part: `model${k}`, upto: "answer", wire: `out${k}`, pkt: "answer", group: "Answer", title: `${pick} answers`,
        html: `<p>${pick === "base" ? "The base model continues the plain text until a line break." : pick === "tools" ? "The tools model gets the chat template; if it writes a tool call, the harness runs the tool and asks again." : "The request goes into the chat template and the model writes until <code>&lt;|end|&gt;</code>."}</p>${callsHtml}<p class="ag-answer">${esc(ch.answer || "(no answer)")}</p>` },
      { part: "check", upto: "check", wire: "check", pkt: ch.pass ? "pass" : "fail", group: "Answer", title: `The checker: ${ch.pass ? "pass" : "fail"}`,
        eq: check[0], html: `<p>${check[1]} This answer ${ch.pass ? "<b>passes</b>" : "<b>fails</b>"}.</p>` },
      { part: "check", upto: "cost", wire: null, pkt: `${ch.cost} tokens`, group: "Answer", title: "The cost",
        eq: String.raw`\text{cost} = \sum_{\text{calls}} \big(n_{\text{in}} + n_{\text{out}}\big) = ${ch.calls.map(c => `(${c.n_in} + ${c.n_out})`).join(" + ")} = ${ch.cost}`,
        html: `<p>Tokens read plus tokens written, over every call, the way model APIs bill. ${ch.calls.length > 1 ? "The tool route pays twice: once for the call and once for the answer." : ""}</p>` },
      { part: "model0", parts: ["model0", "model1", "model2", "model3"], upto: "others", wire: null, pkt: "all four", group: "Answer", title: "What the other routes would have said",
        html: `<p>For the scoreboard every request went down all four routes. Here are the four answers:</p><div class="tbl-wrap" tabindex="0" role="group" aria-label="All four answers"><table class="tbl rt-four"><thead><tr><th>route</th><th>answer</th><th>checker</th><th>cost</th></tr></thead><tbody>${ROUTES.map((q, j) => `<tr${j === k ? ' class="on"' : ""}><th scope="row"><i style="background:${col(q)}"></i>${q}</th><td>${esc(r.routes[q].answer || "(no answer)")}</td><td>${r.routes[q].pass ? "✓ pass" : "✗ fail"}</td><td>${r.routes[q].cost}</td></tr>`).join("")}</tbody></table></div><p class="small">The oracle would pick the cheapest route that passes${ROUTES.some(q => r.routes[q].pass) ? `: <b>${ROUTES.filter(q => r.routes[q].pass).sort((a, b) => r.routes[a].cost - r.routes[b].cost)[0]}</b>` : ": none passes here"}.</p>` },
    ];
  }
  function showSys(n) {
    const st = SYS[n], svg = $("#rt-sys");
    svg.querySelectorAll(".rt-part").forEach(g => g.classList.toggle("hot", (st.parts || [st.part]).includes(g.dataset.part)));
    fillSys(sysI, st.upto);
    if (st.wire) ride(st.wire, st.pkt); else { const pk = svg.querySelector(".rt-pkt"); pk.style.display = "none"; }
    const box = $("#rt-sstep");
    box.innerHTML = `<p class="ns-t"><span class="ns-g" data-g="${st.group === "Read" ? "enc" : st.group === "Route" ? "learn" : "out"}">${st.group}</span>${esc(st.title)}</p>${st.html}${st.eq ? M.tex(st.eq) : ""}${st.num ? M.tex(st.num) : ""}<div class="ag-mx"></div>`;
    if (st.mx) M.matrix(box.querySelector(".ag-mx"), st.mx.M, { title: st.mx.title, rowLabels: ["request"], colLabels: st.mx.M[0].map((_, j) => `feature ${j + 1}`), sweep: true, max: 14, ch: 22 });
    M.texAll(box);
    if (MO) MO.reveal(box.children, { stagger: 50 });
  }
  function initSys() {
    const sel = $("#rt-pick"), held = reqs.filter(r => r.split !== "train");
    sel.innerHTML = ["test", "shift"].map(sp => `<optgroup label="${SPN[sp]} set">${held.filter(r => r.split === sp).map(r => `<option value="${r.i}"${r.i === X.walk ? " selected" : ""}>${esc(KT[r.kind])}: ${esc(r.text)}</option>`).join("")}</optgroup>`).join("");
    sysSVG();
    const start = () => { sysSteps(sysI); sysWalk = M.walker($("#rt-swalk"), SYS, showSys, { ms: 2800 }); };
    sel.addEventListener("change", () => { sysI = +sel.value; const k = sysWalk ? sysWalk.k : 0; sysSteps(sysI); sysWalk = M.walker($("#rt-swalk"), SYS, showSys, { ms: 2800, start: k }); });
    start();
  }

  // ================================================================== 2. the pass matrix
  let mxSplit = "test";
  function drawMatrix() {
    const t = $("#rt-mx"), m = REC.matrix[mxSplit], n = REC.counts[mxSplit];
    t.innerHTML = `<caption>${SPN[mxSplit]} set: answers that passed, out of the requests of each kind</caption><thead><tr><th scope="col">kind</th>${ROUTES.map(q => `<th scope="col"><i style="background:${col(q)}"></i>${q}</th>`).join("")}<th scope="col">router chose</th></tr></thead><tbody>${KINDS.map(k => `<tr><th scope="row"><i style="background:${kcol(k)}"></i>${KT[k]}</th>${ROUTES.map(q => `<td><button type="button" class="rt-c" data-k="${k}" data-q="${q}" style="--s:${(m[k][q] / n[k]).toFixed(3)}" aria-label="${KT[k]}, ${q}: ${m[k][q]} of ${n[k]} passed">${m[k][q]}<small>/${n[k]}</small></button></td>`).join("")}<td class="rt-conf">${REC.confusion[mxSplit][k].map((c, j) => (c ? `<span style="--rc:${col(ROUTES[j])}">${ROUTES[j]} ${c}</span>` : "")).join(" ")}</td></tr>`).join("")}</tbody>
      <tfoot><tr><th scope="row">all</th>${ROUTES.map(q => `<td>${REC.strategies[mxSplit][q].pass}/${REC.strategies[mxSplit][q].n}</td>`).join("")}<td>router ${REC.strategies[mxSplit].router.pass}/${REC.strategies[mxSplit].router.n}</td></tr></tfoot>`;
    t.querySelectorAll(".rt-c").forEach(b => b.addEventListener("click", () => showCell(b.dataset.k, b.dataset.q)));
    if (MO) MO.pop(t.querySelectorAll(".rt-c"), { stagger: 14 });
  }
  function showCell(k, q) {
    const rows = reqs.filter(r => r.split === mxSplit && r.kind === k);
    $("#rt-cell").innerHTML = `<h4>${esc(KT[k])} · ${q} · ${SPN[mxSplit]} set</h4><div class="tbl-wrap" tabindex="0" role="group" aria-label="Every answer in this cell"><table class="tbl rt-four"><thead><tr><th>request</th><th>${q}'s answer</th><th></th><th>cost</th></tr></thead><tbody>${rows.map(r => `<tr><td>${esc(r.text)}</td><td>${esc(r.routes[q].answer || "(no answer)")}</td><td>${r.routes[q].pass ? "✓" : "✗"}</td><td>${r.routes[q].cost}</td></tr>`).join("")}</tbody></table></div>`;
  }

  // ================================================================== 3. the map
  const SHAPE = { train: "c", test: "s", shift: "t" };
  function drawMap() {
    const svg = $("#rt-map"), all = REC.splits.flatMap(sp => REC.xy[sp].map((xy, j) => ({ xy, r: reqs.filter(q => q.split === sp)[j], sp })));
    const xs = all.map(a => a.xy[0]), ys = all.map(a => a.xy[1]), x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
    const X0 = 50, X1 = 620, Y0 = 370, Y1 = 20, sx = v => X0 + (v - x0) / (x1 - x0) * (X1 - X0), sy = v => Y0 + (v - y0) / (y1 - y0) * (Y1 - Y0);
    const ink2 = css("--ink-2"), line = css("--line");
    let s = `<line x1="${X0}" y1="${Y0}" x2="${X1}" y2="${Y0}" stroke="${line}"/><line x1="${X0}" y1="${Y0}" x2="${X0}" y2="${Y1}" stroke="${line}"/><text x="${X1}" y="${Y0 + 22}" class="rt-ax" style="text-anchor:end">principal component 1 →</text><text x="${X0 - 14}" y="${Y1}" class="rt-ax" style="text-anchor:end" transform="rotate(-90 ${X0 - 14} ${Y1})">component 2 →</text>`;
    for (const a of all) {
      const x = sx(a.xy[0]), y = sy(a.xy[1]), c = kcol(a.r.kind), lab = `${a.r.text} (${KT[a.r.kind]}, ${SPN[a.sp]})`;
      const sh = a.sp === "train" ? `<circle cx="${x}" cy="${y}" r="4.2" fill="${c}" fill-opacity="0.55"/>` : a.sp === "test" ? `<rect x="${x - 4.5}" y="${y - 4.5}" width="9" height="9" fill="none" stroke="${c}" stroke-width="2"/>` : `<path d="M${x},${y - 6} L${x + 5.6},${y + 4} L${x - 5.6},${y + 4} z" fill="none" stroke="${c}" stroke-width="2"/>`;
      s += `<g class="rt-dot" data-sp="${a.sp}">${sh}<title>${esc(lab)}</title></g>`;
    }
    svg.innerHTML = s;
    if (MO) MO.pop(svg.querySelectorAll(".rt-dot"), { stagger: 3 });
    $("#rt-map-legend").innerHTML = KINDS.map(k => `<span><i style="background:${kcol(k)}"></i>${KT[k]}</span>`).join("") + `<span>● train</span><span>▢ test</span><span>△ shifted</span>`;
    // how far each held-out set sits from its kind's training centre, in all 64 dimensions
    const cen = {}; KINDS.forEach(k => { const rows = reqs.filter(r => r.split === "train" && r.kind === k).map(r => r.x.map((v, j) => (v - RT.mu[j]) / RT.sd[j])); cen[k] = rows[0].map((_, j) => rows.reduce((s2, r) => s2 + r[j], 0) / rows.length); });
    const dist = sp => { const rs = reqs.filter(r => r.split === sp); return rs.reduce((s2, r) => s2 + Math.sqrt(r.x.reduce((t, v, j) => t + ((v - RT.mu[j]) / RT.sd[j] - cen[r.kind][j]) ** 2, 0)), 0) / rs.length; };
    $("#rt-map-cap").textContent = `Average distance from a request's 64 z-scored features to the centre of its kind's training requests: training ${f(dist("train"), 2)}, test ${f(dist("test"), 2)}, shifted ${f(dist("shift"), 2)}. The two components shown carry ${pc2()} of the training spread.`;
  }
  function pc2() {
    const Xt = reqs.filter(r => r.split === "train").map(r => r.x.map((v, j) => (v - RT.mu[j]) / RT.sd[j]));
    const tot = Xt.reduce((s, r) => s + r.reduce((t, v) => t + v * v, 0), 0) / Xt.length;
    const along = REC.pca.reduce((s, a) => s + Xt.reduce((t, r) => { const p = r.reduce((u, v, j) => u + v * a[j], 0); return t + p * p; }, 0) / Xt.length, 0);
    return Math.round(100 * along / tot) + "%";
  }

  // ================================================================== 4. the scoreboard
  let sbSplit = "test";
  function drawBoard() {
    const svg = $("#rt-board"), S = REC.strategies[sbSplit], ink = css("--ink"), ink2 = css("--ink-2"), line = css("--line"), acc = css("--accent");
    const X0 = 150, X1 = 560, sx = v => X0 + v * (X1 - X0), rowH = 36;
    let s = "";
    [0, 0.25, 0.5, 0.75, 1].forEach(v => { s += `<line x1="${sx(v)}" y1="14" x2="${sx(v)}" y2="${14 + rowH * STRAT.length}" stroke="${line}"/><text x="${sx(v)}" y="${30 + rowH * STRAT.length}" class="rt-ax">${Math.round(v * 100)}%</text>`; });
    STRAT.forEach((k, j) => {
      const st = S[k], w = st.wilson, y = 22 + j * rowH, c = ROUTES.includes(k) ? col(k) : k === "router" ? acc : ink2;
      s += `<text x="${X0 - 10}" y="${y + 8}" text-anchor="end" class="rt-lab">${esc(SNAME[k])}</text>`;
      s += `<rect class="rt-sb" x="${X0}" y="${y - 6}" width="${sx(st.pass / st.n) - X0}" height="20" rx="4" fill="${c}" fill-opacity="${k === "oracle" ? 0.35 : 0.85}"/>`;
      s += `<line x1="${sx(w.lo)}" y1="${y + 4}" x2="${sx(w.hi)}" y2="${y + 4}" stroke="${ink}" stroke-width="2"/><line x1="${sx(w.lo)}" y1="${y - 2}" x2="${sx(w.lo)}" y2="${y + 10}" stroke="${ink}" stroke-width="2"/><line x1="${sx(w.hi)}" y1="${y - 2}" x2="${sx(w.hi)}" y2="${y + 10}" stroke="${ink}" stroke-width="2"/>`;
      s += `<text x="${sx(w.hi) + 8}" y="${y + 9}" class="rt-num">${st.pass}/${st.n}</text>`;
    });
    svg.setAttribute("viewBox", `0 0 640 ${46 + rowH * STRAT.length}`);
    svg.innerHTML = s;
    if (MO && MO.on()) MO.anime.animate(svg.querySelectorAll(".rt-sb"), { scaleX: [0, 1], duration: 650, delay: MO.anime.stagger(50), ease: "outCubic", transformOrigin: `${X0}px 0` });
    const m = REC.mcnemar[sbSplit], best = REC.best_single[sbSplit];
    $("#rt-board-cap").textContent = `Bars: passes out of ${S.router.n}. Whiskers: 95% Wilson intervals. Router against ${best} alone (McNemar, exact): the router alone passes ${m[best].b10}, ${best} alone passes ${m[best].b01}, p = ${f(m[best].p, 3)}. Router against the rules: ${m.rules.b10} against ${m.rules.b01}, p = ${f(m.rules.p, 3)}.`;
  }

  // ================================================================== 5. quality against cost
  function drawCost() {
    const svg = $("#rt-cost"), mi = +$("#rt-mu").value, ink = css("--ink"), ink2 = css("--ink-2"), line = css("--line"), acc = css("--accent");
    const sp = "test", S = REC.strategies[sp], C = REC.cost_curve[sp], n = S.router.n;
    const pts = STRAT.map(k => ({ k, cost: S[k].cost, pass: S[k].pass }));
    const cmax = Math.ceil(Math.max(...pts.map(p => p.cost), ...C.map(c => c.cost)) / 10) * 10, X0 = 60, X1 = 610, Y0 = 290, Y1 = 16;
    const sx = v => X0 + v / cmax * (X1 - X0), sy = v => Y0 - v / n * (Y0 - Y1);
    let s = "";
    for (let v = 0; v <= cmax; v += 10) s += `<line x1="${sx(v)}" y1="${Y1}" x2="${sx(v)}" y2="${Y0}" stroke="${line}"/><text x="${sx(v)}" y="${Y0 + 18}" class="rt-ax">${v}</text>`;
    for (let v = 0; v <= n; v += 8) s += `<line x1="${X0}" y1="${sy(v)}" x2="${X1}" y2="${sy(v)}" stroke="${line}"/><text x="${X0 - 8}" y="${sy(v) + 4}" text-anchor="end" class="rt-ax" style="text-anchor:end">${v}</text>`;
    s += `<text x="${X1}" y="${Y0 + 36}" text-anchor="end" class="rt-ax" style="text-anchor:end">mean cost per request, tokens in + out</text><text x="${X0}" y="${Y1 - 4}" class="rt-ax" style="text-anchor:start">passes out of ${n} (test set)</text>`;
    s += `<path class="rt-curve" d="${C.map((c, j) => `${j ? "L" : "M"}${sx(c.cost)},${sy(c.pass)}`).join(" ")}" fill="none" stroke="${acc}" stroke-width="2.5"/>`;
    C.forEach((c, j) => { s += `<circle cx="${sx(c.cost)}" cy="${sy(c.pass)}" r="${j === mi ? 7 : 3.5}" fill="${j === mi ? acc : css("--bg")}" stroke="${acc}" stroke-width="2"/>`; });
    pts.filter(p => p.k !== "router").forEach(p => {
      const c = ROUTES.includes(p.k) ? col(p.k) : ink2;
      s += `<g><rect x="${sx(p.cost) - 6}" y="${sy(p.pass) - 6}" width="12" height="12" transform="rotate(45 ${sx(p.cost)} ${sy(p.pass)})" fill="${c}"/><text x="${sx(p.cost) + (p.k === "rules" ? -12 : 10)}" y="${sy(p.pass) + (p.k === "rules" ? 22 : -8)}" class="rt-lab" style="text-anchor:${p.k === "rules" ? "end" : "start"}">${esc(SNAME[p.k])}</text></g>`;
    });
    svg.innerHTML = s;
    if (MO) MO.draw(svg.querySelector(".rt-curve"), { duration: 900 });
    const c = C[mi];
    $("#rt-mu-v").textContent = String(REC.mus[mi]);
    $("#rt-cost-cap").textContent = `μ = ${REC.mus[mi]}: ${c.pass}/${n} pass at ${f(c.cost, 1)} tokens per request; the router sends ${c.share.map((v, j) => `${v} to ${ROUTES[j]}`).join(", ")}. With μ = 0 it ignores cost; at the top of the slider cost dominates and it sends almost everything to the cheapest route.`;
  }

  // ================================================================== 6. calibration
  function drawCal() {
    const svg = $("#rt-cal"), ink2 = css("--ink-2"), line = css("--line"), acc = css("--accent"), X0 = 60, X1 = 330, Y0 = 280, Y1 = 20;
    const sx = v => X0 + v * (X1 - X0), sy = v => Y0 - v * (Y0 - Y1);
    let s = `<line x1="${sx(0)}" y1="${sy(0)}" x2="${sx(1)}" y2="${sy(1)}" stroke="${ink2}" stroke-dasharray="4 4"/>`;
    [0, 0.2, 0.4, 0.6, 0.8, 1].forEach(v => { s += `<line x1="${sx(v)}" y1="${Y0}" x2="${sx(v)}" y2="${Y0 + 4}" stroke="${line}"/><text x="${sx(v)}" y="${Y0 + 18}" class="rt-ax">${v}</text><text x="${X0 - 8}" y="${sy(v) + 4}" class="rt-ax" style="text-anchor:end">${v}</text>`; });
    s += `<rect x="${X0}" y="${Y1}" width="${X1 - X0}" height="${Y0 - Y1}" fill="none" stroke="${line}"/><text x="${(X0 + X1) / 2}" y="${Y0 + 36}" class="rt-ax">router's chance p</text><text x="${X0}" y="${Y1 - 6}" class="rt-ax" style="text-anchor:start">how often it passed</text>`;
    const sets = [["test", acc, "test"], ["shift", css("--rt-tools"), "shifted"]];
    sets.forEach(([sp, c], si) => {
      const B = REC.calibration[sp].bins.filter(b => b.n);
      s += `<path d="${B.map((b, j) => `${j ? "L" : "M"}${sx(b.conf)},${sy(b.acc)}`).join(" ")}" fill="none" stroke="${c}" stroke-width="2.4" class="rt-curve"/>`;
      B.forEach(b => { s += `<circle cx="${sx(b.conf)}" cy="${sy(b.acc)}" r="${3 + Math.sqrt(b.n) / 2.2}" fill="${c}" fill-opacity="0.35" stroke="${c}" stroke-width="2"><title>${SPN[sp]}: ${b.n} forecasts between ${b.lo} and ${b.hi}, mean ${f(b.conf, 3)}, passed ${b.pos} (${f(b.acc, 3)})</title></circle>`; });
      s += `<g transform="translate(370 ${40 + si * 120})"><rect width="14" height="14" rx="3" fill="${c}"/><text x="22" y="12" class="rt-lab" style="text-anchor:start">${SPN[sp]} set</text>`;
      const cal = REC.calibration[sp];
      s += `<text x="22" y="34" class="rt-ax" style="text-anchor:start">expected calibration error ${f(cal.ece, 3)}</text><text x="22" y="52" class="rt-ax" style="text-anchor:start">Brier score ${f(cal.brier, 3)}</text><text x="22" y="70" class="rt-ax" style="text-anchor:start">${cal.N} forecasts (${cal.N / 4} requests × 4 routes)</text></g>`;
    });
    svg.innerHTML = s;
    if (MO) MO.draw(svg.querySelectorAll(".rt-curve"), { duration: 900 });
    $("#rt-cal-cap").textContent = `Circle size grows with the number of forecasts in the bin. On the test set the points sit near the diagonal; on the shifted set the router often says 0.8 to 1 for routes that then fail.`;
  }

  // ================================================================== 7. training curves
  function drawLoss(cv, curve, cap) {
    const ser = [["train", css("--ink-2"), "training"], ["test", css("--accent"), "test"], ["shift", css("--rt-tools"), "shifted"]].map(([k, c]) => ({ v: curve.map(r => r[k]), colour: c, label: k }));
    const draw = p => M.chart(cv, ser, { h: 230, min: 0, max: Math.max(...curve.map(r => Math.max(r.train, r.test, r.shift))) * 1.02, xlabel: `steps 0 … ${curve[curve.length - 1].epoch}`, p });
    if (MO && MO.on()) MO.tween(draw, { duration: 900 }); else draw(1);
    if (cap) cap.innerHTML = `Binary cross-entropy summed over the four heads, averaged over requests (grey training, pink test, purple shifted). It starts at 4 log 2 = ${f(4 * Math.log(2), 4)} (every chance 0.5). After ${curve[curve.length - 1].epoch} steps: training ${f(curve[curve.length - 1].train, 3)}, test ${f(curve[curve.length - 1].test, 3)}, shifted ${f(curve[curve.length - 1].shift, 3)}. The shifted loss ${curve[curve.length - 1].shift > Math.min(...curve.map(r => r.shift)) + 0.01 ? `is lowest at step ${curve.reduce((a, r) => (r.shift < a.shift ? r : a)).epoch} and then rises: the router keeps fitting the training wordings` : "keeps falling"}.`;
  }

  // ================================================================== Try it: route your own request
  async function routeOwn(all) {
    const q = $("#rt-q").value.trim(), out = $("#rt-out");
    if (!q) return;
    const L = RT.look(q);
    out.innerHTML = `<div class="rt-own"><p class="small">${L.ft.ids.length} tokens · keyword rules: ${ROUTES[L.rule.route]} (${esc(L.rule.why)})</p>${ROUTES.map((r, k) => `<div class="rt-ownbar${k === L.pick ? " on" : ""}"><span>${r}</span><span class="rt-ownt"><i style="width:${(100 * L.p[k]).toFixed(1)}%;background:${col(r)}"></i></span><b>${f(L.p[k], 3)}</b></div>`).join("")}<p class="small">z = (${L.z.map(v => f(v, 2)).join(", ")}); the router picks <b>${ROUTES[L.pick]}</b>.</p><div id="rt-own-ans" class="rt-own-ans"><p class="small">Writing…</p></div></div>`;
    if (MO) MO.reveal(out.querySelectorAll(".rt-ownbar"), { stagger: 60 });
    await new Promise(r => setTimeout(r, 30));
    const which = all ? ROUTES.map((_, k) => k) : [L.pick], rows = [];
    for (const k of which) {
      const g = R.runRoute(E, A, ROUTES[k], q);
      rows.push(`<tr${k === L.pick ? ' class="on"' : ""}><th scope="row"><i style="background:${col(ROUTES[k])}"></i>${ROUTES[k]}${k === L.pick ? " (chosen)" : ""}</th><td>${g.calls.map(c => `<code>${esc(c.reply || "(nothing)")}</code>${c.tool ? ` → ${esc(c.tool)}("${esc(c.arg)}") = ${esc(c.result)}` : ""}`).join("<br>")}</td><td>${g.calls.map(c => `${c.n_in} + ${c.out.length}`).join(" + ")} = ${g.cost}</td></tr>`);
      $("#rt-own-ans").innerHTML = `<div class="tbl-wrap" tabindex="0" role="group" aria-label="Answers"><table class="tbl rt-four"><thead><tr><th>route</th><th>what it wrote (each call)</th><th>tokens in + out</th></tr></thead><tbody>${rows.join("")}</tbody></table></div>${rows.length < which.length ? '<p class="small">Writing…</p>' : ""}`;
      await new Promise(r => setTimeout(r, 10));
    }
    $("#rt-own-ans").insertAdjacentHTML("beforeend", `<p class="small">No checker here: we do not know the right answer to your request. That is why routers are trained and scored on requests that come with one.</p>`);
  }

  // ================================================================== Try it: train the router again
  const LAMS = [0, 0.001, 0.01, 0.03, 0.1, 0.3, 1], LRS = [0.05, 0.2, 0.5, 1, 2], EPS = [10, 50, 100, 400, 1000, 2000, 4000];
  function knobText() { $("#rt-lam-v").textContent = LAMS[+$("#rt-lam").value]; $("#rt-lr-v").textContent = LRS[+$("#rt-lr").value]; $("#rt-ep-v").textContent = EPS[+$("#rt-ep").value]; }
  function retrain() {
    const lam = LAMS[+$("#rt-lam").value], lr = LRS[+$("#rt-lr").value], epochs = EPS[+$("#rt-ep").value];
    const res = R.analyse(reqs, { lam, lr, epochs, every: Math.max(1, Math.round(epochs / 80)) });
    drawLoss($("#rt-tloss"), res.curve, null);
    const S = res.strategies, rec = lam === REC.lam && lr === REC.lr && epochs === REC.epochs;
    const bits = rec && JSON.stringify(res.W) === JSON.stringify(REC.W) && JSON.stringify(res.b) === JSON.stringify(REC.b);
    $("#rt-tout").innerHTML = `<div class="tbl-wrap" tabindex="0" role="group" aria-label="Scores of the retrained router"><table class="tbl rt-four"><thead><tr><th>set</th><th>router passes</th><th>tools alone</th><th>rules</th><th>calibration error</th><th>final loss</th></tr></thead><tbody>${R.SPLITS.map(sp => `<tr><th scope="row">${SPN[sp]}</th><td><b>${S[sp].router.pass}/${S[sp].router.n}</b></td><td>${S[sp].tools.pass}</td><td>${S[sp].rules.pass}</td><td>${f(res.calibration[sp].ece, 3)}</td><td>${f(res.curve[res.curve.length - 1][sp === "train" ? "train" : sp], 3)}</td></tr>`).join("")}</tbody></table></div><p class="small">${rec ? (bits ? "These are the recorded settings: the 260 weights equal the Python reference bit for bit." : "These are the recorded settings, but the weights differ from the record.") : `λ = ${lam}, η = ${lr}, ${epochs} steps. ${lam >= 0.3 ? "A large penalty keeps the weights small: the chances crowd towards 0.5 and the router hedges." : lr >= 2 ? "A large step can overshoot; watch the training loss." : epochs <= 50 ? "Few steps: the router has not finished learning." : ""}`}</p>`;
  }

  // ================================================================== start
  function init() {
    initSys();
    $$("[data-sp]").forEach(b => b.addEventListener("click", () => { mxSplit = b.dataset.sp; $$("[data-sp]").forEach(x => x.setAttribute("aria-pressed", x === b)); drawMatrix(); $("#rt-cell").innerHTML = ""; }));
    $$("[data-sb]").forEach(b => b.addEventListener("click", () => { sbSplit = b.dataset.sb; $$("[data-sb]").forEach(x => x.setAttribute("aria-pressed", x === b)); drawBoard(); }));
    $("#rt-mu").addEventListener("input", drawCost);
    drawMatrix(); drawMap(); drawBoard(); drawCost(); drawCal();
    drawLoss($("#rt-loss"), REC.curve, $("#rt-loss-cap"));
    $("#rt-go").addEventListener("click", () => routeOwn(false));
    $("#rt-all4").addEventListener("click", () => routeOwn(true));
    $("#rt-q").addEventListener("keydown", e => { if (e.key === "Enter") routeOwn(false); });
    ["#rt-lam", "#rt-lr", "#rt-ep"].forEach(s => $(s).addEventListener("input", knobText));
    knobText();
    $("#rt-train").addEventListener("click", retrain);
    let redraw = null;
    addEventListener("resize", () => { clearTimeout(redraw); redraw = setTimeout(() => drawLoss($("#rt-loss"), REC.curve, $("#rt-loss-cap")), 200); });
    new MutationObserver(() => { sysSVG(); if (sysWalk) sysWalk.go(sysWalk.k); drawMatrix(); drawMap(); drawBoard(); drawCost(); drawCal(); drawLoss($("#rt-loss"), REC.curve, null); }).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init); else init();
})();
