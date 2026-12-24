/* Track C capstone: the whole agent, every equation (docs/learn/agent.html). Part one of three page scripts.
   window.AG holds what the parts share: the XOR network's state (activation per hidden layer, the chosen point, the
   weights before and after training), the agent's real turn on docs/engine.js (the tool-use model, harness and tool)
   and the tiny language model's forward and backward pass (js/slm.js). This file draws the full-model view: the
   architecture of the agent with its step-by-step walk, and the network picture with an activation per layer.
   Every number is computed here by js/agentmath.js, js/slm.js and js/hsteps.js; the build checked them against the
   Python references (agent_math.py, tiny_lm.py, harness_steps.py). */
(function () {
  "use strict";
  const $ = s => document.querySelector(s), $$ = s => Array.from(document.querySelectorAll(s));
  const AM = window.AGENTMATH, M = window.MUI, MO = window.MO, X = JSON.parse($("#ag-data").textContent);
  const { f, tf, tn, esc } = M;
  const TASKS = AM.tasks(), XOR = TASKS.xor;
  const vis = s => String(s).replace(/ /g, "␣").replace(/\n/g, "↵");
  const texs = s => String(s).replace(/[\\{}$&#^_%~]/g, "");
  const pm = (A, d = 3) => `\\begin{bmatrix}${(Array.isArray(A[0]) ? A : [A]).map(r => r.map(v => tn(v, d)).join(" & ")).join(" \\\\ ")}\\end{bmatrix}`;
  const col = v => pm(v.map(x => [x]));

  // ================================================================== shared state
  const AG = window.AG = { X, TASKS, pm, col, vis, texs, listeners: [] };
  AG.S = { acts: AM.WALK.slice(), pt: 2, trained: false };
  AG.on = fn => AG.listeners.push(fn);
  AG.emit = () => AG.listeners.forEach(fn => fn());
  /* the network for the current activations: starting weights, one pass of the batch, the backward pass, one step,
     and the trained weights (2,000 epochs of full-batch gradient descent, a few milliseconds) */
  AG.net = function () {
    const S = AG.S, key = S.acts.join("-");
    if (AG._net && AG._net.key === key) return AG._net;
    const P0 = AM.init(AM.WALK_SEED), F = AM.forward(P0, XOR.x, S.acts), B = AM.backward(P0, F, XOR.y, S.acts), P1 = AM.step(P0, B.g, AM.LR);
    const run = AM.train(XOR, S.acts, AM.WALK_SEED), Ft = AM.forward(run.P, XOR.x, S.acts), Bt = AM.backward(run.P, Ft, XOR.y, S.acts);
    return (AG._net = { key, P0, F, B, P1, L: AM.loss(F, XOR.y), L1: AM.loss(AM.forward(P1, XOR.x, S.acts), XOR.y), run, Pt: run.P, Ft, Bt, Lt: run.loss });
  };
  AG.names = ["x", "h¹", "h²", "h³", "ŷ"];

  // the agent's real turn (tool-use model, harness, tool), computed once on first use
  AG.turn = function () {
    if (AG._turn) return AG._turn;
    const E = window.Engine, A = window.ToolAgent, HS = window.HSTEPS, w = E.weights("tools");
    const T = HS.turn(E, A, X.question), c1 = T.calls[0], ids = c1.tokens.map(t => t.id);
    const { logits, cap } = E.forward(w, ids, true), p = HS.softmax(logits), D = E.D, Tn = ids.length;
    const row = (buf, t, n) => Array.from(buf.slice(t * n, t * n + n));
    const order = p.map((_, i) => i).sort((a, b) => p[b] - p[a]).slice(0, 5);
    return (AG._turn = { E, A, HS, w, T, c1, c2: T.calls[1], ids, cap, Tn, D, row, top: order.map(i => ({ id: i, piece: E.piece(i), p: p[i], logit: logits[i] })),
      mat: (buf, n) => Array.from({ length: Tn }, (_, t) => row(buf, t, n)) });
  };
  // the tiny language model on its first training line, forward and backward (characters, trained)
  AG.slm = function () {
    if (AG._slm) return AG._slm;
    const SLM = window.SLM, m = SLM.load("char"), line = m.lines[0], ids = m.tok.encode(line), inp = ids.slice(0, -1), tg = ids.slice(1);
    const P = m.trained, C = SLM.forward(P, inp, m.cfg), G = SLM.backward(P, C, tg, m.cfg);
    return (AG._slm = { SLM, m, line, ids, inp, tg, P, C, G, cfg: m.cfg, loss: SLM.loss(C, tg), labels: inp.map((id, i) => `${i}: ${vis(m.tok.pieces[id])}`), piece: id => vis(m.tok.pieces[id]) });
  };

  // ================================================================== the network picture (shared by the walker)
  const COLS = [64, 230, 396, 562, 706], NY = (n, i) => 172 + (i - (n - 1) / 2) * 64;
  /* o: {P, F, B, reach (layers with values), active (weight layer 1..4 in play, or "all"), back, show: "z"|"a" per layer, focus: [l, i]} */
  AG.netSVG = function (svg, o = {}) {
    const css = M.css, ink = css("--ink"), ink2 = css("--ink-2"), bg = css("--bg"), neg = css("--neg"), pos = css("--pos"), acc = css("--accent"), line = css("--line");
    const n = AG.net(), P = o.P || n.P0, F = o.F || n.F, B = o.B || n.B, S = AG.S, pt = S.pt, reach = o.reach ?? 5, sizes = AM.SIZES;
    const maxW = Math.max(...P.flatMap(p => p.W.flat().map(Math.abs)));
    let s = `<defs><marker id="${svg.id}-arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="${acc}"/></marker></defs>`;
    for (let l = 0; l < 4; l++) {
      const on = o.active === "all" || o.active === l + 1;
      for (let i = 0; i < sizes[l]; i++) for (let j = 0; j < sizes[l + 1]; j++) {
        const v = P[l].W[i][j], foc = o.focus && o.focus[0] === l + 1 && o.focus[1] === j;
        s += `<line class="ag-e${on ? " on" : ""}" data-l="${l + 1}" x1="${COLS[l] + 22}" y1="${NY(sizes[l], i)}" x2="${COLS[l + 1] - 22}" y2="${NY(sizes[l + 1], j)}" stroke="${v < 0 ? neg : pos}" stroke-width="${(0.7 + 4.4 * Math.abs(v) / maxW).toFixed(2)}" stroke-opacity="${on ? (foc || !o.focus ? 0.95 : 0.4) : 0.16}"><title>W${l + 1}[${i + 1},${j + 1}] = ${f(v)}</title></line>`;
      }
      const bx = (COLS[l] + COLS[l + 1]) / 2 - 16;
      for (let j = 0; j < sizes[l + 1]; j++) s += `<line class="ag-e${on ? " on" : ""}" data-l="${l + 1}" x1="${bx}" y1="30" x2="${COLS[l + 1] - 22}" y2="${NY(sizes[l + 1], j)}" stroke="${P[l].b[j] < 0 ? neg : pos}" stroke-width="1.1" stroke-dasharray="3 3" stroke-opacity="${on ? 0.7 : 0.14}"><title>b${l + 1}[${j + 1}] = ${f(P[l].b[j])}</title></line>`;
      s += `<g><rect x="${bx - 15}" y="18" width="30" height="22" rx="11" fill="${bg}" stroke="${on ? ink : line}"/><text x="${bx}" y="33" text-anchor="middle" class="ag-nh" fill="${ink}">+1</text></g>`;
    }
    for (let l = 0; l < 5; l++) for (let i = 0; i < sizes[l]; i++) {
      const has = l < reach, here = o.focus ? o.focus[0] === l && o.focus[1] === i : false;
      const v = l === 0 ? F.A[0][pt][i] : (o.show && o.show[l] === "z") ? F.Z[l - 1][pt][i] : F.A[l][pt][i];
      const lab = l === 0 ? `x${"₁₂"[i]}` : l === 4 ? "ŷ" : `h${"¹²³"[l - 1]}${"₁₂₃₄"[i]}`;
      s += `<g class="ag-n" data-l="${l}"><circle cx="${COLS[l]}" cy="${NY(sizes[l], i)}" r="22" fill="${here ? M.mix(bg, acc, 0.18) : bg}" stroke="${here ? acc : has ? ink : line}" stroke-width="${here ? 3 : 1.5}"/>`;
      s += `<text x="${COLS[l]}" y="${NY(sizes[l], i) - 5}" text-anchor="middle" class="ag-nl" fill="${ink2}">${lab}</text><text x="${COLS[l]}" y="${NY(sizes[l], i) + 11}" text-anchor="middle" class="ag-nv" fill="${has ? ink : ink2}">${has ? f(v, 2) : "?"}</text>`;
      if (o.back && l >= 1 && B.D[l - 1] && l >= (o.backFrom ?? 1)) s += `<text x="${COLS[l]}" y="${NY(sizes[l], i) + 38}" text-anchor="middle" class="ag-nd" fill="${acc}">δ ${f(B.D[l - 1][pt][i], 3)}</text>`;
      s += `</g>`;
    }
    const heads = ["input", ...S.acts.map((a, i) => `hidden ${i + 1} · ${AM.NAMES[a]}`), "output · sigmoid"];
    heads.forEach((h, l) => { s += `<text x="${COLS[l]}" y="322" text-anchor="middle" class="ag-nh" fill="${ink2}">${h}</text>`; });
    if (o.back) s += `<line x1="${COLS[4] - 10}" y1="8" x2="${COLS[0] + 10}" y2="8" stroke="${acc}" stroke-width="2" marker-end="url(#${svg.id}-arr)"/>`;
    svg.innerHTML = s;
    if (o.animate && MO && MO.on()) {
      const sel = o.active === "all" ? svg.querySelectorAll(".ag-e") : svg.querySelectorAll(`.ag-e[data-l="${o.active}"]`);
      MO.draw(sel, { dir: o.back ? "back" : "fwd", gap: 7, duration: 560 });
    }
  };

  // ================================================================== 1. the architecture of the agent
  function archSVG() {
    const svg = $("#ag-arch"), t = AG.turn(), E = t.E, cfg = E.config, Tn = t.Tn;
    const css = M.css, ink = css("--ink"), ink2 = css("--ink-2"), bg = css("--bg"), line = css("--line-strong"), acc = css("--accent");
    const box = (id, x, y, w, h, title, sub, cls = "") => `<g class="ag-part ${cls}" data-part="${id}" tabindex="0" role="button" aria-label="${esc(title + ": " + sub.replace(/<[^>]+>/g, ""))}"><rect x="${x}" y="${y}" width="${w}" height="${h}" rx="10"/><text x="${x + 12}" y="${y + 21}" class="ag-pt">${esc(title)}</text>${sub ? `<text x="${x + 12}" y="${y + 39}" class="ag-ps">${sub}</text>` : ""}</g>`;
    const K = n => n.toLocaleString("en");
    const D = cfg.d_model, H = cfg.n_heads, FF = cfg.d_ff, V = cfg.vocab_size, CTX = cfg.context_length;
    const blk = 2 * D + (D * 3 * D + 3 * D) + (D * D + D) + 2 * D + (D * FF + FF) + (FF * D + D);
    let s = `<defs><marker id="ag-ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="${ink2}"/></marker></defs>`;
    // the harness
    s += `<g class="ag-zone"><rect x="12" y="104" width="318" height="356" rx="16"/><text x="28" y="128" class="ag-zt">Harness · ordinary code</text></g>`;
    s += box("user", 12, 16, 318, 64, "You", `“${X.question}”`, "ag-user");
    s += box("template", 28, 142, 286, 52, "Template", "&lt;|user|&gt; question &lt;|assistant|&gt; …");
    s += box("parse", 28, 206, 286, 52, "Parse the reply", "/^&lt;tool&gt;([a-z]+) (…)&lt;\\/tool&gt;$/");
    s += box("tool", 28, 270, 286, 52, "Tool: weather(city)", "h = Σ k·code(cₖ),  t = 35 + h mod 70");
    s += box("memory", 28, 334, 136, 52, "Memory", "facts, rewrites");
    s += box("retry", 178, 334, 136, 52, "Retries", "check, redraw");
    s += box("loop", 28, 398, 286, 48, "Loop", "call → result → call again, until an answer");
    // the context window: 64 cells
    s += `<g class="ag-part ag-ctx" data-part="context" tabindex="0" role="button" aria-label="Context window: ${CTX} token positions"><rect x="352" y="104" width="190" height="356" rx="16"/><text x="366" y="128" class="ag-pt">Context window</text><text x="366" y="146" class="ag-ps">${CTX} positions</text>`;
    const roleOf = i => (i < t.c2.tokens.length ? t.c2.tokens[i].role : "");
    for (let i = 0; i < CTX; i++) { const r = Math.floor(i / 8), c = i % 8; s += `<rect class="ag-cell r-${roleOf(i)}" data-i="${i}" x="${366 + c * 21}" y="${160 + r * 21}" width="18" height="18" rx="4"/>`; }
    s += `<text x="366" y="352" class="ag-ps" id="ag-ctx-n">${t.c1.tokens.length} prompt tokens</text><text x="366" y="372" class="ag-ps">KV cache: ${K(t.T.cached)} of ${K(t.T.plain)}</text><text x="366" y="390" class="ag-ps">positions computed</text></g>`;
    // the language model
    s += `<g class="ag-zone"><rect x="564" y="16" width="424" height="534" rx="16"/><text x="580" y="40" class="ag-zt">Language model · ${K(153344)} weights</text></g>`;
    s += box("tokenizer", 580, 52, 392, 46, "Tokenizer (byte pair encoding)", `text → ids, ${V} pieces, 0 weights`);
    s += box("embed", 580, 108, 392, 46, "Embedding  E[id] + P[pos]", `${V}×${D} + ${CTX}×${D} = ${K(V * D + CTX * D)} weights`);
    [0, 1].forEach(l => {
      const y = 166 + l * 146;
      s += `<g class="ag-zone ag-blk"><rect x="580" y="${y}" width="392" height="136" rx="12"/><text x="594" y="${y + 18}" class="ag-zt">Block ${l + 1} · ${K(blk)} weights</text></g>`;
      s += box(`attn${l}`, 594, y + 26, 364, 48, `Layer norm → attention, ${H} heads`, `QKV ${D}×${3 * D}, out ${D}×${D}, causal mask, + residual`);
      s += box(`mlp${l}`, 594, y + 80, 364, 48, `Layer norm → MLP ${D}→${FF}→${D}`, `GELU on ${FF} neurons, + residual`);
    });
    s += box("head", 580, 462, 392, 40, "Final norm → logits h Eᵀ → softmax", "");
    s += `<text x="592" y="497" class="ag-ps">${V} scores, tied to the embedding</text>`;
    s += box("sample", 580, 508, 392, 34, "Pick the next token (greedy)", "");
    // the neuron zoom: every MLP neuron is the XOR network's unit
    s += `<g class="ag-zoom" data-part="neuron"><circle cx="545" cy="320" r="0"/></g>`;
    // arrows (paths the packet rides)
    const P = {
      ask: "M171,80 L171,142", toCtx: "M314,168 L352,168", toLM: "M542,180 L580,75", gen: "M776,542 L776,556 L548,556 L548,420", out: "M542,300 L314,232",
      call: "M171,258 L171,270", res: "M28,296 L18,296 L18,168 L28,168", ans: "M314,224 L330,224 L330,48",
    };
    Object.entries(P).forEach(([k, d]) => { s += `<path class="ag-wire" data-w="${k}" d="${d}" fill="none" stroke="${line}" stroke-width="1.6" marker-end="url(#ag-ah)"/>`; });
    s += `<g class="ag-pkt" aria-hidden="true" style="display:none"><rect x="-46" y="-12" width="92" height="24" rx="12" fill="${acc}"/><text x="0" y="5" text-anchor="middle" class="ag-pkt-t" fill="${css("--on-accent")}"></text></g>`;
    svg.innerHTML = s;
    svg.querySelectorAll(".ag-part").forEach(g => {
      const go = () => { const k = ARCH.findIndex(a => a.part === g.dataset.part || (a.parts || []).includes(g.dataset.part)); if (k >= 0) archWalk.go(k); };
      g.addEventListener("click", go); g.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); go(); } });
    });
    return { paths: P };
  }

  // the packet rides one wire (or jumps there with reduced motion)
  function ride(wire, label) {
    const svg = $("#ag-arch"), pk = svg.querySelector(".ag-pkt"), path = svg.querySelector(`.ag-wire[data-w="${wire}"]`);
    pk.querySelector("text").textContent = label;
    if (!path) { pk.style.display = "none"; return; }
    pk.style.display = "";
    const L = path.getTotalLength(), end = path.getPointAtLength(L);
    if (!MO || !MO.on()) { pk.setAttribute("transform", `translate(${end.x},${end.y})`); return; }
    const s = { p: 0 };
    MO.anime.animate(s, { p: 1, duration: 900, ease: "inOutCubic", onUpdate: () => { const q = path.getPointAtLength(s.p * L); pk.setAttribute("transform", `translate(${q.x},${q.y})`); } });
    MO.draw(path, { duration: 700 });
  }

  // a step with no wire: the packet sits on the top-right corner of the part it is in, like a badge
  function park(part, label) {
    const svg = $("#ag-arch"), pk = svg.querySelector(".ag-pkt"), g = svg.querySelector(`.ag-part[data-part="${part}"]`);
    pk.querySelector("text").textContent = label;
    if (!g) return;
    const b = g.getBBox(), x = b.x + b.width - 52, y = b.y;
    pk.style.display = "";
    if (!MO || !MO.on()) { pk.setAttribute("transform", `translate(${x},${y})`); return; }
    const m = /translate\(([-\d.]+),\s*([-\d.]+)\)/.exec(pk.getAttribute("transform") || ""), s = { x: m ? +m[1] : x, y: m ? +m[2] : y };
    MO.anime.animate(s, { x, y, duration: 600, ease: "inOutCubic", onUpdate: () => pk.setAttribute("transform", `translate(${s.x},${s.y})`) });
  }

  // the steps of the architecture, each with the real numbers of the turn
  let ARCH = [], archWalk = null;
  function archSteps() {
    const t = AG.turn(), E = t.E, cfg = E.config, D = cfg.d_model, H = cfg.n_heads, HD = D / H, FF = cfg.d_ff, V = cfg.vocab_size, CTX = cfg.context_length;
    const c1 = t.c1, c2 = t.c2, ids = t.ids, Tn = t.Tn, last = Tn - 1, cap = t.cap, w = t.w;
    const tok0 = Array.from(w["embed.tok"].slice(ids[0] * D, ids[0] * D + 4)), pos0 = Array.from(w["embed.pos"].slice(0, 4)), x0 = t.row(cap.embed, 0, D).slice(0, 4);
    const xl = t.row(cap.stream[0], last, D), mu = xl.reduce((a, b) => a + b, 0) / D, sd = Math.sqrt(xl.reduce((a, b) => a + (b - mu) ** 2, 0) / D + 1e-5);
    const att0 = cap.attention[0][0][last], topA = att0.map((a, j) => [a, j]).sort((a, b) => b[0] - a[0]).slice(0, 3);
    const pre = t.row(cap.mlpPre[0], last, FF), up = t.row(cap.mlpHidden[0], last, FF), fired = pre.filter(v => v > 0).length, kmax = pre.indexOf(Math.max(...pre));
    const call = c1.steps, m = c1.math, pieces = c1.tokens.map(x => x.piece);
    const tokChips = toks => `<span class="ag-toks">${toks.map(x => `<span class="ag-tk r-${x.role}">${esc(vis(x.piece))}<small>${x.id}</small></span>`).join("")}</span>`;
    ARCH = [
      { part: "user", wire: null, pkt: "question", title: "You ask", group: "Input",
        html: `<p>The agent starts with plain text: <q>${esc(X.question)}</q>, ${new TextEncoder().encode(X.question).length} bytes of UTF-8. Nothing has been computed yet.</p>` },
      { part: "template", wire: "ask", pkt: "template", title: "The harness fills its template", group: "Harness",
        eq: String.raw`\text{prompt} = \texttt{<|user|>} \,\Vert\, q \,\Vert\, \texttt{<|assistant|>}`,
        html: `<p>The harness is ordinary code around the model. It wraps the question in the template the model was trained on. The special markers tell the model who is speaking.</p>${tokChips(c1.tokens)}` },
      { part: "context", wire: "toCtx", pkt: `${Tn} tokens`, title: "The context window", group: "Context",
        eq: String.raw`c = (t_1, \dots, t_{${Tn}}), \qquad |c| \le ${CTX}`,
        html: `<p>The template becomes ${Tn} token ids and fills ${Tn} of the ${CTX} positions. Everything the model can know about this conversation has to be in these positions: it has no other memory.</p>` },
      { part: "tokenizer", wire: "toLM", pkt: "ids", title: "Tokenizer: text to ids", group: "LLM",
        eq: `\\text{ids} = (${ids.join(", ")})`,
        html: `<p>Byte pair encoding: the text's bytes, then ${E.nMerges} learned merges, ${V} pieces in all. The special markers have their own ids.</p>` },
      { part: "embed", wire: null, pkt: "11 × 64", title: "Embedding: ids to vectors", group: "LLM",
        eq: String.raw`X_{t} = E_{\text{id}_t} + P_{t} \in \mathbb{R}^{${D}}, \qquad X \in \mathbb{R}^{${Tn} \times ${D}}`,
        num: String.raw`\begin{aligned} X_{1,1:4} &= ${pm([tok0])} \\ &\quad + ${pm([pos0])} \\ &= ${pm([x0])}\end{aligned}`,
        html: `<p>Each id picks one row of the embedding table (${V} × ${D}); each position adds its own row. ${Tn} tokens become a ${Tn} × ${D} matrix: the <em>residual stream</em> every block reads and adds to.</p>`, mx: { M: t.mat(cap.embed, D), title: "X = embedding + position", rows: pieces } },
      { part: "attn0", wire: null, pkt: "attention", title: "Block 1: attention", group: "LLM",
        eq: String.raw`\begin{gathered}A_h = \mathrm{softmax}\Big(\frac{Q_h K_h^{\top}}{\sqrt{${HD}}} + M\Big) \\ M_{ij} = \begin{cases} 0 & j \le i \\ -\infty & j > i \end{cases}\end{gathered}`,
        num: String.raw`\begin{gathered}\text{layer norm of the last row:} \\ \mu = ${tn(mu, 4)},\ \sigma = ${tn(sd, 4)} \\ \text{largest weights in row } ${Tn}\text{ of } A_1\text{:} \\ ${topA.map(([a, j]) => `${tn(a, 3)}\\ \\text{at “${texs(vis(pieces[j]))}”}`).join(" \\\\ ")}\end{gathered}`,
        html: `<p>Layer norm, then one product gives queries, keys and values (${D} × ${3 * D}). Each of the ${H} heads compares every position's query with the keys of itself and earlier positions only (the causal mask), turns the scores into weights with softmax and mixes the values. The heads are joined, projected (${D} × ${D}) and <b>added</b> to the stream.</p>`, mx: { M: cap.attention[0][0], title: "Block 1, head 1: attention weights", rows: pieces, sel: [last, topA[0][1]] } },
      { part: "mlp0", wire: null, pkt: "MLP", title: "Block 1: the MLP, 256 neurons", group: "LLM",
        eq: String.raw`\mathrm{MLP}(x) = \mathrm{GELU}(x W_{\uparrow} + b_{\uparrow})\, W_{\downarrow} + b_{\downarrow}`,
        num: String.raw`\begin{gathered}\text{last token: } ${fired} \text{ of } ${FF} \text{ sums are positive} \\ \text{largest } z_{${kmax + 1}} = ${tn(pre[kmax])} \to \mathrm{GELU} = ${tn(up[kmax])}\end{gathered}`,
        html: `<p>Every one of the ${FF} neurons is exactly the unit of Part 1: a weighted sum plus a bias, then an activation (GELU here). Up to ${FF}, back down to ${D}, added to the stream.</p>`, mx: { M: t.mat(cap.mlpHidden[0], FF), title: "Block 1: the 256 GELU outputs", rows: pieces }, parts: ["neuron"] },
      { part: "attn1", wire: null, pkt: "block 2", title: "Block 2: the same again", group: "LLM", parts: ["mlp1"],
        eq: String.raw`x \leftarrow x + \mathrm{Attn}(\mathrm{LN}_1(x)), \qquad x \leftarrow x + \mathrm{MLP}(\mathrm{LN}_2(x))`,
        html: `<p>The second block has its own weights and the same shapes. Stacking blocks is what "deep" means: block 2 reads what block 1 wrote into the stream.</p>`, mx: { M: cap.attention[1][0], title: "Block 2, head 1: attention weights", rows: pieces } },
      { part: "head", wire: null, pkt: "768 scores", title: "Logits and softmax", group: "LLM",
        eq: String.raw`\ell = \mathrm{LN}_f(x_{${Tn}})\, E^{\top} \in \mathbb{R}^{${V}}, \qquad p_v = \frac{e^{\ell_v}}{\sum_u e^{\ell_u}}`,
        num: `\\begin{gathered}${t.top.map(o => `p(\\text{“${texs(vis(o.piece))}”}) = ${tn(o.p, 4)}`).join(" \\\\ ")}\\end{gathered}`,
        html: `<p>Only the last position's vector is needed to predict what comes next. It is compared with every row of the same embedding table (the weights are <em>tied</em>), giving ${V} scores; softmax turns them into chances.</p>` },
      { part: "sample", wire: "gen", pkt: `“${vis(call[0].piece)}”`, title: "Pick a token, append it, repeat", group: "LLM",
        eq: String.raw`t_{n+1} = \arg\max_v\, p_v, \qquad c \leftarrow c \,\Vert\, t_{n+1}`,
        html: `<p>Greedy: take the most likely piece, append it to the context and run the whole model again. ${call.length} passes write the reply one piece at a time:</p><span class="ag-toks">${call.map(s => `<span class="ag-tk r-call">${esc(vis(s.piece))}<small>${(100 * s.p).toFixed(1)}%</small></span>`).join("")}</span>` },
      { part: "parse", wire: "out", pkt: "reply", title: "The harness reads the reply", group: "Harness",
        eq: String.raw`\texttt{${texs(c1.reply)}} \;\mapsto\; \text{weather}(\text{“${c1.arg}”})`,
        html: `<p>A regular expression decides what kind of reply this is: a tool call (this one), a malformed call, or a final answer.</p>` },
      { part: "tool", wire: "call", pkt: c1.result, title: "The tool runs", group: "Harness",
        eq: String.raw`\begin{gathered}h = \sum_k k\cdot\text{code}(c_k) = ${m.h} \\ t = 35 + (${m.h} \bmod 70) = ${m.t} \\ \text{sky} = \text{SKIES}[${m.h} \bmod 8] = \text{${m.sky}}\end{gathered}`,
        html: `<p>The tool is plain arithmetic on the city's letters (no internet here), so you can redo it by hand. Result: <b>${esc(c1.result)}</b>.</p>` },
      { part: "loop", wire: "res", pkt: "result", parts: ["memory", "retry"], title: "The loop: paste the result back", group: "Harness",
        eq: String.raw`\begin{aligned} c' = {} & \texttt{<|user|>} q \texttt{<|assistant|>}\ \text{call}\ \texttt{<|end|>} \\ & \texttt{<|user|>result: } r \texttt{<|assistant|>}\end{aligned}`,
        html: `<p>The harness pastes the call and its result back into a new prompt of ${c2.tokens.length} tokens and calls the model again.</p>${tokChips(c2.tokens)}` },
      { part: "context", wire: "toLM", pkt: `${c2.tokens.length} tokens`, title: "Second pass: the context holds the result", group: "Context",
        eq: String.raw`\text{positions computed: } ${t.T.plain} \text{ without a cache}, \ ${t.T.cached} \text{ with a key/value cache}`,
        html: `<p>With a key/value cache, positions already seen are not computed again: only the new tokens are. Same answer, ${(t.T.plain / t.T.cached).toFixed(1)} times less work.</p>`, ctx: c2.tokens.length },
      { part: "user", wire: "ans", pkt: "answer", title: "The answer", group: "Output",
        html: `<p>The model writes a plain sentence, the parser sees no tool call, and the loop stops:</p><p class="ag-answer">${esc(t.T.answer)}</p><p class="small">${c1.steps.length + c2.steps.length} tokens written in ${2} model calls, ${t.T.plain} token positions computed (${t.T.cached} with the cache).</p>` },
    ];
  }

  function showArch(k) {
    const st = ARCH[k], svg = $("#ag-arch"), t = AG.turn();
    svg.querySelectorAll(".ag-part").forEach(g => g.classList.toggle("hot", g.dataset.part === st.part || (st.parts || []).includes(g.dataset.part)));
    const n = st.ctx || t.Tn;
    svg.querySelectorAll(".ag-cell").forEach(c => c.classList.toggle("on", +c.dataset.i < n));
    $("#ag-ctx-n").textContent = `${n} of 64 positions used`;
    if (st.wire) ride(st.wire, st.pkt); else park(st.part, st.pkt);
    const box = $("#ag-astep");
    box.innerHTML = `<p class="ns-t"><span class="ns-g" data-g="${st.group === "LLM" ? "fwd" : st.group === "Harness" ? "learn" : st.group === "Context" ? "enc" : "out"}">${st.group}</span>${esc(st.title)}</p>${st.html}${st.eq ? M.tex(st.eq) : ""}${st.num ? M.tex(st.num) : ""}<div class="ag-mx"></div>`;
    if (st.mx) M.matrix(box.querySelector(".ag-mx"), st.mx.M, { title: st.mx.title, rowLabels: st.mx.rows.map((p, i) => `${i + 1}: ${vis(p)}`), row: st.mx.M.length - 1, sel: st.mx.sel, sweep: true, max: 18 });
    M.texAll(box);
    if (MO) MO.reveal(box.querySelectorAll("p, .mx-tex, .ag-toks"), { gap: 40 });
  }

  // ================================================================== 2. the network picture with a swap per layer
  function netPicture() {
    const host = $("#ag-acts");
    host.innerHTML = [0, 1, 2].map(l => `<div class="seg wrap" role="group" aria-label="Activation of hidden layer ${l + 1}"><span class="seg-l">Hidden ${l + 1}</span>${AM.ACTS.map(a => `<button type="button" data-layer="${l}" data-act="${a}" aria-pressed="false">${AM.NAMES[a]}</button>`).join("")}</div>`).join("")
      + `<div class="seg wrap" role="group" aria-label="Which XOR point to follow"><span class="seg-l">Point</span>${XOR.x.map((x, i) => `<button type="button" data-pt="${i}" aria-pressed="false">(${x.join(", ")}) → ${XOR.y[i]}</button>`).join("")}</div>`
      + `<div class="seg" role="group" aria-label="Weights to show"><span class="seg-l">Weights</span><button type="button" data-tr="0" aria-pressed="true">starting</button><button type="button" data-tr="1" aria-pressed="false">after training</button></div>`;
    host.addEventListener("click", e => {
      const b = e.target.closest("button"); if (!b) return;
      if (b.dataset.act) AG.S.acts[+b.dataset.layer] = b.dataset.act;
      if (b.dataset.pt) AG.S.pt = +b.dataset.pt;
      if (b.dataset.tr) AG.S.trained = b.dataset.tr === "1";
      AG.emit();
    });
    AG.on(drawNet);
    drawNet();
  }
  function drawNet() {
    const S = AG.S, n = AG.net();
    $$("#ag-acts button").forEach(b => b.setAttribute("aria-pressed", b.dataset.act ? String(S.acts[+b.dataset.layer] === b.dataset.act) : b.dataset.pt ? String(+b.dataset.pt === S.pt) : String((b.dataset.tr === "1") === S.trained)));
    const P = S.trained ? n.Pt : n.P0, F = S.trained ? n.Ft : n.F, B = S.trained ? n.Bt : n.B;
    AG.netSVG($("#ag-net"), { P, F, B, active: "all", animate: true });
    // the chance of 1 over the whole square, before and after training
    field($("#ag-field0"), n.P0, "starting weights");
    field($("#ag-field1"), n.Pt, `after ${AM.EPOCHS.toLocaleString("en")} steps`);
    const ok = n.run.right === 4 && n.run.loss < AM.SOLVED;
    $("#ag-net-cap").innerHTML = `${S.acts.map(a => AM.NAMES[a]).join(" → ")}: loss ${f(n.L, 4)} at the start, ${f(n.Lt, 5)} after ${AM.EPOCHS.toLocaleString("en")} steps of gradient descent (η = ${AM.LR}). ${ok ? `<b>Solved</b> at step ${n.run.first}.` : `<b>Not solved</b>: ${n.run.right} of 4 points right.`} ${AM.nParams()} weights and biases.`;
    curves();
  }
  // the decision field: rows from y = 1 at the top
  AG.field = field;
  function field(cv, P, label, o = {}) {
    if (!cv) return;
    const acts = o.acts || AG.S.acts, task = o.task || XOR, Fd = AM.field(P, acts, 41), r = devicePixelRatio || 1, W = cv.clientWidth || 180, H = W;
    cv.width = W * r; cv.height = H * r; cv.style.height = H + "px";
    const g = cv.getContext("2d"); g.setTransform(r, 0, 0, r, 0, 0);
    const neg = M.css("--neg"), pos = M.css("--pos"), zero = M.css("--zero"), ink = M.css("--ink"), bg = M.css("--bg"), n = Fd.length, c = W / n;
    Fd.forEach((row, i) => row.forEach((p, j) => { g.fillStyle = M.mix(zero, p < 0.5 ? neg : pos, Math.min(1, Math.abs(p - 0.5) * 2)); g.fillRect(j * c, i * c, c + 0.5, c + 0.5); }));
    // the 0.5 border
    g.strokeStyle = ink; g.lineWidth = 1.5;
    for (let i = 0; i < n - 1; i++) for (let j = 0; j < n - 1; j++) {
      const a = Fd[i][j] > 0.5, b = Fd[i][j + 1] > 0.5, d = Fd[i + 1][j] > 0.5;
      if (a !== b) { g.beginPath(); g.moveTo((j + 1) * c, i * c); g.lineTo((j + 1) * c, (i + 1) * c); g.stroke(); }
      if (a !== d) { g.beginPath(); g.moveTo(j * c, (i + 1) * c); g.lineTo((j + 1) * c, (i + 1) * c); g.stroke(); }
    }
    task.x.forEach((pt, k) => {
      const x = 6 + pt[0] * (W - 12), y = 6 + (1 - pt[1]) * (H - 12), one = task.y[k] === 1;
      g.beginPath(); g.arc(x, y, task.x.length > 4 ? 3.6 : 7, 0, 7); g.fillStyle = one ? pos : bg; g.fill(); g.lineWidth = 2; g.strokeStyle = one ? bg : neg; g.stroke();
    });
    cv.setAttribute("aria-label", `${label}: the network's chance of 1 over the square, blue below 0.5 and pink above, with the ${task.x.length} training points`);
    const cap = cv.parentElement.querySelector("figcaption"); if (cap) cap.textContent = label;
  }
  // each hidden layer's activation and its slope, with this point's four sums on the curve
  function curves() {
    const S = AG.S, n = AG.net(), F = S.trained ? n.Ft : n.F, css = M.css, W = 240, Hh = 150;
    $("#ag-curves").innerHTML = S.acts.map((a, l) => {
      const lo = -4, hi = 4, ys = [];
      for (let k = 0; k <= 80; k++) { const z = lo + (hi - lo) * k / 80; ys.push(AM.act(a, z), AM.slope(a, z, AM.act(a, z))); }
      const yl = Math.min(-1.1, ...ys), yh = Math.max(1.1, ...ys.map(v => Math.min(v, 4)));
      const Xs = z => 8 + (W - 16) * (z - lo) / (hi - lo), Ys = v => 8 + (Hh - 16) * (1 - (Math.max(yl, Math.min(yh, v)) - yl) / (yh - yl));
      const path = fn => Array.from({ length: 81 }, (_, k) => { const z = lo + (hi - lo) * k / 80; return `${k ? "L" : "M"}${Xs(z).toFixed(1)},${Ys(fn(z)).toFixed(1)}`; }).join(" ");
      const zs = F.Z[l][S.pt];
      return `<figure class="ag-cv"><figcaption>Hidden ${l + 1}: ${AM.NAMES[a]} <span class="small">(and its slope, dashed)</span></figcaption><svg viewBox="0 0 ${W} ${Hh}" role="img" aria-label="${AM.NAMES[a]} and its slope from z = −4 to 4, with this point's four sums marked">
        <line x1="${Xs(lo)}" y1="${Ys(0)}" x2="${Xs(hi)}" y2="${Ys(0)}" stroke="${css("--line")}"/><line x1="${Xs(0)}" y1="${Ys(yl)}" x2="${Xs(0)}" y2="${Ys(yh)}" stroke="${css("--line")}"/>
        <path class="ag-cf" data-line="${path(z => z)}" d="${path(z => AM.act(a, z))}" fill="none" stroke="${css("--ink")}" stroke-width="2"/>
        <path d="${path(z => AM.slope(a, z, AM.act(a, z)))}" fill="none" stroke="${css("--accent")}" stroke-width="1.6" stroke-dasharray="5 4"/>
        ${zs.map(z => `<circle cx="${Xs(Math.max(lo, Math.min(hi, z)))}" cy="${Ys(AM.act(a, z))}" r="4.2" fill="${css("--a-hand")}"><title>z = ${f(z)} → ${f(AM.act(a, z))}</title></circle>`).join("")}
      </svg></figure>`;
    }).join("");
    if (MO && MO.on()) $$("#ag-curves .ag-cf").forEach(p => MO.morph(p, p.dataset.line, p.getAttribute("d"), { delay: 120 }));
  }

  // ================================================================== start
  function start() {
    archSVG(); archSteps();
    archWalk = M.walker($("#ag-awalk"), ARCH, showArch, { ms: 3400 });
    netPicture();
    let resize = 0;
    addEventListener("resize", () => { clearTimeout(resize); resize = setTimeout(() => { const n = AG.net(); field($("#ag-field0"), n.P0, "starting weights"); field($("#ag-field1"), n.Pt, `after ${AM.EPOCHS.toLocaleString("en")} steps`); }, 150); });
    new MutationObserver(() => { archSVG(); showArch(archWalk.k); drawNet(); }).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
  }
  AG.ready = start;
})();
