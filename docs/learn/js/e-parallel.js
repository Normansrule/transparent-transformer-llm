/* Track E: how bigger AIs run (docs/learn/parallel.html). The build ran every split with js/parallel.js and checked
   it against the Python record (#pa-data). "Play the decoding" and "Try it" run the splits here, on docs/engine.js's
   weights. Every number is a button (why.js): press it to see its recipe and what it was made from. */
(function () {
  "use strict";
  const $ = s => document.querySelector(s), $$ = s => Array.from(document.querySelectorAll(s));
  const X = JSON.parse($("#pa-data").textContent), E = window.Engine, WHY = window.WHY, MO = window.MO;
  const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
  const vis = s => String(s).replace(/ /g, "␣");
  const K = n => Math.round(n).toLocaleString("en"), pct = v => Math.round(100 * v) + "%";
  const C = X.cfg, D = C.d_model, H = C.n_heads, F = C.d_ff, L = C.n_layers;
  const P = window.PAR.make(C), w = E.weights("aligned");
  let uid = 0;
  const num = (shown, spec) => { const k = "pa" + (uid++); WHY.add(k, spec); return `<button type="button" class="why-n" data-why="${k}">${esc(shown)}</button>`; };
  const sel = (attr, v) => $$(`[${attr}]`).forEach(b => b.setAttribute("aria-pressed", b.getAttribute(attr) === String(v)));

  // ------------------------------------------------------------------ 1. tensor parallel
  function drawTP(n) {
    const r = X.tp.find(t => t.workers === n), hp = H / n, groups = 16, gp = groups / n;
    const heads = Array.from({ length: H }, (_, h) => `<span class="pa-h k${Math.floor(h / hp)}">head ${h + 1}</span>`).join("");
    const neur = Array.from({ length: groups }, (_, g) => `<i class="pa-n k${Math.floor(g / gp)}" title="neurons ${g * 16 + 1}–${g * 16 + 16}"></i>`).join("");
    const diffSpec = { title: `largest logit difference, ${n} worker${n > 1 ? "s" : ""} against 1`, value: r.js_diff === 0 ? "0 (bit for bit)" : r.js_diff.toExponential(2),
      eq: String.raw`\max_v |z^{(${n})}_v - z^{(1)}_v| = ${r.js_diff === 0 ? "0" : r.js_diff.toExponential(2).replace(/e([+-])(\d+)/, (_, s, d) => `\\times 10^{${s === "-" ? "-" : ""}${d}}`)}`,
      note: n === 1 ? "One worker runs engine.js's pass operation for operation." : `Over all ${C.vocab_size} logits of the last token. The browser adds in float32; Python, in float64, gets ${r.max_diff.toExponential(1)}. Same products, different order of addition.`,
      root: "the lesson model's logits for the question", src: "parallel.js forward(w, ids, n)" };
    $("#pa-tp").innerHTML = `<div class="pa-legend">${Array.from({ length: n }, (_, k) => `<span class="pa-key k${k}">worker ${k + 1}</span>`).join("")}</div>
      <div class="pa-blk"><p class="small">Each of the ${L} blocks: ${H} attention heads and ${F} MLP neurons (in groups of 16), coloured by the worker that holds them.</p><div class="pa-heads">${heads}</div><div class="pa-neur">${neur}</div></div>
      <div class="tbl-wrap" tabindex="0" role="group" aria-label="Tensor parallel, measured"><table class="tbl cd-t"><tbody>
        <tr><td>block weights per worker</td><td>${num(K(r.block_weights_per_worker), { title: "weights each worker stores, per block", value: K(r.block_weights_per_worker), eq: String.raw`\tfrac{1}{${n}}(d \cdot 3d + 3d + d^2 + d \cdot F + F + F \cdot d) + 6d`, note: "Its shards of the four matrices, plus the layer norms and the two output biases, which every worker keeps a copy of.", root: "the model's shapes", src: "parallel.py tp_shards" })}</td></tr>
        <tr><td>numbers summed per token (all-reduce)</td><td>${num(K(r.allreduce_per_token), { title: "numbers all-reduced per token", value: K(r.allreduce_per_token), eq: String.raw`2 \text{ per block} \times L \times d = 2 \cdot ${L} \cdot ${D} = ${r.allreduce_per_token}`, note: n === 1 ? "With one worker there is nothing to sum." : "After the attention projection and after the MLP's down projection.", src: "parallel.py tp_shards" })}${n === 1 ? " (none needed)" : ""}</td></tr>
        <tr><td>sent per worker per token (ring)</td><td>${K(r.ring_sent_per_worker)}</td></tr>
        <tr><td>largest logit difference</td><td>${num(r.js_diff === 0 ? "0" : r.js_diff.toExponential(1), diffSpec)}</td></tr>
        <tr><td>answer</td><td class="cd-a">${esc(r.answer)}</td></tr></tbody></table></div>`;
    if (MO) MO.pop($$("#pa-tp .pa-h, #pa-tp .pa-n"), { gap: 14, from: 0.7 });
  }
  $$("[data-n]").forEach(b => b.addEventListener("click", () => { sel("data-n", b.dataset.n); drawTP(+b.dataset.n); }));
  drawTP(2);

  // ------------------------------------------------------------------ 2. pipeline
  const PP = X.pp;
  $("#pa-pp").innerHTML = `<p class="small">Worker 1 holds the embedding and block 1; worker 2 holds block 2 and the head. Worker 1 sends its activations, ${num(`${PP.handoff[0]} × ${PP.handoff[1]} = ${PP.handoff[0] * PP.handoff[1]} numbers`, { title: "the handoff between stages", value: `${PP.handoff[0] * PP.handoff[1]} numbers`, eq: String.raw`T \times d = ${PP.handoff[0]} \times ${PP.handoff[1]}`, note: "The residual stream after block 1, for every token of the question. Nothing else crosses.", root: "the lesson model's forward pass", src: "parallel.js forwardPP" })}, and worker 2 finishes the pass. The logits are the whole model's, <b>bit for bit</b>: the same operations, on two machines.</p>
    <p class="small">Work per stage for the ${X.T}-token question, in multiply-adds: a block ${num(K(PP.st3[1]), { title: "multiply-adds in one block", value: K(PP.st3[1]), eq: String.raw`T(3d^2 + d^2 + 2dF) + \tfrac{T(T+1)}{2}\cdot 2d = ${K(PP.st3[1])}`, root: "the model's shapes", src: "parallel.py stage_macs" })}, the head ${num(K(PP.st3[2]), { title: "multiply-adds in the head", value: K(PP.st3[2]), eq: String.raw`T \cdot d \cdot V = ${X.T} \cdot ${D} \cdot ${C.vocab_size} = ${K(PP.st3[2])}`, note: "Scoring all 768 tokens costs as much as a whole block.", src: "parallel.py stage_macs" })}.</p>`;
  const ST = { st: 3, m: PP.MICRO.length - 2, bt: "continuous" };
  function drawGantt() {
    const s = (ST.st === 3 ? PP.sch3 : PP.sch2)[ST.m], costs = ST.st === 3 ? PP.st3 : PP.st2, p = costs.length;
    $("#pa-m-v").textContent = s.m;
    const sv = $("#pa-gantt"), W = Math.max(300, sv.clientWidth || 640), R = 30, Hh = p * R + 34, Lm = 70, x = t => Lm + (W - Lm - 10) * t / s.total;
    sv.setAttribute("viewBox", `0 0 ${W} ${Hh}`); sv.style.height = Hh + "px";
    sv.innerHTML = Array.from({ length: p }, (_, k) => `<text class="cd-ax" x="4" y="${k * R + 20}" style="text-anchor:start">worker ${k + 1}</text><rect class="pa-lane" x="${Lm}" y="${k * R + 4}" width="${W - Lm - 10}" height="${R - 8}" rx="4"/>`).join("") +
      s.cells.map(c => `<rect class="pa-cell m${c.micro % 4}" x="${x(c.start)}" y="${c.stage * R + 4}" width="${Math.max(1, x(c.end) - x(c.start) - 0.6)}" height="${R - 8}" rx="3"/>`).join("") +
      `<text class="cd-ax" x="${Lm}" y="${Hh - 8}" style="text-anchor:start">time →  (one box per micro-batch; colours repeat every 4)</text>`;
    $("#pa-gantt-cap").innerHTML = `${p} stages, ${s.m} micro-batch${s.m > 1 ? "es" : ""}: the workers are idle ${num(pct(s.bubble), { title: "bubble: the share of worker time spent idle", value: (100 * s.bubble).toFixed(1) + "%", eq: String.raw`1 - \frac{\sum_s c_s}{p \cdot t_{\text{end}}} = ${s.bubble.toFixed(4)}, \qquad \frac{p-1}{m+p-1} = ${s.formula.toFixed(4)} \ (\text{equal stages})`, note: ST.st === 2 ? "Unbalanced stages: worker 2 has the block and the head, so worker 1 waits." : "The head on its own worker makes the three stages nearly equal, so the formula holds.", root: "counted multiply-adds, not timed", src: "parallel.js gpipe = parallel.py gpipe" })} of the time. With equal stages the formula gives ${pct(s.formula)}.`;
    if (MO) MO.pop($$("#pa-gantt .pa-cell"), { gap: Math.max(4, 200 / s.cells.length), from: 0.6 });
  }
  $$("[data-st]").forEach(b => b.addEventListener("click", () => { ST.st = +b.dataset.st; sel("data-st", ST.st); drawGantt(); }));
  $("#pa-m").addEventListener("input", e => { ST.m = +e.target.value; drawGantt(); });
  drawGantt();

  // ------------------------------------------------------------------ 3. data parallel (recorded)
  const DP = X.dp;
  $("#pa-dp").innerHTML = `<caption class="small">Recorded by parallel.py (NumPy, float32 weights): one batch of ${DP.n_seq} windows of ${DP.T} tokens of the training text, mean loss ${DP.loss.toFixed(4)}. Every step, the workers all-reduce ${K(DP.numbers)} gradient numbers: one per weight.</caption>
    <thead><tr><th>workers</th><th>windows each</th><th>each worker's loss</th><th>largest gradient difference</th><th>largest gradient</th></tr></thead><tbody>${DP.rows.map(r => `<tr><td>${r.workers}</td><td>${r.per_worker}</td><td class="cd-a">${r.losses.map(l => l.toFixed(3)).join(", ")}</td><td>${num(r.max_diff === 0 ? "0" : r.max_diff.toExponential(1), { title: `largest difference: mean of ${r.workers} workers' gradients against the whole batch's`, value: r.max_diff.toExponential(2), eq: String.raw`\max \left| \tfrac{1}{${r.workers}}\textstyle\sum_k g_k - g \right| = ${r.max_diff.toExponential(2).replace(/e([+-])(\d+)/, (_, s, d) => `\\times 10^{${s === "-" ? "-" : ""}${d}}`)}`, note: `Over all ${K(DP.numbers)} gradient numbers; the largest gradient is ${r.max_grad.toFixed(3)}. The gap is float32 rounding: the same sums, grouped differently.`, root: "recorded: parallel.py data_parallel (rerun by tests/test_parallel.py)", src: "parallel.py data_parallel" })}</td><td>${r.max_grad.toFixed(3)}</td></tr>`).join("")}</tbody>`;

  // ------------------------------------------------------------------ 4. experts (recorded)
  const ex = X.ex.filter(e => e.seed === 0);
  $("#pa-ex").innerHTML = `<p class="small">Our model has no experts, so this part uses the recorded mixture-of-experts runs of the course (moe.py: 4 expert MLPs per block, trained on eight novels). Put one expert on each of 4 workers: every token travels to its expert's worker, and a step waits for the busiest one.</p>` +
    ex.map(e => `<section class="ns-card pa-exc"><h4>${esc(e.name)}</h4><p class="small">${K(e.params)} weights, ${K(e.active)} used per token.</p>
      ${e.shares.map((s, i) => `<div class="hs-bar"><span class="hs-bl">worker ${i + 1}</span><span class="hs-bt"><i class="k${i}" style="width:${(100 * s / Math.max(...e.shares)).toFixed(1)}%"></i></span><span class="hs-bv">${(100 * s).toFixed(1)}%</span></div>`).join("")}
      <p class="small">Busiest worker ${(100 * Math.max(...e.shares)).toFixed(1)}% against a fair 25%: the others wait, ${num(pct(e.balance) + " busy", { title: "share of worker time doing work", value: (100 * e.balance).toFixed(1) + "%", eq: String.raw`\frac{\text{mean share}}{\text{max share}} = \frac{${(1 / e.shares.length).toFixed(3)}}{${Math.max(...e.shares).toFixed(3)}} = ${e.balance.toFixed(3)}`, root: "recorded: the trained router's choices on held-out text (moe.json)", src: "parallel.py experts" })}. With capacity factor 1 (each expert takes at most a fair share), ${num((100 * e.dropped_c1).toFixed(1) + "%", { title: "tokens over capacity", value: (100 * e.dropped_c1).toFixed(1) + "%", eq: String.raw`\sum_e \max(0, s_e - \tfrac{1}{4}) = ${e.dropped_c1.toFixed(4)}`, note: "Switch-style capacity: tokens beyond it skip the expert (the residual stream carries them on).", src: "parallel.py experts" })} of tokens would overflow.</p></section>`).join("");

  // ------------------------------------------------------------------ 5. the paged cache
  const M = X.mem;
  $("#pa-req").innerHTML = `<thead><tr><th>request</th><th>prompt</th><th>written</th><th>pages</th><th>answer</th></tr></thead><tbody>${X.reqs.map((r, i) => `<tr><td class="cd-a pa-q">${esc(r.q)}</td><td>${r.prompt}</td><td>${r.gen}</td><td>${M.pages[i]}</td><td class="cd-a">${esc(r.answer)}</td></tr>`).join("")}</tbody>`;
  const cells = (n, used, cls) => Array.from({ length: n }, (_, k) => `<i class="${k < used ? cls : ""}"></i>`).join("");
  $("#pa-mem").innerHTML = `<div class="cd-two"><section class="ns-card"><h4>Reserved up front: the whole window</h4>${X.reqs.map(r => `<div class="hs-cells pa-row">${cells(C.context_length, r.prompt + r.gen, "on")}</div>`).join("")}
      <p class="small">${num(K(M.contiguous), { title: "cache numbers reserved, contiguous", value: K(M.contiguous), eq: String.raw`8 \times ${C.context_length} \times ${M.per_token} = ${K(M.contiguous)}`, note: `${M.per_token} numbers per token: a key and a value of width ${D} in each of the ${L} blocks.`, src: "parallel.py memory" })} numbers, ${pct(M.waste_contiguous)} never used.</p></section>
    <section class="ns-card"><h4>Pages of ${M.page}, taken as needed</h4>${X.reqs.map((r, i) => `<div class="hs-cells pa-row">${cells(M.pages[i] * M.page, r.prompt + r.gen, "on")}</div>`).join("")}
      <p class="small">${num(K(M.paged), { title: "cache numbers reserved, paged", value: K(M.paged), eq: String.raw`${M.page} \cdot (${M.pages.join(" + ")}) \cdot ${M.per_token} = ${K(M.paged)}`, note: "Only the end of each request's last page is unused.", src: "parallel.py memory" })} numbers, ${pct(M.waste_paged)} never used. ${K(M.used)} are really needed.</p></section></div>`;
  function drawDec(n) {
    const d = X.dec, pos0 = X.T, upto = d.ids.slice(0, n);
    const total = pos0 + upto.length, pages = Math.ceil(total / M.page);
    $("#pa-dec").innerHTML = `<p class="small">Decoding the question with a paged cache. Prompt: ${pos0} tokens; each step adds one key and value per block. Page table: [${Array.from({ length: pages }, (_, k) => k).join(", ")}]. Every step's logits equal the full pass <b>bit for bit</b> (checked when this page was built).</p>
      <div class="pa-pages">${Array.from({ length: pages }, (_, pg) => `<div class="pa-page"><small>page ${pg}</small><div class="hs-cells">${Array.from({ length: M.page }, (_, k) => { const p = pg * M.page + k; return `<i class="${p < pos0 ? "on" : p < total ? "gen" : ""}"></i>`; }).join("")}</div></div>`).join("")}</div>
      <p class="cd-ans">${esc(E.decode(upto.filter(t => t !== X.end)).trim()) || "…"}</p>`;
  }
  drawDec(X.dec.ids.length);
  $("#pa-dec-play").addEventListener("click", () => {
    const n = X.dec.ids.length;
    if (!MO || !MO.on()) { drawDec(n); return; }
    let i = 0; const go = () => { drawDec(++i); if (i < n) setTimeout(go, 110); }; go();
  });

  // ------------------------------------------------------------------ 6. batching
  const B = X.bat;
  function drawBat() {
    const sv = $("#pa-bat"), W = Math.max(300, sv.clientWidth || 640), R = 26, S = B.slots, Hh = S * R + 30, Lm = 56;
    const steps = ST.bt === "static" ? B.static_steps : B.continuous_steps, x = t => Lm + (W - Lm - 10) * t / B.static_steps;
    const bars = [];
    if (ST.bt === "static") { let t0 = 0; B.static_groups.forEach(g => { g.requests.forEach((r, k) => { bars.push({ r, k, s: t0, e: t0 + B.gen[r], hold: t0 + g.steps }); }); t0 += g.steps; }); }
    else { const free = new Array(S).fill(0); B.timeline.forEach(t => { const k = free.findIndex(f => f <= t.start); free[k] = t.end; bars.push({ r: t.request, k, s: t.start, e: t.end, hold: t.end }); }); }
    sv.setAttribute("viewBox", `0 0 ${W} ${Hh}`); sv.style.height = Hh + "px";
    sv.innerHTML = Array.from({ length: S }, (_, k) => `<text class="cd-ax" x="4" y="${k * R + 17}" style="text-anchor:start">slot ${k + 1}</text>`).join("") +
      bars.map(b => `<rect class="pa-idle" x="${x(b.e)}" y="${b.k * R + 4}" width="${Math.max(0, x(b.hold) - x(b.e))}" height="${R - 8}" rx="3"/><rect class="pa-cell m${b.r % 4}" x="${x(b.s)}" y="${b.k * R + 4}" width="${x(b.e) - x(b.s) - 1}" height="${R - 8}" rx="3"/><text class="pa-rt" x="${x(b.s) + 4}" y="${b.k * R + 17}">${b.r + 1}</text>`).join("") +
      `<line class="hs-grid" x1="${x(steps)}" x2="${x(steps)}" y1="0" y2="${S * R}"/><text class="cd-ax" x="${Lm}" y="${Hh - 6}" style="text-anchor:start">decoding steps → (pale: a slot held but idle)</text>`;
    const busy = ST.bt === "static" ? B.static_busy : B.continuous_busy;
    $("#pa-bat-cap").innerHTML = `${ST.bt === "static" ? "Static: batches of 4 start together and hold their slots until the longest answer is done" : "Continuous: each finished request's slot goes to the next one at the next step"}. ${num(steps + " steps", { title: `${ST.bt} batching: decoding steps for all eight answers`, value: String(steps), eq: ST.bt === "static" ? String.raw`\sum_{\text{batches}} \max_i g_i = ${B.static_groups.map(g => g.steps).join(" + ")} = ${steps}` : String.raw`\text{simulated step by step} = ${steps}`, note: `Answer lengths (tokens written, including <|end|>): ${B.gen.join(", ")}, ${B.useful} in all.`, root: "the eight real greedy answers of the lesson model", src: "parallel.js batching = parallel.py batching" })}, slots busy ${pct(busy)} of the time.`;
  }
  $$("[data-bt]").forEach(b => b.addEventListener("click", () => { ST.bt = b.dataset.bt; sel("data-bt", ST.bt); drawBat(); }));
  drawBat();

  // ------------------------------------------------------------------ by hand
  const h = X.byHand, sumA = h.parts.reduce((a, b) => a + b, 0);
  $("#pa-hand").innerHTML = `<ol class="cd-hand">
    <li><p>Worker 1 holds heads 1 and 2: rows 1 to 32 of W<sub>proj</sub>. Its partial sum for this number: <b>${h.parts[0].toFixed(6)}</b>. Worker 2 holds heads 3 and 4, rows 33 to 64: <b>${h.parts[1].toFixed(6)}</b>.</p></li>
    <li><p>The all-reduce adds them and the bias ${h.b.toFixed(6)}: ${h.b.toFixed(6)} + ${h.parts[0].toFixed(6)} + ${h.parts[1].toFixed(6)} = <b>${(h.b + sumA).toFixed(6)}</b>. One worker adds the same 64 products in one run, from row 1 to row 64.</p></li>
    <li><p>The MLP does the same with neurons 1 to 128 and 129 to 256: ${h.mparts.map(v => v.toFixed(6)).join(" + ")} + bias ${h.bd.toFixed(6)} = <b>${(h.bd + h.mparts.reduce((a, b) => a + b, 0)).toFixed(6)}</b>.</p></li>
    <li><p>That is ${2 * D} numbers per token per block crossing between the workers, and nothing else.</p></li></ol>`;

  // ------------------------------------------------------------------ try it
  let tn = 2;
  $$("[data-tn]").forEach(b => b.addEventListener("click", () => { tn = +b.dataset.tn; sel("data-tn", tn); }));
  $("#pa-run").addEventListener("click", () => {
    const q = $("#pa-q").value.trim() || X.q, ids = E.encode(E.formatPrompt(q)).slice(-C.context_length + 8), out = $("#pa-run-out");
    const a = P.greedy(w, ids, X.end, 32, tn), b = P.decodePaged(w, ids, X.end, 32), whole = E.forward(w, ids, false).logits, split = P.forward(w, ids, tn);
    let md = 0; for (let i = 0; i < whole.length; i++) md = Math.max(md, Math.abs(whole[i] - split[i]));
    const txt = s => E.decode(s.filter(t => t !== X.end)).trim();
    out.innerHTML = `<p class="small">${tn} workers (tensor parallel): largest first-token logit difference ${md.toExponential(1)}.</p><p class="cd-ans">${esc(txt(a))}</p>
      <p class="small">Paged cache (${b.pages} page${b.pages > 1 ? "s" : ""} of 16): ${txt(b.ids) === txt(a) ? "the same answer" : "a different answer: “" + esc(txt(b.ids)) + "”"}.</p>`;
    if (MO) MO.reveal(Array.from(out.children), { y: 8, gap: 60 });
  });
  let rt; addEventListener("resize", () => { clearTimeout(rt); rt = setTimeout(() => { drawGantt(); drawBat(); }, 150); });
})();
