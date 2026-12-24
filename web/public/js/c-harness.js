/* Track C: every step of a harness (docs/learn/harness-steps.html). The build computed and checked every measured
   number (#hs-data) with js/hsteps.js; "Play the call", "Run one turn" and "Draw one call" run docs/engine.js here.
   Every number is a button (why.js): press it to see its recipe and what it was made from. */
(function () {
  "use strict";
  const $ = s => document.querySelector(s), $$ = s => Array.from(document.querySelectorAll(s));
  const X = JSON.parse($("#hs-data").textContent), E = window.Engine, A = window.ToolAgent, HS = window.HSTEPS, WHY = window.WHY, MO = window.MO;
  const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
  const vis = s => String(s).replace(/ /g, "␣").replace(/\n/g, "↵");
  const texs = s => String(s).replace(/[\\{}$&#^_%~]/g, "");
  const pc = p => (100 * p).toFixed(p > 0.999 && p < 1 ? 2 : 1) + "%";
  const K = n => Math.round(n).toLocaleString("en");
  const CTX = X.ctx, T = X.turn, [C1, C2] = T.calls, ROLE = X.roleName;
  let uid = 0;
  const num = (shown, spec) => { const k = "hs" + (uid++); WHY.add(k, spec); return `<button type="button" class="why-n" data-why="${k}">${esc(shown)}</button>`; };

  // ------------------------------------------------------------------ 1. the template
  const roles = ["special", "question", "call", "harness", "result", "prefix"];
  $("#hs-legend").innerHTML = roles.map(r => `<span class="hs-key r-${r}">${ROLE[r]}</span>`).join("");
  function tokSpec(c, i, which) {
    const t = c.tokens[i];
    return { title: `prompt ${which}, token ${i + 1} of ${c.tokens.length}`, value: `id ${t.id} “${vis(t.piece)}”`,
      eq: t.role === "special" ? String.raw`\text{${texs(t.piece)}} \to \text{id } ${t.id} \ \text{(special: never made from typed text)}` : String.raw`\text{“${texs(vis(t.piece))}”} \to \text{id } ${t.id}`,
      shape: `position ${i} of the ${CTX}-token window`, note: `Written by: ${ROLE[t.role]}. ${t.role === "special" ? "The template's markers are the only way the model knows who is speaking." : t.role === "result" ? "Pasted in by the harness: the model did not write this." : t.role === "call" ? "The model's own call from the step before, pasted back so it can see what it asked." : ""}`,
      root: t.role === "question" ? "the question you typed" : t.role === "result" ? "the tool's output" : "the harness's template", src: "hsteps.js labelled() = harness_steps.py labelled_ids()" };
  }
  const chips = (c, which) => c.tokens.map((t, i) => `<span class="cd-tok hs-t r-${t.role}">${num(vis(t.piece), tokSpec(c, i, which))}<small>${t.id}</small></span>`).join("");
  function meter(el, n, gen) {
    const cells = Array.from({ length: CTX }, (_, i) => `<i class="${i < n ? "on" : i < n + gen ? "gen" : ""}"></i>`).join("");
    el.innerHTML = `<div class="hs-cells" aria-hidden="true">${cells}</div><p class="small">${n} prompt tokens + ${gen} written = ${n + gen} of the ${CTX}-token window.</p>`;
  }
  $("#hs-p1").innerHTML = chips(C1, 1);
  meter($("#hs-m1"), C1.tokens.length, C1.steps.length);
  $("#hs-pre").innerHTML = `<thead><tr><th>text in front</th><th>prompt tokens</th><th>the model's first reply</th><th>a good call?</th></tr></thead><tbody>${X.pre.map(p => `<tr><td class="cd-a">${p.prefix ? `<code>${esc(p.prefix)}</code>` : "(none)"}</td><td>${num(p.n, { title: "prompt tokens", value: String(p.n), eq: String.raw`${p.n_prefix} + ${p.n - p.n_prefix} = ${p.n}`, note: `${p.n_prefix} tokens of text in front, then the template with the question.`, root: "a count of ids", src: "engine.js encode" })}</td><td class="cd-a"><code>${esc(p.reply)}</code></td><td>${p.ok ? "yes" : p.kind === "tool" ? `no: city “${esc(p.arg)}”` : `no: ${p.kind === "final" ? "no call at all" : "broken"}`}</td></tr>`).join("")}</tbody>`;

  // ------------------------------------------------------------------ 2. the call, token by token
  function stepSpec(c, k) {
    const s = c.steps[k], best = s.top[0], second = s.top[1];
    return { title: `written token ${k + 1}: “${vis(s.piece)}”`, value: pc(s.p),
      eq: String.raw`p(\text{“${texs(vis(s.piece))}”} \mid ${s.window} \text{ tokens}) = \mathrm{softmax}(z)_{${s.id}} = ${s.p.toFixed(5)}`,
      shape: `the largest of ${E.V} chances`, note: `Greedy writing takes the most likely token. Runner-up: “${esc(vis(second.id === X.end ? "<|end|>" : E.piece(second.id)))}” at ${pc(second.p)}.`,
      root: "the model's forward pass over the window", src: "hsteps.js write() = harness_steps.py write()" };
  }
  const gen = (c, n) => c.steps.slice(0, n).map((s, k) => `<button type="button" class="hs-w${s.p < 0.9 ? " unsure" : ""}" data-c="${c === C1 ? 1 : 2}" data-k="${k}" aria-label="token ${k + 1}: ${esc(s.piece)}, ${pc(s.p)}"><b>${esc(vis(s.piece))}</b><small>${pc(s.p)}</small></button>`).join("");
  function drawTop(cn, k) {
    const c = cn === 1 ? C1 : C2, s = c.steps[k], el = $(cn === 1 ? "#hs-top1" : "#hs-g2 + .hs-top") || $("#hs-top1");
    el.innerHTML = `<p class="small">Token ${k + 1}: the model's five best guesses (${s.window} tokens in the window). ${num(pc(s.p), stepSpec(c, k))} for the one written.</p>` +
      s.top.map(t => `<div class="hs-bar"><span class="hs-bl">${esc(vis(t.id === X.end ? "<|end|>" : E.piece(t.id)))}</span><span class="hs-bt"><i style="width:${(100 * t.p).toFixed(2)}%"></i></span><span class="hs-bv">${pc(t.p)}</span></div>`).join("");
    $$(`.hs-w[data-c="${cn}"]`).forEach(b => b.classList.toggle("sel", +b.dataset.k === k));
  }
  $("#hs-g1").innerHTML = gen(C1, C1.steps.length);
  $("#hs-g2").innerHTML = gen(C2, C2.steps.length);
  $("#hs-g2").insertAdjacentHTML("afterend", `<div class="hs-top"></div>`);
  document.addEventListener("click", e => { const b = e.target.closest(".hs-w[data-c]"); if (b) drawTop(+b.dataset.c, +b.dataset.k); });
  drawTop(1, 1); drawTop(2, 0);
  $("#hs-play").addEventListener("click", () => {
    const n = C1.steps.length;
    if (!MO || !MO.on()) { $("#hs-g1").innerHTML = gen(C1, n); drawTop(1, n - 1); return; }
    let i = 0; const go = () => { $("#hs-g1").innerHTML = gen(C1, ++i); drawTop(1, i - 1); MO.pop([$$("#hs-g1 .hs-w").pop()], { from: 0.6 }); if (i < n) setTimeout(go, 420); };
    go();
  });

  // ------------------------------------------------------------------ 3. parse
  const bad = Object.values(X.ret).flatMap(r => r.rows.flatMap(x => x.drafts)).find(d => d.kind === "malformed");
  const parseCard = (label, text, out, cls) => `<section class="ns-card hs-pc ${cls}"><h4>${label}</h4><p><code>${esc(text)}</code></p><p class="small">${out}</p></section>`;
  $("#hs-parse").innerHTML = `<pre class="code" tabindex="0"><code>reply starts with "&lt;"?  yes → must match  ^&lt;tool&gt;([a-z]+) ([^&lt;&gt;]{1,40})&lt;/tool&gt;$   no → final answer</code></pre><div class="cd-two">
    ${parseCard("This turn's first reply", C1.reply, `→ a <b>tool call</b>: name <code>${esc(C1.tool)}</code>, argument <code>${esc(C1.arg)}</code>.`, "ok")}
    ${bad ? parseCard("A broken draft (temperature 1.5 or 2)", bad.reply, "→ <b>malformed</b>: it starts like a call but does not match, so nothing runs.", "no") : ""}
    ${parseCard("This turn's second reply", C2.reply, "→ a <b>final answer</b>: the loop stops.", "ok")}</div>`;

  // ------------------------------------------------------------------ 4. the tool
  const m = C1.math;
  const hSpec = { title: `h for “${m.city}”`, value: K(m.h), eq: String.raw`\sum_i \mathrm{code}(c_i)\cdot i = ${m.terms.map(t => t.v).join(" + ")} = ${m.h}`, note: "A hash of the letters: different for every city, so a test can tell whether the model copied the result.", root: "the city name the model wrote", src: "agent.js weather()" };
  $("#hs-tool").innerHTML = `<p class="small">weather(“${esc(m.city)}”) is not a model: it is ten lines of code. Each letter's code point times its position, added up:</p>
    <div class="hs-hash">${m.terms.map(t => `<span class="tile"><b>${esc(vis(t.ch))}</b><span>${t.cp} × ${t.k}</span><span>= ${t.v}</span></span>`).join("")}</div>
    <p class="hs-sum">h = ${num(K(m.h), hSpec)} · degrees = 35 + (${m.h} mod 70) = 35 + ${m.h % 70} = ${num(m.t, { title: "degrees", value: String(m.t), eq: String.raw`35 + (${m.h} \bmod 70) = 35 + ${m.h % 70} = ${m.t}`, from: [{ label: "h", spec: hSpec }], src: "agent.js weather()" })} · sky = SKIES[${m.h} mod 8 = ${m.sky_i}] = <b>${esc(m.sky)}</b></p>
    <p class="cd-ans">${esc(C1.result)}</p>`;

  // ------------------------------------------------------------------ 5. the loop
  $("#hs-p2").innerHTML = chips(C2, 2);
  meter($("#hs-m2"), C2.tokens.length, C2.steps.length);
  (function loop() {
    const sv = $("#hs-loop"), W = 640, H = 150, nodes = [["prompt", 60], ["model", 190], ["parse", 320], ["tool", 450], ["paste back", 580]];
    sv.setAttribute("viewBox", `0 0 ${W} ${H}`);
    sv.innerHTML = `<defs><marker id="hs-ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" class="hs-arh"/></marker></defs>
      ${nodes.slice(0, -1).map(([, x], i) => `<line class="hs-ln" x1="${x + 48}" y1="50" x2="${nodes[i + 1][1] - 48}" y2="50" marker-end="url(#hs-ar)"/>`).join("")}
      <path class="hs-ln back" d="M${nodes[4][1]},72 C${nodes[4][1]},130 ${nodes[0][1]},130 ${nodes[0][1]},72" marker-end="url(#hs-ar)"/>
      <line class="hs-ln" x1="${nodes[2][1]}" y1="28" x2="${nodes[2][1]}" y2="8" marker-end="url(#hs-ar)"/>
      ${nodes.map(([t, x]) => `<g class="hs-nd"><rect x="${x - 48}" y="32" width="96" height="36" rx="10"/><text x="${x}" y="55">${t}</text></g>`).join("")}
      <text class="hs-lt" x="${nodes[2][1] + 8}" y="16">final answer: stop</text>
      <text class="hs-lt" x="${W / 2}" y="${H - 6}">this turn: ${T.calls.length} model calls, ${T.calls.filter(c => c.kind === "tool").length} tool call</text>`;
    if (MO) MO.draw(Array.from(sv.querySelectorAll(".hs-ln")), { duration: 700, gap: 150 });
  })();

  // ------------------------------------------------------------------ 6. the cache
  const cacheSpec = (c, i, key) => ({ title: `call ${i + 1}: positions computed ${key === "plain" ? "without" : "with"} a cache`, value: K(c[key]),
    eq: key === "plain" ? String.raw`\sum_{k=0}^{${c.steps.length - 1}} \min(${c.tokens.length} + k, ${CTX}) = ${c.plain}` : String.raw`\sum_k (\text{window}_k - \text{reused}_k) = ${c.cached}`,
    note: key === "plain" ? `One forward pass per written token (${c.steps.length} tokens), each over the whole window.` : (i === 0 ? "The first pass computes the whole prompt; each later pass computes one new position." : "This call's prompt starts with the first call's window, so those positions are reused too."),
    root: "a count of positions", src: "harness_steps.py turn()" });
  $("#hs-cache").innerHTML = `<div class="tbl-wrap" tabindex="0" role="group" aria-label="Positions computed per call"><table class="tbl cd-t"><thead><tr><th>call</th><th>prompt tokens</th><th>written</th><th>positions, no cache</th><th>positions, with cache</th></tr></thead><tbody>
    ${T.calls.map((c, i) => `<tr><td>${i + 1}</td><td>${c.tokens.length}</td><td>${c.steps.length}</td><td>${num(K(c.plain), cacheSpec(c, i, "plain"))}</td><td>${num(K(c.cached), cacheSpec(c, i, "cached"))}</td></tr>`).join("")}
    <tr class="on"><td>turn</td><td></td><td>${T.calls.reduce((s, c) => s + c.steps.length, 0)}</td><td>${K(T.plain)}</td><td>${K(T.cached)}</td></tr></tbody></table></div>
    <div class="hs-two-bars"><div class="hs-bar"><span class="hs-bl">no cache</span><span class="hs-bt"><i style="width:100%"></i></span><span class="hs-bv">${K(T.plain)}</span></div><div class="hs-bar"><span class="hs-bl">with cache</span><span class="hs-bt"><i style="width:${(100 * T.cached / T.plain).toFixed(1)}%"></i></span><span class="hs-bv">${K(T.cached)}</span></div></div>
    <p class="small">The cache keeps each position's keys and values, so a pass only computes what is new: ${(T.plain / T.cached).toFixed(1)} times fewer positions for the same answer, token for token.</p>`;

  // ------------------------------------------------------------------ 7. the window over a conversation
  const ST = { st: "memory", tp: "1.5" };
  const STN = { raw: "Raw history: every earlier turn is pasted in front, and the model keeps only the last " + CTX + " tokens.", fresh: "Only the question: earlier turns are left out, so a follow-up has nothing to refer to.", memory: "A working memory: the harness keeps three facts (task, city, degrees) and rewrites a follow-up into a full question." };
  function drawChat(anim) {
    const ts = X.chat[ST.st], ok = X.right[ST.st];
    $("#hs-chat").innerHTML = `<p class="small">${STN[ST.st]} ${ok.filter(Boolean).length} of ${ts.length} answers right.</p>` + ts.map((t, i) => {
      const last = t.calls[t.calls.length - 1], n = Math.max(...t.calls.map(c => c.n)), over = Math.max(0, n - CTX);
      const cells = Array.from({ length: Math.min(n, 96) }, (_, k) => `<i class="${k < over ? "cut" : "on"}"></i>`).join("");
      return `<section class="hs-turn ${ok[i] ? "ok" : "no"}"><header><b>Turn ${i + 1}</b> <q>${esc(t.question)}</q>${t.asked !== t.question ? ` <span class="hs-rw">→ asked as <q>${esc(t.asked)}</q></span>` : ""}</header>
        <div class="hs-cells" aria-hidden="true">${cells}</div>
        <p class="small">Longest prompt: ${num(n + " tokens", { title: `turn ${i + 1}: longest prompt`, value: `${n} tokens`, eq: over ? String.raw`${n} - ${CTX} = ${over} \text{ tokens cut from the front}` : String.raw`${n} \le ${CTX}`, note: over ? "The model is given only the last " + CTX + " tokens: the start of the template and the start of the question are gone." : "It fits.", root: "a count of ids", src: "agent_harness.js session()" })}${over ? `, <b>${over} cut</b> from the front` : ""}. ${t.calls.length} model call${t.calls.length > 1 ? "s" : ""}.</p>
        <p class="cd-ans">${esc(t.answer) || "(nothing)"}</p><p class="small hs-v">${ok[i] ? "Right." : `Wrong: the right answer is “${esc(X.want[i])}”.`}</p></section>`;
    }).join("");
    if (anim && MO) MO.reveal($$("#hs-chat .hs-turn"), { y: 10, gap: 80 });
  }
  $$("[data-st]").forEach(b => b.addEventListener("click", () => { ST.st = b.dataset.st; $$("[data-st]").forEach(x => x.setAttribute("aria-pressed", x === b)); drawChat(true); }));
  drawChat(false);

  // ------------------------------------------------------------------ 8. retries
  function drawRet() {
    const R = X.ret[ST.tp];
    $("#hs-ret").innerHTML = `<thead><tr><th>city</th><th>greedy</th>${Array.from({ length: X.tries }, (_, a) => `<th>try ${a + 1} (seed ${a + 1})</th>`).join("")}</tr></thead><tbody>${R.rows.map(r => `<tr><td>${esc(r.city)}</td><td class="hs-d ${r.greedy_ok ? "ok" : "no"}"><code>${esc(r.greedy.replace(/^<tool>weather /, "").replace(/<\/tool>$/, ""))}</code></td>${r.drafts.map(d => `<td class="hs-d ${d.ok ? "ok" : d.fixable ? "fix" : "no"}" title="${esc(d.why)}"><code>${esc(d.reply.length > 44 ? d.reply.slice(0, 42) + "…" : d.reply)}</code><small>${d.ok ? "passes" : esc(d.why)}</small></td>`).join("")}</tr>`).join("")}
      <tr class="on"><td>good after</td><td>${R.greedy_ok}/${R.rows.length}</td>${R.within.map((v, k) => `<td>${num(`${v}/${R.rows.length}`, { title: `temperature ${ST.tp}: cities with a good call within ${k + 1} tries`, value: `${v} of ${R.rows.length}`, eq: String.raw`\#\{\text{cities} : \exists\, a \le ${k + 1},\ \text{draft}_a \text{ passes}\} = ${v}`, note: `With the argument check fixing names too: ${R.repaired[k]} of ${R.rows.length}.`, root: "seeded draws (mulberry32) through Engine.sampleNext", src: "hsteps.js retries() = harness_steps.py retries()" })}</td>`).join("")}</tr></tbody>`;
  }
  $$("[data-tp]").forEach(b => b.addEventListener("click", () => { ST.tp = b.dataset.tp; $$("[data-tp]").forEach(x => x.setAttribute("aria-pressed", x === b)); drawRet(); }));
  drawRet();
  function drawCurve() {
    const sv = $("#hs-curve"), W = Math.max(300, sv.clientWidth || 600), H = 190, L = 34, B = 30, TOP = 14;
    const N = X.ret[X.temps[0]].rows.length, xs = k => L + (W - L - 70) * k / (X.tries - 1), ys = v => TOP + (H - TOP - B) * (1 - v / N);
    sv.setAttribute("viewBox", `0 0 ${W} ${H}`); sv.style.height = H + "px";
    // label each curve at its end; push labels apart so none overlap (12 px apart)
    const ly = X.temps.map(t => ys(X.ret[String(t)].within[X.tries - 1]) + 4), order = ly.map((y, i) => i).sort((a, b) => ly[a] - ly[b]);
    order.forEach((i, k) => { if (k && ly[i] < ly[order[k - 1]] + 12) ly[i] = ly[order[k - 1]] + 12; });
    const lines = X.temps.map((t, i) => { const R = X.ret[String(t)]; return `<polyline class="hs-cv c${i}" points="${R.within.map((v, k) => `${xs(k)},${ys(v)}`).join(" ")}"/><polyline class="hs-cv c${i} dash" points="${R.repaired.map((v, k) => `${xs(k)},${ys(v)}`).join(" ")}"/><text class="hs-cl c${i}" x="${xs(X.tries - 1) + 4}" y="${ly[i]}">τ ${t}</text>`; }).join("");
    sv.innerHTML = `${[0, N / 2, N].map(v => `<line class="hs-grid" x1="${L}" x2="${W - 70}" y1="${ys(v)}" y2="${ys(v)}"/><text class="cd-ax" x="${L - 8}" y="${ys(v) + 4}">${v}</text>`).join("")}
      ${Array.from({ length: X.tries }, (_, k) => `<text class="cd-ax" x="${xs(k)}" y="${H - 8}">${k + 1} ${k ? "tries" : "try"}</text>`).join("")}${lines}`;
    if (MO) MO.draw(Array.from(sv.querySelectorAll(".hs-cv")), { duration: 800, gap: 80 });
  }
  drawCurve();

  // ------------------------------------------------------------------ by hand
  const w0 = C1.steps[0];
  $("#hs-hand").innerHTML = `<ol class="cd-hand">
    <li><p>The call names “${esc(m.city)}”. Multiply each letter's code point by its position and add: ${m.terms.map(t => `${t.cp}·${t.k}`).join(" + ")} = <b>${m.h}</b>.</p></li>
    <li><p>${m.h} mod 70 = ${m.h % 70}, so the temperature is 35 + ${m.h % 70} = <b>${m.t}</b>. ${m.h} mod 8 = ${m.sky_i}, and SKIES[${m.sky_i}] = <b>${esc(m.sky)}</b> (SKIES = ${X.skies.join(", ")}). The tool returns “${esc(C1.result)}”.</p></li>
    <li><p>Without a cache, call 1 runs ${C1.steps.length} passes over windows of ${C1.tokens.length}, ${C1.tokens.length + 1}, …, ${C1.tokens.length + C1.steps.length - 1} tokens: ${C1.steps.map((_, k) => C1.tokens.length + k).join(" + ")} = <b>${C1.plain}</b> positions. With a cache: the first pass computes all ${C1.tokens.length}, then 1 new position per token: ${C1.tokens.length} + ${C1.steps.length - 1} = <b>${C1.cached}</b>.</p></li>
    <li><p>Call 2's prompt (${C2.tokens.length} tokens) starts with call 1's last window, so only the new positions are computed: ${C2.cached} instead of ${C2.plain}. The whole turn: <b>${T.cached}</b> instead of <b>${T.plain}</b>.</p></li></ol>`;

  // ------------------------------------------------------------------ try it
  const tw = E.weights("tools");
  $("#hs-run").addEventListener("click", () => {
    const q = $("#hs-q").value.trim() || X.q, pre = $("#hs-sys").value, out = $("#hs-run-out"), parts = [];
    const tr = [], END = X.end;
    for (let n = 0; n < 4; n++) {
      const ids = E.encode(pre + A.buildPrompt(q, tr)), st = HS.write(E, tw, ids), reply = HS.textOf(E, st), p = A.parse(reply);
      parts.push(`<p class="small">Call ${n + 1}: ${ids.length} tokens in${ids.length > CTX ? ` (${ids.length - CTX} cut)` : ""} → <code>${esc(reply) || "(nothing)"}</code> (${p.kind})</p>`);
      if (p.kind !== "tool") { parts.push(`<p class="cd-ans">${esc(reply) || "(nothing)"}</p>`); break; }
      const res = A.TOOLS[p.name] ? A.TOOLS[p.name](p.arg) : `error: no tool named ${p.name}`;
      parts.push(`<p class="small">Tool: ${esc(p.name)}(“${esc(p.arg)}”) → “${esc(res)}”${A.repairArgument(q, p.arg) !== p.arg ? ` <b>(the argument is not in your question: the check would change it to “${esc(A.repairArgument(q, p.arg))}”)</b>` : ""}</p>`);
      tr.push([reply, res]);
    }
    out.innerHTML = parts.join("") + `<p class="small">The tool-use model, greedy. The weather tool is canned: it is a hash of the letters, not live data.</p>`;
    if (MO) MO.reveal(Array.from(out.children), { y: 8, gap: 60 });
  });
  $("#hs-t").addEventListener("input", e => { $("#hs-t-v").textContent = (+e.target.value).toFixed(1); });
  $("#hs-draw").addEventListener("click", () => {
    const q = $("#hs-q").value.trim() || X.q, T0 = +$("#hs-t").value, seed = 1 + Math.floor(Math.random() * 10000);
    const ids = HS.draft(E, tw, E.encode(A.buildPrompt(q)), T0, seed), reply = E.decode(ids.filter(i => i !== X.end)).trim(), c = HS.checkDraft(A, q, reply);
    $("#hs-draw-out").innerHTML = `<p><code>${esc(reply)}</code></p><p class="small">Temperature ${T0.toFixed(1)}, seed ${seed}: ${c.ok ? "the harness accepts it." : `rejected: ${esc(c.why)}${c.fixable ? " (the argument check could fix it)" : ""}. A harness would ask again.`}</p>`;
  });
  let rt; addEventListener("resize", () => { clearTimeout(rt); rt = setTimeout(drawCurve, 150); });
})();
