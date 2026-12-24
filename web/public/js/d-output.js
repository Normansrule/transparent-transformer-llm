/* Track D, stage 13: final output. The demo session through the six-part harness (docs/agent_harness.js) on the
   tool-use model, live: switches rerun it, each turn opens into the six stations, your own questions join the
   session, the ablation table is rechecked, and the key/value cache claim is rechecked in float64 (TB.forward). */
(function () {
  "use strict";
  const $ = s => document.querySelector(s), $$ = s => Array.from(document.querySelectorAll(s));
  const TB = window.TB, E = window.Engine, A = window.ToolAgent, H = window.AgentHarness, CTX = E.config.context_length;
  const esc = TB.esc, NAMES = { context: "Context", cache: "Cache", tools: "Tool gate", compact: "Compaction", memory: "Memory", subagents: "Subagents" };
  const deg = c => parseInt(A.weather(c), 10);
  const truth = [
    a => a.includes("Los Angeles") && a.includes(`${deg("Los Angeles")} degrees`),
    a => a.includes("Tokio") && a.includes(`${deg("Tokio")} degrees`),
    a => a === `${deg("Tokio")} F is ${A.celsius(String(deg("Tokio")))}.`,
    a => a.startsWith(deg("Cairo") > deg("Paris") ? "Cairo is warmer" : "Paris is warmer"),
  ];
  const later = f => new Promise(r => setTimeout(() => r(f()), 0));
  let session = null, turns = [], sel = 1, busy = 0;

  async function runSession(off, onTurn) {                       // one turn per task, so the page stays responsive
    const s = H.session(E, A, { off }), out = [];
    for (const q of H.DEMO) { out.push(await later(() => s.ask(q))); if (onTurn) onTurn(out); }
    return { s, out };
  }
  const offNow = () => $$("[data-part]").filter(b => !b.checked).map(b => b.dataset.part);

  // ------------------------------------------------------------ picture: the session and the six stations
  function chat() {
    $("#chat").innerHTML = turns.map((t, k) => {
      const right = k < 4 && !t.own ? truth[k](t.answer) : null;
      return `<li><button type="button" class="turn" data-t="${k}" aria-pressed="${k === sel}"><span class="you">${esc(t.question)}</span>` +
        `<span class="bot">${esc(t.answer || "(no answer)")}</span>${right === null ? "" : `<span class="mark ${right ? "y" : "n"}">${right ? "right" : "wrong"}</span>`}</button></li>`;
    }).join("");
    $$("#chat .turn").forEach(b => b.addEventListener("click", () => { sel = +b.dataset.t; chat(); stations(); }));
  }
  const bar = (parts, total = CTX) => `<span class="win" role="img" aria-label="${parts.map(p => `${p.n} ${p.label}`).join(", ")} of ${total}">${parts.map(p => `<i class="${p.cls}" style="width:${(100 * Math.min(p.n, total) / total).toFixed(2)}%"></i>`).join("")}</span>`;
  function station(k, part, body) {
    const on = !offNow().includes(part);
    return `<li style="--pc: var(--p-${part}); --pon: var(--pon-${part})" data-part="${part}" class="${on ? "" : "off"}"><h3><b>${k}</b>${NAMES[part]}${on ? "" : " <small>switched off</small>"}</h3>${body}</li>`;
  }
  function stations() {
    const t = turns[sel]; if (!t) return;
    const off = offNow(), out = [];
    const ctx = t.rewrites.find(r => r[0] === "context"), mem = t.rewrites.find(r => r[0] === "memory");
    out.push(station(1, "context", ctx ? `<p>Expanded a nickname: <q>${esc(t.question)}</q> → <q>${esc(ctx[1])}</q>.</p>`
      : `<p>${off.includes("context") ? "The model gets the question as typed." : "No nickname to expand."}</p>`));
    const calls = t.steps.map((s, i) => `<li><span class="lab">call ${i + 1}: ${s.n_prompt} tokens in, ${s.windows.length} runs</span>${bar([{ n: s.windows[0].reused, cls: "re", label: "reused" }, { n: Math.min(s.n_prompt, CTX) - s.windows[0].reused, cls: "nw", label: "computed" }])}<span class="v">${s.plain} → ${s.cached}</span></li>`).join("");
    out.push(station(2, "cache", `<p>Positions through the model: <b>${t.plain}</b> without a cache, <b>${t.cached}</b> with one${off.includes("cache") ? ", so this turn costs the larger number" : ""}. Pale part: rows already in the cache at the first run of each call.</p><ol class="calls">${calls}</ol>`));
    const tc = t.steps.filter(s => s.tool);
    out.push(station(3, "tools", tc.length ? `<ul class="gate">${tc.map(s => `<li>The model wrote <code>${esc(s.reply)}</code>.${(s.checks || []).map(([c, v]) => ` <span class="chk ${v === "yes" ? "y" : "n"}">${esc(c)}: ${esc(v)}</span>`).join("")} Ran <code>${esc(s.tool)} ${esc(s.arg)}</code> → <code>${esc(s.result)}</code>.</li>`).join("")}</ul>`
      : `<p>No tool call: the model answered directly${t.steps[0] && t.steps[0].kind === "malformed" ? ` with something that is not a valid call: <code>${esc(t.steps[0].reply)}</code>` : ""}.</p>`));
    const hist = t.prefixTokens || 0, own = Math.max(0, t.max_prompt - hist);
    out.push(station(4, "compact", `<p>Longest prompt this turn: <b>${t.max_prompt}</b> of ${CTX} tokens${hist ? `, ${hist} of them old turns pasted in front` : ""}.${t.max_prompt > CTX ? ` The first ${t.max_prompt - CTX} fall outside the window.` : ""}</p>${bar([{ n: hist, cls: "old", label: "old turns" }, { n: own, cls: "nw", label: "this turn" }], Math.max(CTX, t.max_prompt))}${t.max_prompt > CTX ? `<span class="cut" style="--at:${(100 * (t.max_prompt - CTX) / t.max_prompt).toFixed(2)}%">window starts here</span>` : ""}`));
    out.push(station(5, "memory", `${mem ? `<p>Rewrote the follow-up: <q>${esc(t.question)}</q> → <q>${esc(mem[1])}</q>.</p>` : `<p>${off.includes("memory") ? "Follow-ups reach the model as typed." : "Nothing to fill in."}</p>`}<pre class="mem">${esc(JSON.stringify(t.memory))}</pre>`));
    out.push(station(6, "subagents", t.subagents ? `<ul class="subs">${t.subagents.map(s => `<li><b>${esc(s.city)}</b>: weather tool only, at most 2 calls. ${s.steps.map(x => `<code>${esc(x.reply)}</code>`).join(" → ")} <span class="v">${s.degrees ?? "?"} degrees</span></li>`).join("")}</ul><p>The harness compared the two numbers in code.</p>`
      : `<p>${off.includes("subagents") ? "Everything goes to the main model in one call." : "No side questions in this turn."}</p>`));
    $("#stations").innerHTML = out.join("");
    loop(1e9);
  }
  // ------------------------------------------------------------ picture: one turn through the loop, in order
  function events(t) {
    const ev = [{ part: null, html: `You asked: “${esc(t.question)}”` }];
    const ctx = t.rewrites.find(r => r[0] === "context"), mem = t.rewrites.find(r => r[0] === "memory");
    if (ctx) ev.push({ part: "context", html: `Context expanded a nickname: <q>${esc(ctx[1])}</q>.` });
    if (mem) ev.push({ part: "memory", html: `Memory filled in the follow-up: <q>${esc(mem[1])}</q>.` });
    (t.subagents || []).forEach(sa => ev.push({ part: "subagents", html: `A subagent asks about <b>${esc(sa.city)}</b> alone: ${sa.steps.map(x => `<code>${esc(x.reply)}</code>`).join(" → ")}, ${sa.degrees ?? "?"} degrees.` }));
    t.steps.forEach((st, i) => {
      const re = st.windows[0].reused, cut = st.n_prompt > CTX ? ` Only the last ${CTX} fit the window.` : "";
      ev.push({ part: "compact", html: `Compaction: call ${i + 1} to the model gets a prompt of ${st.n_prompt} tokens.${cut}` });
      ev.push({ part: "cache", html: `Cache: ${re} of the prompt's rows are already stored. Writing this reply costs ${st.cached} positions through the model, against ${st.plain} with no cache.` });
      ev.push({ part: null, html: `The model writes <code>${esc(st.reply)}</code>.` });
      if (st.tool) ev.push({ part: "tools", html: `The tool gate checks the call${(st.checks || []).map(([c, v]) => ` (${esc(c)}: ${esc(v)})`).join("")} and runs <code>${esc(st.tool)} ${esc(st.arg)}</code> → <code>${esc(st.result)}</code>. The result goes back into the prompt.` });
    });
    ev.push({ part: null, html: `The harness shows the answer: “${esc(t.answer || "(no answer)")}”` });
    return ev;
  }
  function loop(k) {
    const t = turns[sel]; if (!t) return;
    const ev = events(t), u = Math.min(k, ev.length), cur = k < ev.length ? ev[u - 1] : null;
    $("#loop").innerHTML = ev.slice(0, u).map((e, i) => `<li class="${i === u - 1 && cur ? "now" : ""}"${e.part ? ` style="--pc: var(--p-${e.part})"` : ""}>${e.html}</li>`).join("");
    $$("#stations > li").forEach(li => li.classList.toggle("lit", !!(cur && cur.part && li.dataset.part === cur.part)));
  }
  PLAY.bind($("#loop-play"), { get n() { return turns[sel] ? events(turns[sel]).length + 1 : 1; }, ms: 1100, step: k => loop(k + 1), end: () => loop(1e9) });

  function scoreLine() {
    const demo = turns.filter(t => !t.own).slice(0, 4), right = demo.filter((t, k) => truth[k](t.answer)).length, off = offNow();
    const plain = turns.reduce((a, t) => a + t.plain, 0), cached = turns.reduce((a, t) => a + t.cached, 0);
    $("#score").textContent = `${off.length ? off.map(p => NAMES[p]).join(", ") + " off" : "Every part on"}: ${right} of 4 answers right; ${plain.toLocaleString("en")} positions through the model without a cache, ${cached.toLocaleString("en")} with one.`;
  }
  async function rerun() {
    const my = ++busy;
    $("#score").textContent = "Running the session…";
    const r = await runSession(offNow(), out => { if (my === busy) { turns = out.slice(); chat(); } });
    if (my !== busy) return;
    session = r.s; turns = r.out; sel = Math.min(sel, turns.length - 1); chat(); stations(); scoreLine();
  }
  $$("[data-part]").forEach(b => b.addEventListener("change", rerun));
  $("#reset").addEventListener("click", () => { sel = 1; rerun(); });
  $("#ask").addEventListener("submit", e => {
    e.preventDefault();
    const q = $("#ask-in").value.trim(); if (!q || !session) return;
    const t = session.ask(q); t.own = true; turns.push(t); sel = turns.length - 1; chat(); stations(); scoreLine(); $("#ask-in").value = "";
  });

  // ------------------------------------------------------------ by hand: the cache claim, rechecked
  function hand() {
    const s = H.session(E, A); s.ask(H.DEMO[0]); const t = s.ask(H.DEMO[1]), [c1, c2] = t.steps, R = c2.windows[0].reused, D = E.config.d_model;
    const k1 = [], k2 = []; const END = E.encode("<|end|>")[0], seq1 = c1.ids.concat(c1.gen.map(x => x.id).filter(id => id !== END)).slice(-CTX);
    TB.forward(seq1, { model: "tools", kv: k1 }); TB.forward(c2.ids, { model: "tools", kv: k2 });
    let gap = 0; for (let l = 0; l < k1.length; l++) for (let i = 0; i < R; i++) for (let j = D; j < 3 * D; j++) gap = Math.max(gap, Math.abs(k1[l][i * 3 * D + j] - k2[l][i * 3 * D + j]));
    const fresh = TB.forward(c2.ids, { model: "tools" }).logits, eng = E.logitsFor("tools", c2.ids); let lg = 0; for (let v = 0; v < fresh.length; v++) lg = Math.max(lg, Math.abs(fresh[v] - eng[v]));
    $("#hand-ok").innerHTML = `${TB.tick}<span>Rechecked in your browser: the ${R} cached rows of keys and values differ by ${gap} between the two calls, and the float64 rerun matches the engine's logits within ${lg.toExponential(1)}.</span>`;
  }

  // ------------------------------------------------------------ try: the ablation table, rechecked
  $("#rerun").addEventListener("click", async () => {
    const btn = $("#rerun"), out = $("#rerun-out"); btn.disabled = true;
    let cells = 0, same = 0; const diff = [];
    for (const tr of $$("#abl tbody tr")) {
      const cfg = tr.dataset.cfg; out.textContent = `Running: ${tr.querySelector("th").textContent}…`;
      const r = (await runSession(cfg === "all" ? [] : [cfg])).out, tds = Array.from(tr.querySelectorAll("td"));
      r.forEach((t, k) => { cells++; if (t.answer === tds[k].title) same++; else diff.push(`${cfg} turn ${k + 1}`); });
      const n = r.reduce((a, t) => a + (cfg === "cache" ? t.plain : t.cached), 0); cells++;
      if (String(n) === tds[4].textContent.trim()) same++; else diff.push(`${cfg} positions`);
    }
    out.textContent = diff.length ? `${same} of ${cells} cells match; different: ${diff.join(", ")}.` : `All ${cells} cells match the table built from the same model.`;
    btn.disabled = false;
  });

  rerun(); hand();
})();
