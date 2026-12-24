/* Track E: learning to think from a reward alone. The lamp model after stage 1 (half its answers write the working,
   half answer at once) and after GRPO, which only ever saw whether each answer was right (grpo.py). Both run here on
   trainer.js's Model; reason.js samples answers and scores groups. Curves and sampled scores are recorded runs. */
(function () {
  "use strict";
  const $ = s => document.querySelector(s), $$ = s => Array.from(document.querySelectorAll(s));
  const TB = window.TB, R = window.REASON, D = window.THINK;
  const css = k => getComputedStyle(document.documentElement).getPropertyValue(k).trim();
  const M = { before: Trainer.importJSON(D.models.before).model, after: Trainer.importJSON(D.models.after).model };
  const G = D.group, TEMP = D.temperature, [K0, K1] = D.test_k, TR = D.rl_k[1];
  const pct = v => Math.round(100 * v) + "%", f2 = v => (v >= 0 ? "+" : "−") + Math.abs(v).toFixed(2);
  const HAND = JSON.parse($("#tk-data").textContent);

  // ------------------------------------------------------------ picture: one group of answers from each model
  let presses = "1011010110", seed = 1, S = null;
  function sample() {
    const r = Trainer.rng(seed);
    S = {};
    for (const who of ["before", "after"]) S[who] = Array.from({ length: G }, () => R.sample(M[who], presses, TEMP, r));
  }
  function col(who, upto) {
    const rows = S[who].map(steps => {
      const shown = steps.slice(0, upto), w = R.wrote(steps), done = upto >= steps.length, ok = R.right(presses, "working", w);
      const toks = shown.map(s => `<span class="rs-tok" title="chance ${pct(s.p)}">${s.ch === "." ? "■" : s.ch}</span>`).join("");
      return `<li class="${done ? (ok ? "good" : "bad") : ""}"><span class="rs-text"><span class="rs-q">${presses}:</span>${toks}</span>` +
        `<span class="tk-mark">${done ? (ok ? "1 right" : "0 wrong") : ""}</span></li>`;
    }).join("");
    const done = S[who].every(s => upto >= s.length), ws = S[who].map(R.wrote);
    const right = ws.filter(w => R.right(presses, "working", w)).length, think = ws.filter(R.thinks).length;
    return `<div class="tk-col"><h4>${who === "before" ? "Before reward training" : "After reward training"}</h4><ol class="tk-group">${rows}</ol>` +
      `<p class="small">${done ? `${right} of ${G} right; ${think} of ${G} wrote the working.` : "&nbsp;"}</p></div>`;
  }
  function pic(k) {
    if (!S) sample();
    const n = Math.max(...["before", "after"].flatMap(w => S[w].map(s => s.length))), u = Math.min(k, n);
    $("#tk-groups").innerHTML = col("before", u) + col("after", u);
    $("#tk-cap").textContent = u >= n ? `${presses.length} presses: the lamp ends ${R.solve(presses).answer ? "on" : "off"}. Each model wrote ${G} answers at temperature ${TEMP}, one token per pass. Sample again for a fresh group.`
      : `Pass ${u}: all ${2 * G} answers grow by one token.`;
  }
  PLAY.bind($("#tk-play"), { get n() { return Math.max(...["before", "after"].flatMap(w => S[w].map(s => s.length))) + 1; }, ms: 300, step: k => pic(k), end: () => pic(1e9) });
  $("#tk-again").addEventListener("click", () => { seed++; sample(); pic(1e9); });
  function setPresses(v) { presses = v; $("#tk-in").value = v; sample(); pic(1e9); }
  $("#tk-in").addEventListener("input", e => { const v = e.target.value.replace(/[^01]/g, "").slice(0, K1); if (v.length >= 2) setPresses(v); $("#tk-in-note").textContent = v.length < 2 ? "Type at least two presses, as 0s and 1s." : `${v.length} presses${v.length > TR ? `, longer than any list in training (up to ${TR})` : ""}.`; });
  $("#tk-pick").addEventListener("click", e => { const b = e.target.closest("button"); if (b) { setPresses(b.dataset.v); $("#tk-in-note").textContent = ""; } });

  // ------------------------------------------------------------ picture: recorded reward, thinking share and length during GRPO
  const PANELS = [{ k: "reward", label: "right", max: 1, pc: true }, { k: "think", label: "write the working", max: 1, pc: true }, { k: "length", label: "tokens per answer", max: null, pc: false }];
  function curves() {
    const cv = $("#tk-curve"), r = devicePixelRatio || 1, W = cv.clientWidth || 720, ph = 104, H = ph * PANELS.length + 26;
    cv.width = W * r; cv.height = H * r; cv.style.height = H + "px";
    const g = cv.getContext("2d"); g.setTransform(r, 0, 0, r, 0, 0); g.clearRect(0, 0, W, H);
    const pl = 46, pr = 12, last = D.rl_steps - 1, X = s => pl + s / last * (W - pl - pr);
    const lenMax = Math.ceil(Math.max(...D.runs.flatMap(run => run.rl_log.map(e => e.length))) / 5) * 5;
    g.font = `11px ${css("--mono")}`;
    PANELS.forEach((P, i) => {
      const top = i * ph + 16, bot = top + ph - 26, max = P.max ?? lenMax, Y = v => bot - v / max * (bot - top);
      g.fillStyle = css("--ink-2"); g.textAlign = "left"; g.textBaseline = "bottom"; g.fillText(P.label, pl, top - 2);
      g.strokeStyle = css("--line"); g.lineWidth = 1; g.textAlign = "right"; g.textBaseline = "middle";
      [0, max / 2, max].forEach(v => { g.beginPath(); g.moveTo(pl, Y(v)); g.lineTo(W - pr, Y(v)); g.stroke(); g.fillText(P.pc ? pct(v) : String(Math.round(v)), pl - 6, Y(v)); });
      D.runs.forEach(run => {
        g.strokeStyle = css(i === 0 ? "--pos" : i === 1 ? "--a-picture" : "--neg"); g.lineWidth = 2.2; g.setLineDash(run.seed ? [6, 4] : []);
        g.beginPath(); run.rl_log.forEach((e, j) => (j ? g.lineTo(X(e.step), Y(e[P.k])) : g.moveTo(X(e.step), Y(e[P.k])))); g.stroke();
      });
      g.setLineDash([]);
    });
    g.fillStyle = css("--ink-2"); g.textAlign = "center"; g.textBaseline = "top";
    [0, Math.round(last / 2), last + 1].forEach(s => g.fillText(String(s), X(Math.min(s, last)), H - 14));
  }

  // ------------------------------------------------------------ by hand: the browser draws the same group as the build
  function recheck() {
    const grp = R.group(M.before, HAND.presses, G, TEMP, Trainer.rng(HAND.seed));
    const same = grp.rows.every((row, i) => row.w === HAND.rows[i].w && Math.abs(row.adv - HAND.rows[i].adv) < 1e-9);
    $("#hand-ok").innerHTML = same ? `${TB.tick} Your browser just drew the same ${G} answers from the same seed and got the same advantages.`
      : "Your browser drew a different group from the same seed.";
  }

  // ------------------------------------------------------------ try it: many groups at one length, both models, live
  function chunks(jobs, each, done, size = 3) {
    let i = 0;
    const go = () => { const end = Math.min(jobs.length, i + size); for (; i < end; i++) each(jobs[i], i); if (i < jobs.length) setTimeout(go, 0); else done(); };
    setTimeout(go, 0);
  }
  let run = 0;
  const LISTS = 20;
  function sweep(k) {
    const me = ++run, r = Trainer.rng(1000 + +k), jobs = [], tally = { before: { ok: 0, think: 0, toks: 0, n: 0 }, after: { ok: 0, think: 0, toks: 0, n: 0 } };
    for (let i = 0; i < LISTS; i++) { const p = Array.from({ length: +k }, () => (r() < 0.5 ? "0" : "1")).join(""); for (const who of ["before", "after"]) jobs.push({ who, p }); }
    const show = fin => {
      TB.bars($("#ty-bars"), ["before", "after"].map(w => ({ label: w, v: tally[w].n ? tally[w].ok / tally[w].n : 0, text: `${tally[w].ok}/${tally[w].n}` })), { max: 1 });
      if (!fin) { $("#ty-note").textContent = `Sampling group ${tally.before.n / G + tally.after.n / G} of ${jobs.length}…`; return; }
      const rec = w => D.runs.find(x => x.seed === 0)[w][k];
      $("#ty-note").innerHTML = `${LISTS} random lists of ${k} presses, ${G} answers each, sampled in your browser just now${+k > TR ? " (longer than any list in training)" : ""}. ` +
        ["before", "after"].map(w => `${w === "before" ? "Before" : "After"}: ${pct(tally[w].ok / tally[w].n)} right, ${pct(tally[w].think / tally[w].n)} wrote the working, ${(tally[w].toks / tally[w].n).toFixed(1)} tokens per answer (recorded run: ${pct(rec(w).right)} right, ${pct(rec(w).think)} working).`).join(" ") +
        " Sampling is random, so a few points either way is expected.";
    };
    chunks(jobs, j => {
      if (me !== run) return;
      const rr = Trainer.rng(7 * jobs.indexOf(j) + 1), t = tally[j.who];
      for (let g = 0; g < G; g++) { const w = R.wrote(R.sample(M[j.who], j.p, TEMP, rr)); t.n++; t.toks += w.length; if (R.right(j.p, "working", w)) t.ok++; if (R.thinks(w)) t.think++; }
      show(false);
    }, () => { if (me === run) show(true); });
  }
  $("#ty-k").insertAdjacentHTML("beforeend", Array.from({ length: K1 - K0 + 1 }, (_, i) => K0 + i).map(k => `<button type="button" data-k="${k}" aria-pressed="${k === 8}">${k}</button>`).join(""));
  $("#ty-k").addEventListener("click", e => { const b = e.target.closest("button[data-k]"); if (!b) return; $$("#ty-k button").forEach(x => x.setAttribute("aria-pressed", String(x === b))); sweep(b.dataset.k); });

  if (TB.onTheme) TB.onTheme(curves);
  addEventListener("resize", curves);
  sample(); pic(1e9); curves();
  setTimeout(() => { recheck(); sweep("8"); }, 300);
})();
