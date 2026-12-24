/* Track E: reasoning models. Two small GPTs learned the lamp task (reasoning.py): one answers at once, one writes the
   lamp after every press first. Both run here on trainer.js's Model (reason.js has the greedy loop); the recorded
   accuracies come from reasoning_models.js, and the browser reruns every recorded test answer of the seed-0 models. */
(function () {
  "use strict";
  const $ = s => document.querySelector(s), $$ = s => Array.from(document.querySelectorAll(s));
  const TB = window.TB, R = window.REASON, D = window.REASONING;
  const css = k => getComputedStyle(document.documentElement).getPropertyValue(k).trim();
  const M = { direct: Trainer.importJSON(D.models.direct).model, working: Trainer.importJSON(D.models.working).model };
  const pct = v => Math.round(100 * v) + "%", lampWord = a => (a === "1" || a === 1 ? "on" : "off");
  const [K0, K1] = D.test_k, TR = D.train_k[1];

  // ------------------------------------------------------------ picture: both models think about one list, token by token
  let presses = "1011010110";
  function lane(style, steps, upto) {
    const shown = steps.slice(0, upto), ans = R.answerOf(R.prompt(presses, style) + R.wrote(shown));
    const toks = shown.map((s, i) => {
      const st = style === "working" && /[01]/.test(s.ch) && !R.wrote(shown.slice(0, i)).includes("=");
      return `<span class="rs-tok${st ? (s.ch === "1" ? " on" : " off") : ""}" title="chance ${pct(s.p)}">${s.ch === "." ? "■" : s.ch}</span>`;
    }).join("");
    const done = upto >= steps.length, ok = R.right(presses, style, R.wrote(steps));
    return `<div class="rs-lane"><span class="rs-who">${style === "working" ? "writes the working" : "answers at once"}</span>` +
      `<span class="rs-text"><span class="rs-q">${R.prompt(presses, style)}</span>${toks}</span>` +
      `<span class="rs-res">${upto} of ${steps.length} passes${done ? `: lamp ${ans === null ? "?" : lampWord(ans)}, ${ok ? "right" : "wrong"}` : ""}</span></div>`;
  }
  let S = null;
  function think() { S = { direct: R.think(M.direct, presses, "direct"), working: R.think(M.working, presses, "working") }; }
  function pic(k) {
    if (!S) think();
    const n = Math.max(S.direct.length, S.working.length), u = Math.min(k, n);
    $("#rs-lanes").innerHTML = lane("direct", S.direct, Math.min(u, S.direct.length)) + lane("working", S.working, Math.min(u, S.working.length));
    const truth = R.solve(presses);
    $("#rs-cap").innerHTML = u >= n ? `${presses.length} presses, ${presses.split("").filter(c => c === "1").length} of them 1s: the lamp ends ${lampWord(truth.answer)}. ` +
      `Answering at once took ${S.direct.length} passes; writing the working took ${S.working.length}, one for every token. Hover a token for the model's chance of it.`
      : `Pass ${u}: each pass reads everything written so far and adds one token.`;
  }
  PLAY.bind($("#rs-play"), { get n() { think(); return Math.max(S.direct.length, S.working.length) + 1; }, ms: 360, step: k => pic(k), end: () => pic(1e9) });
  function setPresses(v) { presses = v; $("#rs-in").value = v; think(); pic(1e9); }
  $("#rs-in").addEventListener("input", e => { const v = e.target.value.replace(/[^01]/g, "").slice(0, K1); if (v.length >= 2) setPresses(v); $("#rs-in-note").textContent = v.length < 2 ? "Type at least two presses, as 0s and 1s." : `${v.length} presses${v.length > TR ? `, longer than any list in training (up to ${TR})` : ""}.`; });
  $("#rs-pick").addEventListener("click", e => { const b = e.target.closest("button"); if (b) { setPresses(b.dataset.v); $("#rs-in-note").textContent = ""; } });

  // ------------------------------------------------------------ picture: recorded accuracy against list length
  function chart() {
    const cv = $("#rs-acc"), r = devicePixelRatio || 1, W = cv.clientWidth || 720, H = 240;
    cv.width = W * r; cv.height = H * r; cv.style.height = H + "px";
    const g = cv.getContext("2d"); g.setTransform(r, 0, 0, r, 0, 0); g.clearRect(0, 0, W, H);
    const pl = 44, pr = 12, pt = 12, pb = 28, X = k => pl + (k - K0) / (K1 - K0) * (W - pl - pr), Y = v => pt + (1 - v) * (H - pt - pb);
    g.fillStyle = css("--surface-2"); g.fillRect(X(TR + 0.5), pt, X(K1) - X(TR + 0.5) + 6, H - pt - pb);
    g.font = `11px ${css("--mono")}`; g.fillStyle = css("--ink-2"); g.strokeStyle = css("--line"); g.lineWidth = 1;
    [0, 0.5, 1].forEach(v => { g.beginPath(); g.moveTo(pl, Y(v)); g.lineTo(W - pr, Y(v)); g.stroke(); g.textAlign = "right"; g.textBaseline = "middle"; g.fillText(pct(v), pl - 6, Y(v)); });
    g.textAlign = "right"; g.textBaseline = "top"; g.fillText("beyond training", W - pr - 4, pt + 3);
    g.textAlign = "center"; for (let k = K0; k <= K1; k++) g.fillText(String(k), X(k), H - pb + 7);
    D.runs.forEach(run => {
      g.strokeStyle = css(run.style === "working" ? "--pos" : "--neg"); g.lineWidth = 2.2; g.setLineDash(run.seed ? [6, 4] : []);
      g.beginPath(); for (let k = K0; k <= K1; k++) { const y = Y(run.accuracy[k]); k === K0 ? g.moveTo(X(k), y) : g.lineTo(X(k), y); } g.stroke();
    });
    g.setLineDash([]);
  }

  // ------------------------------------------------------------ by hand: recheck a sample of recorded answers (the build checks all)
  function chunks(jobs, each, done, size = 4) {          // a few at a time, so the page stays responsive
    let i = 0;
    const go = () => { const end = Math.min(jobs.length, i + size); for (; i < end; i++) each(jobs[i], i); if (i < jobs.length) setTimeout(go, 0); else done(); };
    setTimeout(go, 0);
  }
  function rerun() {
    const jobs = [];
    for (const style of ["direct", "working"]) {
      const rec = D.runs.find(r => r.style === style && r.seed === 0).wrote;
      for (const [k, lists] of Object.entries(D.tests)) for (const i of [0, 1]) jobs.push({ style, p: lists[i], want: rec[k][i] });
    }
    let same = 0;
    const all = 2 * Object.values(D.tests).reduce((a, l) => a + l.length, 0);
    chunks(jobs, j => { if (R.wrote(R.think(M[j.style], j.p, j.style)) === j.want) same++; }, () => {
      $("#hand-ok").innerHTML = same === jobs.length
        ? `${TB.tick} The build reran all ${all.toLocaleString("en")} recorded test answers. Your browser just rechecked ${jobs.length} of them (2 per length, both models): all identical.`
        : `${same} of ${jobs.length} rechecked answers matched the record in your browser.`;
    });
  }

  // ------------------------------------------------------------ try it: test one length live
  let run = 0;
  function sweep(k) {
    const me = ++run, lists = D.tests[k], jobs = [], tally = { direct: { ok: 0, toks: 0, n: 0 }, working: { ok: 0, toks: 0, n: 0 } };
    for (const style of ["direct", "working"]) lists.forEach(p => jobs.push({ style, p }));
    const show = fin => {
      TB.bars($("#ts-bars"), ["direct", "working"].map(s => ({ label: s === "working" ? "working" : "at once", v: tally[s].ok / lists.length, text: `${tally[s].ok}/${tally[s].n}` })), { max: 1 });
      if (!fin) { $("#ts-note").textContent = `Answering list ${tally.direct.n + tally.working.n} of ${jobs.length}…`; return; }
      const rec = s => D.runs.find(r => r.style === s && r.seed === 0).accuracy[k], same = ["direct", "working"].every(s => tally[s].ok / lists.length === rec(s));
      $("#ts-note").innerHTML = `${lists.length} lists of ${k} presses, just answered in your browser${+k > TR ? " (longer than any in training)" : ""}. ` +
        `Writing the working used ${(tally.working.toks / lists.length).toFixed(1)} tokens per answer, answering at once ${(tally.direct.toks / lists.length).toFixed(1)}. ` +
        (same ? "Both match the recorded results." : "These differ from the recorded results.");
    };
    chunks(jobs, j => {
      if (me !== run) return;
      const w = R.wrote(R.think(M[j.style], j.p, j.style)), t = tally[j.style];
      t.n++; t.toks += w.length; if (R.right(j.p, j.style, w)) t.ok++;
      if ((tally.direct.n + tally.working.n) % 10 === 0) show(false);
    }, () => { if (me === run) show(true); });
  }
  $("#ts-k").insertAdjacentHTML("beforeend", Array.from({ length: K1 - K0 + 1 }, (_, i) => K0 + i).map(k => `<button type="button" data-k="${k}" aria-pressed="${k === 4}">${k}</button>`).join(""));
  $("#ts-k").addEventListener("click", e => { const b = e.target.closest("button[data-k]"); if (!b) return; $$("#ts-k button").forEach(x => x.setAttribute("aria-pressed", String(x === b))); sweep(b.dataset.k); });

  if (TB.onTheme) TB.onTheme(chart);
  addEventListener("resize", chart);
  think(); pic(1e9); chart();
  setTimeout(() => { rerun(); sweep("4"); }, 300);
})();
