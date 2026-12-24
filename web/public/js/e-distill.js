/* Track E: distilling a reasoning model. The teacher (grpo.py's model after reward training, in think_models.js) and
   two students a quarter its size (distill.py, in distill_models.js): one learned from the teacher's final answers, one
   from its whole working. All three run here on trainer.js's Model with reason.js's greedy loop. */
(function () {
  "use strict";
  const $ = s => document.querySelector(s), $$ = s => Array.from(document.querySelectorAll(s));
  const TB = window.TB, R = window.REASON, D = window.DISTILL;
  const css = k => getComputedStyle(document.documentElement).getPropertyValue(k).trim();
  const M = { teacher: Trainer.importJSON(window.THINK.models.after).model, working: Trainer.importJSON(D.models.working).model, answers: Trainer.importJSON(D.models.answers).model };
  const STYLE = { teacher: "working", working: "working", answers: "direct" };
  const WHO = { teacher: "teacher", working: "student, copied the working", answers: "student, copied the answers" };
  const pct = v => Math.round(100 * v) + "%", lampWord = a => (a === "1" || a === 1 ? "on" : "off");
  const [K0, K1] = D.test_k, TR = D.train_k[1], KEYS = ["teacher", "working", "answers"];

  // ------------------------------------------------------------ picture: teacher and both students, pass by pass
  let presses = "1011010110", S = null;
  function lane(who, steps, upto) {
    const style = STYLE[who], shown = steps.slice(0, upto), ans = R.answerOf(R.prompt(presses, style) + R.wrote(shown));
    const toks = shown.map((s, i) => {
      const st = style === "working" && /[01]/.test(s.ch) && !R.wrote(shown.slice(0, i)).includes("=");
      return `<span class="rs-tok${st ? (s.ch === "1" ? " on" : " off") : ""}" title="chance ${pct(s.p)}">${s.ch === "." ? "■" : s.ch}</span>`;
    }).join("");
    const done = upto >= steps.length, ok = R.right(presses, style, R.wrote(steps));
    return `<div class="rs-lane"><span class="rs-who">${WHO[who]}</span><span class="rs-text"><span class="rs-q">${R.prompt(presses, style)}</span>${toks}</span>` +
      `<span class="rs-res">${upto} of ${steps.length} passes${done ? `: lamp ${ans === null ? "?" : lampWord(ans)}, ${ok ? "right" : "wrong"}` : ""}</span></div>`;
  }
  function think() { S = {}; for (const k of KEYS) S[k] = R.think(M[k], presses, STYLE[k]); }
  function pic(k) {
    if (!S) think();
    const n = Math.max(...KEYS.map(w => S[w].length)), u = Math.min(k, n);
    $("#ds-lanes").innerHTML = KEYS.map(w => lane(w, S[w], Math.min(u, S[w].length))).join("");
    $("#ds-cap").textContent = u >= n ? `${presses.length} presses: the lamp ends ${lampWord(R.solve(presses).answer)}. The teacher has ${D.teacher_params.toLocaleString("en")} parameters; each student ${D.runs[0].params.toLocaleString("en")}. Hover a token for the model's chance of it.`
      : `Pass ${u}: each model adds one token.`;
  }
  PLAY.bind($("#ds-play"), { get n() { think(); return Math.max(...KEYS.map(w => S[w].length)) + 1; }, ms: 340, step: k => pic(k), end: () => pic(1e9) });
  function setPresses(v) { presses = v; $("#ds-in").value = v; think(); pic(1e9); }
  $("#ds-in").addEventListener("input", e => { const v = e.target.value.replace(/[^01]/g, "").slice(0, K1); if (v.length >= 2) setPresses(v); $("#ds-in-note").textContent = v.length < 2 ? "Type at least two presses, as 0s and 1s." : `${v.length} presses${v.length > TR ? `, longer than any list in training (up to ${TR})` : ""}.`; });
  $("#ds-pick").addEventListener("click", e => { const b = e.target.closest("button"); if (b) { setPresses(b.dataset.v); $("#ds-in-note").textContent = ""; } });

  // ------------------------------------------------------------ picture: recorded accuracy by length
  function chart() {
    const cv = $("#ds-acc"), r = devicePixelRatio || 1, W = cv.clientWidth || 720, H = 240;
    cv.width = W * r; cv.height = H * r; cv.style.height = H + "px";
    const g = cv.getContext("2d"); g.setTransform(r, 0, 0, r, 0, 0); g.clearRect(0, 0, W, H);
    const pl = 44, pr = 12, pt = 12, pb = 28, X = k => pl + (k - K0) / (K1 - K0) * (W - pl - pr), Y = v => pt + (1 - v) * (H - pt - pb);
    g.fillStyle = css("--surface-2"); g.fillRect(X(TR + 0.5), pt, X(K1) - X(TR + 0.5) + 6, H - pt - pb);
    g.font = `11px ${css("--mono")}`; g.fillStyle = css("--ink-2"); g.strokeStyle = css("--line"); g.lineWidth = 1;
    [0, 0.5, 1].forEach(v => { g.beginPath(); g.moveTo(pl, Y(v)); g.lineTo(W - pr, Y(v)); g.stroke(); g.textAlign = "right"; g.textBaseline = "middle"; g.fillText(pct(v), pl - 6, Y(v)); });
    g.textAlign = "right"; g.textBaseline = "top"; g.fillText("beyond training", W - pr - 4, pt + 3);
    g.textAlign = "center"; for (let k = K0; k <= K1; k++) g.fillText(String(k), X(k), H - pb + 7);
    const line = (acc, col, dash, w) => { g.strokeStyle = css(col); g.lineWidth = w; g.setLineDash(dash); g.beginPath(); for (let k = K0; k <= K1; k++) { const y = Y(acc[k]); k === K0 ? g.moveTo(X(k), y) : g.lineTo(X(k), y); } g.stroke(); };
    line(Object.fromEntries(Object.entries(D.teacher).map(([k, v]) => [k, v.accuracy])), "--ink-2", [2, 3], 2.2);
    D.runs.forEach(run => line(run.accuracy, run.kind === "working" ? "--pos" : "--neg", run.seed ? [6, 4] : [], 2.2));
    g.setLineDash([]);
  }

  // ------------------------------------------------------------ by hand: recheck a sample of recorded answers (the build checks all)
  function chunks(jobs, each, done, size = 6) {
    let i = 0;
    const go = () => { const end = Math.min(jobs.length, i + size); for (; i < end; i++) each(jobs[i], i); if (i < jobs.length) setTimeout(go, 0); else done(); };
    setTimeout(go, 0);
  }
  const rec = who => (who === "teacher" ? Object.fromEntries(Object.entries(D.teacher).map(([k, v]) => [k, v.wrote])) : D.runs.find(r => r.kind === who && r.seed === 0).wrote);
  function rerun() {
    const jobs = [];
    for (const who of KEYS) { const w = rec(who); for (const [k, lists] of Object.entries(D.tests)) for (const i of [0, 1]) jobs.push({ who, p: lists[i], want: w[k][i] }); }
    let same = 0;
    chunks(jobs, j => { if (R.wrote(R.think(M[j.who], j.p, STYLE[j.who])) === j.want) same++; }, () => {
      $("#hand-ok").innerHTML = same === jobs.length ? `${TB.tick} Your browser just reran ${jobs.length} recorded test answers (2 per length, all three models): all identical.`
        : `${same} of ${jobs.length} rechecked answers matched the record in your browser.`;
    });
  }

  // ------------------------------------------------------------ try it: all three models on one length, live
  let run = 0;
  function sweep(k) {
    const me = ++run, lists = D.tests[k], jobs = [], tally = Object.fromEntries(KEYS.map(w => [w, { ok: 0, toks: 0, n: 0 }]));
    for (const who of KEYS) lists.forEach(p => jobs.push({ who, p }));
    const show = fin => {
      TB.bars($("#ty-bars"), KEYS.map(w => ({ label: w === "teacher" ? "teacher" : w === "working" ? "copied working" : "copied answers", v: tally[w].ok / lists.length, text: `${tally[w].ok}/${tally[w].n}` })), { max: 1 });
      $("#ty-note").textContent = fin ? `${lists.length} held-out lists of ${k} presses, answered in your browser just now${+k > TR ? " (longer than any in training)" : ""}. Tokens per answer: teacher ${(tally.teacher.toks / lists.length).toFixed(1)}, copied working ${(tally.working.toks / lists.length).toFixed(1)}, copied answers ${(tally.answers.toks / lists.length).toFixed(1)}.`
        : `Answering list ${KEYS.reduce((a, w) => a + tally[w].n, 0)} of ${jobs.length}…`;
    };
    chunks(jobs, j => {
      if (me !== run) return;
      const w = R.wrote(R.think(M[j.who], j.p, STYLE[j.who])), t = tally[j.who];
      t.n++; t.toks += w.length; if (R.right(j.p, STYLE[j.who], w)) t.ok++;
      if (KEYS.reduce((a, x) => a + tally[x].n, 0) % 15 === 0) show(false);
    }, () => { if (me === run) show(true); });
  }
  $("#ty-k").insertAdjacentHTML("beforeend", Array.from({ length: K1 - K0 + 1 }, (_, i) => K0 + i).map(k => `<button type="button" data-k="${k}" aria-pressed="${k === 8}">${k}</button>`).join(""));
  $("#ty-k").addEventListener("click", e => { const b = e.target.closest("button[data-k]"); if (!b) return; $$("#ty-k button").forEach(x => x.setAttribute("aria-pressed", String(x === b))); sweep(b.dataset.k); });

  if (TB.onTheme) TB.onTheme(chart);
  addEventListener("resize", chart);
  think(); pic(1e9); chart();
  setTimeout(() => { rerun(); sweep("8"); }, 300);
})();
