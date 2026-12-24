/* Track E: test-time compute. The lamp model before reward training (think_models.js) tries each list many times;
   a majority vote or a step checker picks the answer (reason.js has vote, checks and bestOf, as test_time.py).
   Every recorded try is in test_time.js, and the page recomputes the recorded curves from them. */
(function () {
  "use strict";
  const $ = s => document.querySelector(s), $$ = s => Array.from(document.querySelectorAll(s));
  const TB = window.TB, R = window.REASON, D = window.TESTTIME, TH = window.THINK;
  const css = k => getComputedStyle(document.documentElement).getPropertyValue(k).trim();
  const M = Trainer.importJSON(TH.models.before).model, TEMP = D.temperature;
  const [K0, K1] = D.test_k, TR = D.train_k[1], NS = D.ns;
  const pct = v => Math.round(100 * v) + "%", lampWord = a => (a === "1" ? "on" : a === "0" ? "off" : "?");

  // ------------------------------------------------------------ picture: tries arrive one by one; the vote and the checker decide
  let presses = "1101101", N = 7, seed = 1, T = null;
  function sample() { const r = Trainer.rng(seed); T = Array.from({ length: N }, () => R.wrote(R.sample(M, presses, TEMP, r))); }
  function pic(k) {
    if (!T) sample();
    const u = Math.min(k, N), shown = T.slice(0, u), truth = String(R.solve(presses).answer);
    const first = shown.findIndex(w => R.checks(presses, w));
    $("#tt-tries").innerHTML = shown.map((w, i) => {
      const a = R.answerOf(R.prompt(presses, "working") + w), ok = R.checks(presses, w);
      return `<li class="${a === truth ? "good" : "bad"}"><span class="tt-n">${i + 1}</span><span class="rs-text"><span class="rs-q">${presses}:</span>${w.replace(".", "■")}</span>` +
        `<span class="tk-mark">says ${lampWord(a)}${ok ? (i === first ? " · checks, picked" : " · checks") : ""}</span></li>`;
    }).join("");
    const n1 = shown.filter(w => R.answerOf(R.prompt(presses, "working") + w) === "1").length, n0 = shown.filter(w => R.answerOf(R.prompt(presses, "working") + w) === "0").length;
    TB.bars($("#tt-tally"), [{ label: "on", v: u ? n1 / u : 0, text: `${n1} vote${n1 === 1 ? "" : "s"}` }, { label: "off", v: u ? n0 / u : 0, text: `${n0} vote${n0 === 1 ? "" : "s"}` }], { max: 1 });
    if (u < N) { $("#tt-cap").textContent = `Try ${u} of ${N}: each try is a fresh sample at temperature ${TEMP}.`; return; }
    const v = R.vote(presses, T), b = R.bestOf(presses, T), right = T.filter(w => R.answerOf(R.prompt(presses, "working") + w) === truth).length;
    $("#tt-cap").textContent = `The lamp ends ${lampWord(truth)}. ${right} of ${N} tries were right. The vote says ${lampWord(v)} (${v === truth ? "right" : "wrong"}); ` +
      (first >= 0 ? `the checker picks try ${first + 1}, the first whose every step holds, and says ${lampWord(b)} (${b === truth ? "right" : "wrong"}).` : `no try's working checks, so the checker falls back to the vote.`) +
      ` All ${N} tries cost ${T.reduce((a, w) => a + w.length, 0)} passes.`;
  }
  PLAY.bind($("#tt-play"), { get n() { return N + 1; }, ms: 420, step: k => pic(k), end: () => pic(1e9) });
  $("#tt-again").addEventListener("click", () => { seed++; sample(); pic(1e9); });
  function setPresses(v) { presses = v; $("#tt-in").value = v; sample(); pic(1e9); }
  $("#tt-in").addEventListener("input", e => { const v = e.target.value.replace(/[^01]/g, "").slice(0, K1); if (v.length >= 2) setPresses(v); $("#tt-in-note").textContent = v.length < 2 ? "Type at least two presses, as 0s and 1s." : `${v.length} presses${v.length > TR ? `, longer than any list in training (up to ${TR})` : ""}.`; });
  $("#tt-pick").addEventListener("click", e => { const b = e.target.closest("button"); if (b) { setPresses(b.dataset.v); $("#tt-in-note").textContent = ""; } });
  $("#tt-nn").addEventListener("click", e => { const b = e.target.closest("button[data-n]"); if (!b) return; $$("#tt-nn button").forEach(x => x.setAttribute("aria-pressed", String(x === b))); N = +b.dataset.n; sample(); pic(1e9); });

  // ------------------------------------------------------------ picture: recorded share right against tries, recomputed here from every try
  const range = (a, b) => Array.from({ length: b - a + 1 }, (_, i) => String(a + i));
  const IN = range(K0, TR), OUT = range(TR + 1, K1);
  function score(ks, how, n) {
    let ok = 0, all = 0;
    for (const k of ks) D.tests[k].forEach((p, i) => {
      const ws = D.record[k][i], t = String(R.solve(p).answer);
      if (how === "one") { ws.forEach(w => { ok += R.answerOf(R.prompt(p, "working") + w) === t; all++; }); return; }
      ok += (how === "vote" ? R.vote(p, ws.slice(0, n)) : R.bestOf(p, ws.slice(0, n))) === t; all++;
    });
    return ok / all;
  }
  const CURVES = [];
  for (const [ks, dash] of [[IN, []], [OUT, [6, 4]]]) for (const how of ["one", "vote", "best"]) CURVES.push({ how, dash, pts: NS.map(n => score(ks, how, n)) });
  function chart() {
    const cv = $("#tt-acc"), r = devicePixelRatio || 1, W = cv.clientWidth || 720, H = 260;
    cv.width = W * r; cv.height = H * r; cv.style.height = H + "px";
    const g = cv.getContext("2d"); g.setTransform(r, 0, 0, r, 0, 0); g.clearRect(0, 0, W, H);
    const pl = 44, pr = 12, pt = 12, pb = 30, L = n => Math.log(n), X = n => pl + L(n) / L(NS[NS.length - 1]) * (W - pl - pr), Y = v => pt + (1 - (v - 0.3) / 0.7) * (H - pt - pb);
    g.font = `11px ${css("--mono")}`; g.fillStyle = css("--ink-2"); g.strokeStyle = css("--line"); g.lineWidth = 1;
    [0.3, 0.5, 0.75, 1].forEach(v => { g.beginPath(); g.moveTo(pl, Y(v)); g.lineTo(W - pr, Y(v)); g.stroke(); g.textAlign = "right"; g.textBaseline = "middle"; g.fillText(pct(v), pl - 6, Y(v)); });
    g.textAlign = "center"; g.textBaseline = "top"; NS.forEach(n => g.fillText(String(n), X(n), H - pb + 7));
    const col = { one: "--ink-2", vote: "--neg", best: "--pos" };
    CURVES.forEach(c => {
      g.strokeStyle = css(col[c.how]); g.fillStyle = g.strokeStyle; g.lineWidth = 2.2; g.setLineDash(c.dash);
      g.beginPath(); NS.forEach((n, i) => (i ? g.lineTo(X(n), Y(c.pts[i])) : g.moveTo(X(n), Y(c.pts[i])))); g.stroke();
      g.setLineDash([]); NS.forEach((n, i) => { g.beginPath(); g.arc(X(n), Y(c.pts[i]), 2.6, 0, 7); g.fill(); });
    });
  }
  const py = (ks, how, n) => ks.reduce((a, k) => a + (how === "one" ? D.scores[k].one : D.scores[k][how][n]), 0) / ks.length;
  let worst = 0;
  [[IN, 0], [OUT, 3]].forEach(([ks, o]) => ["one", "vote", "best"].forEach((how, h) => NS.forEach((n, i) => { worst = Math.max(worst, Math.abs(CURVES[o + h].pts[i] - py(ks, how, n))); })));
  const same = worst < 1e-9;
  $("#tt-chart-ok").innerHTML = same ? `${TB.tick} Your browser just recomputed these curves from all ${(D.lists * D.tries * (K1 - K0 + 1)).toLocaleString("en")} recorded tries; they match Python's.` : "Your browser's curves differ from Python's.";

  // ------------------------------------------------------------ try it: many lists at one length, live
  function chunks(jobs, each, done, size = 2) {
    let i = 0;
    const go = () => { const end = Math.min(jobs.length, i + size); for (; i < end; i++) each(jobs[i], i); if (i < jobs.length) setTimeout(go, 0); else done(); };
    setTimeout(go, 0);
  }
  let run = 0, tryN = 7;
  const LISTS = 20;
  function sweep(k) {
    const me = ++run, r = Trainer.rng(500 + +k), jobs = [], t = { one: 0, vote: 0, best: 0, tries: 0, toks: 0, n: 0 };
    for (let i = 0; i < LISTS; i++) jobs.push(Array.from({ length: +k }, () => (r() < 0.5 ? "0" : "1")).join(""));
    const show = fin => {
      TB.bars($("#ty-bars"), [["one", "one try"], ["vote", `vote of ${tryN}`], ["best", `checker, ${tryN}`]].map(([key, label]) => ({ label, v: key === "one" ? t.one / Math.max(1, t.tries) : t[key] / Math.max(1, t.n), text: key === "one" ? pct(t.one / Math.max(1, t.tries)) : `${t[key]}/${t.n}` })), { max: 1 });
      $("#ty-note").textContent = fin ? `${LISTS} random lists of ${k} presses, ${tryN} tries each, sampled in your browser just now${+k > TR ? " (longer than any list in training)" : ""}. ` +
        `One try costs ${(t.toks / t.tries).toFixed(1)} passes on average; ${tryN} tries cost ${(tryN * t.toks / t.tries).toFixed(0)}.` : `Trying list ${t.n} of ${LISTS}…`;
    };
    chunks(jobs, p => {
      if (me !== run) return;
      const rr = Trainer.rng(31 * t.n + 7), ws = Array.from({ length: tryN }, () => R.wrote(R.sample(M, p, TEMP, rr))), truth = String(R.solve(p).answer);
      ws.forEach(w => { t.tries++; t.toks += w.length; t.one += R.answerOf(R.prompt(p, "working") + w) === truth; });
      t.vote += R.vote(p, ws) === truth; t.best += R.bestOf(p, ws) === truth; t.n++;
      show(false);
    }, () => { if (me === run) show(true); });
  }
  let tryK = "8";
  $("#ty-k").insertAdjacentHTML("beforeend", range(K0, K1).map(k => `<button type="button" data-k="${k}" aria-pressed="${k === tryK}">${k}</button>`).join(""));
  $("#ty-k").addEventListener("click", e => { const b = e.target.closest("button[data-k]"); if (!b) return; $$("#ty-k button").forEach(x => x.setAttribute("aria-pressed", String(x === b))); tryK = b.dataset.k; sweep(tryK); });
  $("#ty-n").addEventListener("click", e => { const b = e.target.closest("button[data-n]"); if (!b) return; $$("#ty-n button").forEach(x => x.setAttribute("aria-pressed", String(x === b))); tryN = +b.dataset.n; sweep(tryK); });

  if (TB.onTheme) TB.onTheme(chart);
  addEventListener("resize", chart);
  sample(); pic(1e9); chart();
  setTimeout(() => sweep(tryK), 300);
})();
