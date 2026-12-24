/* Track F, lesson 6: from the robot to the LLM. js/learn.js learners step command by command: each command's words
   light up in the colour of the job they push towards, the job chances and each job's strongest words update; then the
   next-word model writes, and the reader's own command is classified. */
(function () {
  "use strict";
  const $ = s => document.querySelector(s), $$ = s => Array.from(document.querySelectorAll(s));
  const X = JSON.parse($("#ml-data").textContent), L = window.LEARN, RW = window.RW, J = L.JOBS;
  const reduce = () => matchMedia("(prefers-reduced-motion: reduce)").matches;
  const NAMES = { charge: "charge", dodge: "dodge", careful: "careful", track: "track" };
  const colours = () => [RW.css("--ok"), RW.css("--neg"), RW.css("--accent-ink"), RW.css("--a-code")];
  const esc = s => s.replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const pct = v => Math.round(v * 100) + "%";
  const { train, test } = L.split();

  // a command as word chips: each known word tinted by the job its weights favour, by how strongly
  function card(el, text, C, job) {
    const col = colours(), surf = RW.css("--surface"), dark = RW.mix(surf, surf, 0).match(/\d+/g).reduce((a, b) => a + +b, 0) < 384;
    el.innerHTML = L.words(text).map(w => {
      const i = C.V.indexOf(w);
      if (i < 0) return `<span class="w unk">${esc(w)}</span>`;
      const row = C.W[i], k = L.argmax(row), m = Math.max(...row.map(Math.abs)), t = m ? Math.min(1, Math.max(0, row[k]) / 2.5) : 0;
      return `<span class="w" style="background:${RW.mix(surf, col[k], 0.1 + (dark ? 0.26 : 0.5) * t)};--u:${t ? col[k] : "var(--line)"}" title="${NAMES[J[k]]} ${row[k].toFixed(2)}">${esc(w)}</span>`;
    }).join(" ") + (job ? `<span class="tag">${job}</span>` : "");
  }
  function chances(el, p, right) {
    const col = colours();
    el.innerHTML = J.map((j, k) => `<div class="job${right === j ? " right" : ""}"><span class="n"><i style="background:${col[k]}"></i>${NAMES[j]}</span><span class="t"><b style="width:${(100 * p[k]).toFixed(1)}%;background:${col[k]}"></b></span><span class="v">${pct(p[k])}</span></div>`).join("");
  }
  function tops(el, C) {
    const col = colours();
    el.innerHTML = J.map((j, k) => {
      const top = C.V.map((w, i) => [w, C.W[i][k]]).sort((a, b) => b[1] - a[1]).slice(0, 5), m = Math.max(3, ...C.W.map(r => r[k]));
      return `<div class="col"><h4 style="border-color:${col[k]}">${NAMES[j]}</h4>${top.map(([w, v]) => `<div class="tw"><span>${esc(w)}</span><span class="t"><b style="width:${(100 * Math.max(0, v) / m).toFixed(1)}%;background:${col[k]}"></b></span><span class="v">${v.toFixed(1)}</span></div>`).join("")}</div>`;
    }).join("");
  }

  // part 1: training, live
  let kind = "softmax", C, timer = null;
  const EPOCHS = () => (kind === "softmax" ? X.soft.epochs : X.per.epochs);
  const fresh = () => { C = L.classifier(kind, kind === "softmax" ? { lr: X.soft.lr, seed: X.soft.seed } : { seed: X.per.seed }); };
  const jobsEl = $("#ml-jobs");
  function draw() {
    const x = C.last;
    if (!x) { $("#ml-card").innerHTML = `<span class="w unk">every weight starts at 0</span>`; tops(jobsEl, C); $("#ml-cap").textContent = `${train.length} training commands, ${test.length} held out. Press Play the training.`; return; }
    card($("#ml-card"), x.text, C, x.job);
    const p = x.p || L.softmax(L.scores(C.W, C.b, x.ids));
    tops(jobsEl, C);
    const done = C.log.length, last = C.log[done - 1];
    $("#ml-cap").textContent = `Pass ${C.epoch + (C.i ? 1 : 0) || 1}, command ${C.i || train.length} of ${train.length}: a ${x.job} command, guessed ${x.guess}${x.wrong ? (kind === "perceptron" ? ", wrong, so the weights move" : ", wrong") : ", right"}.` +
      (kind === "softmax" ? ` Chance it gave ${x.job}: ${pct(x.p[J.indexOf(x.job)])}.` : "") + (last ? ` After pass ${done}: ${pct(last.train)} of training and ${pct(last.test)} of held-out commands right.` : "");
    chances(cbars, p, x.job);
  }
  const cbars = document.createElement("div"); cbars.className = "ml-chances"; $("#ml-card").after(cbars);
  const play = $("#ml-play"), label = play.textContent;
  const halt = () => { clearTimeout(timer); timer = null; play.textContent = label; };
  play.addEventListener("click", () => {
    if (timer) { halt(); return; }
    if (C.epoch >= EPOCHS()) fresh();
    if (reduce()) { C.run(EPOCHS()); draw(); return; }
    play.textContent = "Pause";
    let n = 0;
    const tick = () => {
      if (C.epoch >= EPOCHS()) { halt(); draw(); return; }
      const fast = C.epoch >= 1;   // the first pass command by command, then a pass at a time
      if (fast) { const e = C.epoch; while (C.epoch === e) C.step(); } else C.step();
      draw(); n++; timer = setTimeout(tick, fast ? 230 : 120);
    };
    tick();
  });
  $("#ml-step").addEventListener("click", () => { halt(); if (C.epoch >= EPOCHS()) fresh(); C.step(); draw(); });
  $("#ml-reset").addEventListener("click", () => { halt(); fresh(); draw(); });
  $("#ml-kind").addEventListener("click", ev => { const b = ev.target.closest("button[data-v]"); if (!b) return; $$("#ml-kind button").forEach(x => x.setAttribute("aria-pressed", String(x === b))); halt(); kind = b.dataset.v; fresh(); draw(); });

  const S = L.softmaxRegression(X.soft.epochs, X.soft.lr, X.soft.seed), P = L.perceptron(X.per.epochs, X.per.seed);
  function chart() {
    const a = RW.css("--accent-ink"), b = RW.css("--ink-2"), pad = (ys, n) => ys.concat(Array(Math.max(0, n - ys.length)).fill(ys[ys.length - 1]));
    RW.chart($("#ml-chart"), [{ ys: pad(P.log.map(x => x.test), X.soft.epochs), colour: b, width: 1.6 }, { ys: S.log.map(x => x.test), colour: a, width: 2.5 }], { xlabel: "pass over the training commands", ymin: 0, ymax: 1, height: 180, xmax: X.soft.epochs });
    $("#ml-key").innerHTML = `<li><i style="background:${a}"></i>softmax regression</li><li><i style="background:${b}"></i>perceptron</li>`;
  }

  // part 2: the next-word model
  const N = L.nextWord(X.next.epochs, X.next.lr);
  let first = X.firsts[0], sampleSeed = 1, wt = null;
  function nextBars(word) {
    const p = L.softmax(N.W[N.V.indexOf(word)]), top = p.map((v, k) => [N.V[k], v]).sort((a, b) => b[1] - a[1]).slice(0, 5);
    $("#nw-bars").innerHTML = `<p class="pic-sub">After "${esc(word)}":</p>` + top.map(([w, v]) => `<div class="job"><span class="n">${esc(w === L.END ? "(end)" : w)}</span><span class="t"><b style="width:${(100 * v).toFixed(1)}%"></b></span><span class="v">${pct(v)}</span></div>`).join("");
  }
  function writeOut(words) {
    clearTimeout(wt);
    const show = i => { $("#nw-line").innerHTML = words.slice(0, i + 1).map((w, j) => `<span class="w${j === i ? " now" : ""}">${esc(w)}</span>`).join(" "); nextBars(words[i]); };
    if (reduce()) { show(words.length - 1); return; }
    let i = 0; const tick = () => { show(i); if (++i < words.length) wt = setTimeout(tick, 420); }; tick();
  }
  $("#nw-first").addEventListener("click", ev => { const b = ev.target.closest("button[data-v]"); if (!b) return; $$("#nw-first button").forEach(x => x.setAttribute("aria-pressed", String(x === b))); first = b.dataset.v; writeOut([first]); });
  $("#nw-write").addEventListener("click", () => writeOut(L.write(N, first)));
  $("#nw-sample").addEventListener("click", () => writeOut(L.sample(N, first, sampleSeed++)));
  function nchart() { RW.chart($("#nw-chart"), [{ ys: X.log, colour: RW.css("--accent-ink"), width: 2.5 }], { xlabel: "gradient step", ref: { y: X.best, label: "counting pairs" }, ymin: 0, ymax: 6, height: 170, xmax: X.log.length }); }

  // try it: your own command
  function tryIt() {
    const text = $("#ty-in").value, r = S.predict(text);
    card($("#ty-card"), text || " ", S);
    chances($("#ty-bars"), r.p, r.job);
    const unk = L.words(text).filter(w => !S.V.includes(w));
    $("#ty-note").textContent = r.ids.length ? `The robot thinks this is a ${r.job} command (${pct(Math.max(...r.p))} sure).${unk.length ? ` It has never seen: ${unk.join(", ")}.` : ""}` : "None of these words are in its vocabulary, so every job gets 25%.";
  }
  $("#ty-in").addEventListener("input", tryIt);

  const redraw = () => { draw(); chart(); nchart(); tryIt(); };
  if (window.TB && TB.onTheme) TB.onTheme(redraw);
  addEventListener("resize", () => { chart(); nchart(); });
  fresh(); redraw(); writeOut([first]);
})();
