/* Track E: process reward models. Two small PRMs (prm_models.js) score every step a hot writer wrote; reason.js has
   the same labels and scoring as prm.py. The page recomputes every recorded pick with the browser's own PRMs. */
(function () {
  "use strict";
  const $ = s => document.querySelector(s), $$ = s => Array.from(document.querySelectorAll(s));
  const TB = window.TB, R = window.REASON, D = window.PRM, X = JSON.parse($("#pr-data").textContent);
  const css = k => getComputedStyle(document.documentElement).getPropertyValue(k).trim();
  const M = { own: Trainer.importJSON(D.models.own).model, planted: Trainer.importJSON(D.models.planted).model };
  const NAME = { own: "on the writer's own mistakes only", planted: "with planted mistakes too" };
  const pct = v => Math.round(100 * v) + "%", lw = a => (a === "1" ? "on" : a === "0" ? "off" : "?");
  const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);

  // one written try, every labelled character marked by the PRM's verdict
  function marked(p, w, sc) {
    const at = new Map(sc.map(s => [s.i, s]));
    return Array.from(w.replace(/\.$/, "■"), (ch, i) => {
      const s = at.get(i);
      return s ? `<span class="pr-st ${s.p >= 0.5 ? "ok" : "no"}" title="${ch}: PRM says ${pct(s.p)} good">${ch}</span>` : esc(ch);
    }).join("");
  }

  // ------------------------------------------------------------ picture: one list, its tries, the PRM's pick
  let ex = 0, kind = "planted";
  function pic(k) {
    const e = X.examples[ex], p = e.p, ws = e.tries, truth = String(R.solve(p).answer), u = Math.min(k, ws.length);
    const sc = ws.map(w => R.prmScores(M[kind], p, w)), mins = sc.map(s => (s.length ? Math.min(...s.map(x => x.p)) : 0));
    let best = 0; for (let i = 1; i < u; i++) if (mins[i] > mins[best]) best = i;
    $("#pr-tries").innerHTML = ws.slice(0, u).map((w, i) => {
      const a = R.answerOf(R.prompt(p, "working") + w);
      return `<li class="${a === truth ? "good" : "bad"}${i === best && u === ws.length ? " pick" : ""}"><span class="tt-n">${i + 1}</span><span class="rs-text"><span class="rs-q">${p}:</span>${marked(p, w, sc[i])}</span>` +
        `<span class="tk-mark">weakest ${mins[i].toFixed(2)}${R.checks(p, w) ? " · checks" : ""}${i === best && u === ws.length ? " · picked" : ""}</span></li>`;
    }).join("");
    if (u < ws.length) { $("#pr-cap").textContent = `Try ${u} of ${ws.length}. The judge reads it once and gives every lamp state and the answer its chance of being good.`; return; }
    const pa = R.answerOf(R.prompt(p, "working") + ws[best]);
    $("#pr-cap").textContent = `The lamp ends ${lw(truth)}. The judge trained ${NAME[kind]} trusts try ${best + 1} most (its weakest step ${mins[best].toFixed(2)}) and says ${lw(pa)}: ${pa === truth ? "right" : "wrong"}. ` +
      `${ws.filter(w => R.checks(p, w)).length} of ${ws.length} tries have working that checks.`;
  }
  const n = () => X.examples[ex].tries.length;
  PLAY.bind($("#pr-play"), { get n() { return n() + 1; }, ms: 420, step: k => pic(k), end: () => pic(1e9) });
  $("#pr-ex").addEventListener("click", e => { const b = e.target.closest("button[data-i]"); if (!b) return; $$("#pr-ex button").forEach(x => x.setAttribute("aria-pressed", String(x === b))); ex = +b.dataset.i; pic(1e9); });
  $("#pr-kind").addEventListener("click", e => { const b = e.target.closest("button[data-k]"); if (!b) return; $$("#pr-kind button").forEach(x => x.setAttribute("aria-pressed", String(x === b))); kind = b.dataset.k; pic(1e9); });

  // ------------------------------------------------------------ recorded: share right against tries, recomputed here
  const NS = D.ns, KS = X.trained, LINES = [["one", "--ink-2", [2, 3]], ["vote", "--neg", []], ["checker", "--pos", []], ["own", "--rc-window", [6, 4]], ["planted", "--rc-hybrid", []]];
  const mean = f => KS.reduce((a, k) => a + f(D.stats[k]), 0) / KS.length;
  function chart() {
    const cv = $("#pr-acc"), r = devicePixelRatio || 1, W = cv.clientWidth || 720, Hh = 260, pl = 44, pr = W < 560 ? 12 : 150, pt = 12, pb = 30;
    cv.width = W * r; cv.height = Hh * r; cv.style.height = Hh + "px";
    const g = cv.getContext("2d"); g.setTransform(r, 0, 0, r, 0, 0);
    const lo = X.floor, Xn = v => pl + (Math.log2(v) / Math.log2(NS[NS.length - 1])) * (W - pl - pr), Y = v => Hh - pb - ((v - lo) / (1 - lo)) * (Hh - pt - pb);
    g.font = `11px ${css("--mono")}`; g.fillStyle = css("--ink-2"); g.strokeStyle = css("--line"); g.lineWidth = 1;
    for (let v = lo; v <= 1.0001; v += 0.05) { g.beginPath(); g.moveTo(pl, Y(v)); g.lineTo(W - pr, Y(v)); g.stroke(); g.textAlign = "right"; g.textBaseline = "middle"; g.fillText(pct(v), pl - 6, Y(v)); }
    g.textAlign = "center"; g.textBaseline = "top"; NS.forEach(v => g.fillText(String(v), Xn(v), Hh - pb + 7));
    // end labels, nudged apart so lines that finish together stay readable
    const ends = LINES.map(([key]) => ({ key, y: Y(mean(s => (key === "one" ? s.one : s[key][NS[NS.length - 1]]))) })).sort((a, b) => a.y - b.y);
    for (let i = 1; i < ends.length; i++) ends[i].y = Math.max(ends[i].y, ends[i - 1].y + 13);
    const endY = Object.fromEntries(ends.map(e => [e.key, e.y]));
    LINES.forEach(([key, col, dash]) => {
      const pts = NS.map(v => mean(s => (key === "one" ? s.one : s[key][v])));
      g.strokeStyle = g.fillStyle = css(col); g.lineWidth = 2.2; g.setLineDash(dash); g.beginPath();
      NS.forEach((v, i) => (i ? g.lineTo(Xn(v), Y(pts[i])) : g.moveTo(Xn(v), Y(pts[i])))); g.stroke(); g.setLineDash([]);
      NS.forEach((v, i) => { g.beginPath(); g.arc(Xn(v), Y(pts[i]), 2.6, 0, 7); g.fill(); });
      if (pr > 100) { g.textAlign = "left"; g.textBaseline = "middle"; g.font = `11px ${css("--sans")}`; g.fillText({ one: "one try", vote: "vote", checker: "checker", own: "PRM, own mistakes", planted: "PRM, planted too" }[key], W - pr + 8, endY[key]); g.font = `11px ${css("--mono")}`; }
    });
  }
  // every PRM pick, recomputed in chunks so the page stays responsive
  function recheck() {
    const jobs = [];
    Object.entries(D.tests).forEach(([k, lists]) => lists.forEach((p, i) => jobs.push([k, p, i])));
    const sc = { own: {}, planted: {} }; let j = 0;
    const go = () => {
      const end = Math.min(jobs.length, j + 20);
      for (; j < end; j++) { const [k, p, i] = jobs[j]; for (const kd of ["own", "planted"]) (sc[kd][k] = sc[kd][k] || [])[i] = D.record[k][i].map(w => R.prmScore(M[kd], p, w)); }
      if (j < jobs.length) { $("#pr-chart-ok").textContent = `Your browser is rescoring every recorded try: ${j} of ${jobs.length} lists…`; setTimeout(go, 0); return; }
      let bad = 0, total = 0;
      for (const kd of ["own", "planted"]) for (const [k, lists] of Object.entries(D.tests)) for (const v of NS) {
        const right = lists.filter((p, i) => { const s = sc[kd][k][i].slice(0, v); let b = 0; s.forEach((x, q) => { if (x > s[b]) b = q; }); return R.answerOf(R.prompt(p, "working") + D.record[k][i][b]) === String(R.solve(p).answer); }).length / lists.length;
        total++; if (Math.abs(right - D.stats[k][kd][v]) > 1e-9) bad++;
      }
      $("#pr-chart-ok").innerHTML = bad === 0 ? `${TB.tick} Your browser just rescored all ${(jobs.length * D.tries).toLocaleString("en")} recorded tries with both PRMs; all ${total} pick scores match Python's.` : `${bad} of ${total} pick scores differ from Python's in this browser.`;
    };
    setTimeout(go, 400);
  }

  // ------------------------------------------------------------ try it: your own working, scored step by step
  function tryIt() {
    const p = $("#ty-p").value.replace(/[^01]/g, "").slice(0, 12), w0 = $("#ty-w").value.replace(/[^01,=]/g, "");
    if (!p) { $("#ty-note").textContent = "Type the presses, 0s and 1s."; return; }
    const w = w0 + ".", truth = R.solve(p);
    $("#ty-out").innerHTML = ["own", "planted"].map(kd => {
      const s = R.prmScores(M[kd], p, w), m = s.length ? Math.min(...s.map(x => x.p)) : 0;
      return `<li class="${m >= 0.5 ? "good" : "bad"}"><span class="rs-text"><span class="rs-q">Judge ${NAME[kd]}: </span>${marked(p, w, s)}</span><span class="tk-mark">weakest ${m.toFixed(2)}</span></li>`;
    }).join("");
    $("#ty-note").textContent = `The true working is ${truth.run.join(",")}=${truth.answer}. Your working ${R.checks(p, w) ? "checks" : "does not check"}. Hover over a marked step for its score; a doubled blue line marks a step the judge calls bad.`;
  }
  ["#ty-p", "#ty-w"].forEach(s => $(s).addEventListener("input", tryIt));

  if (TB.onTheme) TB.onTheme(() => chart());
  addEventListener("resize", chart);
  pic(1e9); chart(); tryIt(); recheck();
})();
