/* Track F, lesson 4: Q-learning, live. A js/mdp.js learner steps through the bridge and the robot world draws its
   Q-values as four triangles per cell; then four weights learned on the bridge, and the plan they give in a hall the
   robot has never seen. */
(function () {
  "use strict";
  const $ = s => document.querySelector(s), $$ = s => Array.from(document.querySelectorAll(s));
  const X = JSON.parse($("#ql-data").textContent), M = window.MDP, RW = window.RW;
  const reduce = () => matchMedia("(prefers-reduced-motion: reduce)").matches;
  const f2 = v => (Math.round(v * 100) / 100).toFixed(2).replace("-", "−");
  const where = k => { const [r, c] = M.rc(k); return `row ${r}, column ${c}`; };
  const look = d => M.STEP[d] || [0, 1];

  // part 1: the table, live
  let L, trail, speed = 1, timer = null;
  const fresh = () => { L = M.learner(X.bridge, { seed: X.tab.seed, alpha: X.tab.alpha, epsilon: X.tab.epsilon }); trail = [L.s]; };
  function draw() {
    const quads = new Map();
    for (const [k, q] of L.Q) if (!M.terminal(X.bridge, k)) quads.set(k, q);
    const cv = $("#ql-cv"), cell = Math.min(64, RW.fit(cv, X.bridge, 64));
    const { g, s } = RW.grid(cv, X.bridge, { quads, heatMax: 10, trail: trail.map(M.rc), cell });
    const [r, c] = M.rc(L.s); RW.robot(g, c * s + s / 2, r * s + s / 2, s, look(L.policy(L.s)));
    const n = { C: 0, P: 0, time: 0 }; for (const x of L.log) n[x.end]++;
    $("#ql-cap").textContent = `Run ${L.episode + 1}, move ${L.n}. Finished runs: ${n.C} reached the charger, ${n.P} fell into a pit, ${n.time} ran out of moves.`;
    const x = L.last;
    $("#ql-eq").textContent = x
      ? `Last update, at ${where(x.from)} moving ${x.action}${x.explore ? " (random)" : ""}${x.slid ? ", slid" : ""}: reward ${f2(x.reward)}, surprise δ = ${f2(x.delta)}, so Q went from ${f2(L.Q.get(x.from)[M.ACTIONS.indexOf(x.action)] - X.tab.alpha * x.delta)} to ${f2(L.Q.get(x.from)[M.ACTIONS.indexOf(x.action)])}.`
      : "Every guess starts at 0. Press Learn.";
    const ys = L.log.map(x => x.ret), avg = ys.map((_, i) => { const a = ys.slice(Math.max(0, i - 19), i + 1); return a.reduce((p, q) => p + q, 0) / a.length; });
    RW.chart($("#ql-chart"), [{ ys, colour: RW.css("--ink-2"), width: 1, alpha: 0.45, n: X.tab.episodes }, { ys: avg, colour: RW.css("--accent-ink"), width: 2.5, n: X.tab.episodes }],
      { xlabel: "run", ref: { y: X.best, label: "best plan" }, ymin: -17, ymax: 10, height: 190 });
  }
  const step = () => {
    if (L.episode >= X.tab.episodes) return false;
    if (speed === 1) { const x = L.step(); trail = x.ended ? [L.s] : [...trail.slice(-14), L.s]; }
    else { const e = L.episode + (speed === 0 ? 1 : 20); while (L.episode < Math.min(e, X.tab.episodes)) L.step(); trail = [L.s]; }
    return true;
  };
  const play = $("#ql-play"), label = play.textContent;
  const halt = () => { clearTimeout(timer); timer = null; play.textContent = label; };
  play.addEventListener("click", () => {
    if (timer) { halt(); return; }
    if (L.episode >= X.tab.episodes) fresh();
    if (reduce()) { while (step()); draw(); return; }
    play.textContent = "Pause";
    const tick = () => { if (!step()) { halt(); draw(); return; } draw(); timer = setTimeout(tick, speed === 1 ? 110 : speed === 0 ? 70 : 60); };
    tick();
  });
  $("#ql-reset").addEventListener("click", () => { halt(); fresh(); draw(); });
  $("#ql-speed").addEventListener("click", ev => {
    const b = ev.target.closest("button[data-v]"); if (!b) return;
    $$("#ql-speed button").forEach(x => x.setAttribute("aria-pressed", String(x === b))); speed = +b.dataset.v;
  });

  // part 2: four weights, and the hall
  const F = M.learner(X.bridge, { kind: "features", seed: X.fea.seed, alpha: X.fea.alpha, epsilon: X.fea.epsilon }).run(X.fea.episodes);
  const Dh = M.chargerDistance(X.hall);
  let u = F.trace.length - 1, walk = null;
  const colours = () => [RW.css("--ink-2"), RW.css("--accent-ink"), RW.css("--neg"), RW.css("--ok")];
  const plan = w => k => M.ACTIONS[M.greedy(M.ACTIONS.map(a => M.dot(w, M.features(X.hall, Dh, k, a, 0.2))))];
  function drawHall(note) {
    const w = F.trace[u], heat = new Map(), arrows = new Map(), P = plan(w);
    for (const k of M.states(X.hall)) if (!M.terminal(X.hall, k)) { heat.set(k, Math.max(...M.ACTIONS.map(a => M.dot(w, M.features(X.hall, Dh, k, a, 0.2))))); arrows.set(k, P(k)); }
    const cv = $("#fq-cv"), cell = Math.min(52, RW.fit(cv, X.hall, 52));
    const { g, s } = RW.grid(cv, X.hall, { heat, heatMax: 10, arrows, trail: walk ? walk.cells.slice(0, walk.i + 1).map(M.rc) : null, cell });
    const at = walk ? walk.cells[walk.i] : M.find(X.hall, "S"), [r, c] = M.rc(at);
    if (!M.terminal(X.hall, at)) RW.robot(g, c * s + s / 2, r * s + s / 2, s, look(P(at)));
    const col = colours();
    RW.chart($("#fq-chart"), M.FEATURES.map((name, j) => ({ ys: F.trace.map(t => t[j]), colour: col[j], width: 1.4 })),
      { xlabel: "run on the bridge", upto: u + 1, ymin: -8, ymax: 9, height: 210, xmax: F.trace.length - 1 });
    $("#fq-key").innerHTML = M.FEATURES.map((name, j) => `<li><i style="background:${col[j]}"></i>${name}: <b>${f2(F.trace[u][j])}</b></li>`).join("");
    if (note) $("#fq-cap").textContent = note;
  }
  const hallNote = () => { const run = M.runPolicy(X.hall, plan(F.trace[u]), { episodes: 500 }); return `After ${u} runs on the bridge, in the hall this plan reaches the charger ${run.C} times in 500, falls ${run.P} times and runs out of moves ${run.time} times.`; };
  PLAY.bind($("#fq-play"), { n: Math.ceil((F.trace.length - 1) / 10) + 1, ms: 60, step: i => { walk = null; u = Math.min(F.trace.length - 1, i * 10); drawHall(`Run ${u} on the bridge. Weights: ${F.trace[u].map(f2).join(", ")}.`); }, end: () => { u = F.trace.length - 1; drawHall(hallNote()); } });
  let walkSeed = 1, wt = null;
  const wb = $("#fq-walk"), wl = wb.textContent;
  wb.addEventListener("click", () => {
    if (wt) { clearTimeout(wt); wt = null; wb.textContent = wl; return; }
    const r = M.rng(walkSeed++), P = plan(F.trace[u]), cells = [M.find(X.hall, "S")]; let c = cells[0];
    for (let i = 0; i < 100 && !M.terminal(X.hall, c); i++) { c = M.slide(X.hall, c, P(c), 0.2, r()); cells.push(c); }
    const e = M.at(X.hall, c), end = e === "C" ? "reached the charger" : e === "P" ? "slid into a pit" : "ran out of moves";
    walk = { cells, i: 0 };
    if (reduce()) { walk.i = cells.length - 1; drawHall(`The robot ${end} after ${cells.length - 1} moves.`); return; }
    wb.textContent = "Stop"; let i = 0;
    const tick = () => { if (!walk) { wt = null; wb.textContent = wl; return; } walk.i = i; drawHall(i === cells.length - 1 ? `The robot ${end} after ${i} moves.` : `Move ${i} in the hall.`); if (++i >= cells.length) { wt = null; wb.textContent = wl; } else wt = setTimeout(tick, 160); };
    tick();
  });

  // try it: both robots again
  let te = 0.2, ta = 0.5;
  const seg = (sel, set) => $(sel).addEventListener("click", ev => { const b = ev.target.closest("button[data-v]"); if (!b) return; $$(`${sel} button`).forEach(x => x.setAttribute("aria-pressed", String(x === b))); set(+b.dataset.v); });
  seg("#ty-eps", v => (te = v)); seg("#ty-alpha", v => (ta = v));
  $("#ty-run").addEventListener("click", () => {
    $("#ty-note").textContent = "Training…";
    setTimeout(() => {
      const seed = 1 + Math.floor(Math.random() * 1e6);
      const t = M.learner(X.bridge, { seed, alpha: ta, epsilon: te }).run(X.tab.episodes), f = M.learner(X.bridge, { kind: "features", seed, alpha: X.fea.alpha, epsilon: te }).run(X.fea.episodes);
      const o = { episodes: 500 }, a = M.runPolicy(X.bridge, k => t.policy(k), o), b = M.runPolicy(X.bridge, k => f.policy(k), o), h = M.runPolicy(X.hall, plan(f.w), o);
      const big = Math.max(...f.trace.flat().map(Math.abs));
      TB.bars($("#ty-bars"), [["Table, bridge", a], ["Weights, bridge", b], ["Weights, hall", h]].map(([l, x]) => ({ label: l, v: x.C / 500, text: `${x.C} of 500` })), { max: 1 });
      $("#ty-note").textContent = `Seed ${seed}, ε = ${te}, table α = ${ta}. Bars: how often each plan reached the charger, played 500 times without exploring. Weights after training: ${f.w.map(f2).join(", ")}${big > 50 ? " (they ran away: the step was too big for this run)" : ""}.`;
    }, 30);
  });

  const redraw = () => { draw(); drawHall(); };
  if (window.TB && TB.onTheme) TB.onTheme(redraw);
  addEventListener("resize", redraw);
  fresh(); draw(); drawHall(hallNote());
})();
