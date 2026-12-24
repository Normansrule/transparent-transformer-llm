/* Track F, lesson 3: value iteration. Draws each sweep of js/mdp.js on the robot world (js/robotworld.js) as a heat
   map with arrows, sends the robot along the plan with real slides, and lets the reader build a floor. */
(function () {
  "use strict";
  const $ = s => document.querySelector(s), $$ = s => Array.from(document.querySelectorAll(s));
  const X = JSON.parse($("#vi-data").textContent), M = window.MDP, RW = window.RW;
  const rules = { ...X.presets.careful };
  let vi = null, shown = 1e9, walk = null, walker = null;
  const fmt = v => (Math.abs(v) < 0.005 ? "0" : (Math.round(v * 10) / 10).toFixed(1).replace("-", "−"));
  const look = d => M.STEP[d] || [0, 1];
  const solve = w => M.valueIteration(w, rules);

  function draw() {
    if (!vi) vi = solve(X.world);
    const k = Math.min(shown, vi.sweeps.length - 1), V = vi.sweeps[k];
    const heat = new Map(), marks = new Map(), arrows = new Map();
    for (const [c, v] of V) if (!M.terminal(X.world, c)) {
      heat.set(c, v); marks.set(c, fmt(v));
      if (k === vi.sweeps.length - 1) arrows.set(c, vi.policy.get(c));
      else if (k > 0) { const q = M.ACTIONS.map(a => M.outcomes(X.world, c, a, rules.noise).reduce((t, [p, u]) => t + p * (M.reward(X.world, u, rules.living) + rules.gamma * vi.sweeps[k - 1].get(u)), 0)); arrows.set(c, M.ACTIONS[M.greedy(q)]); }
    }
    const cv = $("#vi-cv"), cell = Math.min(64, RW.fit(cv, X.world, 64));
    const trail = walk ? walk.cells.slice(0, walk.i + 1).map(M.rc) : null;
    const { g, s } = RW.grid(cv, X.world, { cell, heat, heatMax: 10, marks: walk ? null : marks, arrows, trail });
    const at = walk ? walk.cells[walk.i] : M.find(X.world, "S"), [r, c] = M.rc(at);
    if (!walk || !M.terminal(X.world, at)) RW.robot(g, c * s + s / 2, r * s + s / 2, s, look(vi.policy.get(at)));
    const S = M.find(X.world, "S");
    if (walk) {
      const end = M.at(X.world, at), done = walk.i === walk.cells.length - 1;
      $("#vi-cap").textContent = done
        ? `${end === "C" ? "Reached the charger" : end === "P" ? "Slid into a pit" : "Out of moves"} after ${walk.i} moves, ${walk.slides} of them slides. Walks so far: ${walker.C} reached the charger, ${walker.P} fell.`
        : `Move ${walk.i}: ${walk.slides} slides so far.`;
    } else {
      $("#vi-cap").textContent = k < vi.sweeps.length - 1
        ? `Sweep ${k} of ${vi.deltas.length}. Biggest change this sweep: ${k ? vi.deltas[k - 1].toExponential(1) : "none yet"}. Value at the start: ${fmt(V.get(S))}.`
        : `Settled after ${vi.deltas.length} sweeps. Value at the start: ${vi.V.get(S).toFixed(2)}. First move: ${vi.policy.get(S)}.`;
    }
    RW.chart($("#vi-chart"), [{ ys: vi.deltas, colour: RW.css("--accent-ink") }], { log: true, xlabel: "sweep", upto: k, height: 170 });
  }
  const resolve = () => { vi = null; walk = null; shown = 1e9; draw(); rerun(); };

  PLAY.bind($("#vi-play"), { get n() { if (!vi) vi = solve(X.world); return vi.sweeps.length; }, ms: 90, step: i => { walk = null; shown = i; draw(); }, end: () => { shown = 1e9; draw(); } });
  // send the robot: one walk along the plan with real slides; reduced motion shows the finished walk
  let walkSeed = 1, timer = null;
  walker = { C: 0, P: 0 };
  const btn = $("#vi-walk"), label = btn.textContent;
  const stopWalk = () => { clearTimeout(timer); timer = null; btn.textContent = label; };
  btn.addEventListener("click", () => {
    if (timer) { stopWalk(); return; }
    if (!vi) vi = solve(X.world);
    const r = M.rng(walkSeed++), cells = [M.find(X.world, "S")], slid = [false]; let c = cells[0];
    for (let i = 0; i < 60 && !M.terminal(X.world, c); i++) { const a = vi.policy.get(c), t = M.slide(X.world, c, a, rules.noise, r()); slid.push(t !== M.move(X.world, c, a)); c = t; cells.push(c); }
    const e = M.at(X.world, c); if (e in walker) walker[e]++;
    walk = { cells, i: 0, slides: 0 }; shown = 1e9;
    const me = walk;
    const show = i => { if (walk !== me) return false; walk.i = i; walk.slides = slid.slice(0, i + 1).filter(Boolean).length; draw(); };
    if (matchMedia("(prefers-reduced-motion: reduce)").matches) { show(cells.length - 1); return; }
    btn.textContent = "Stop"; let i = 0;
    const tick = () => { if (show(i) === false) { timer = null; btn.textContent = label; return; } if (++i >= cells.length) { timer = null; btn.textContent = label; } else timer = setTimeout(tick, 230); };
    timer = setTimeout(tick, 0);
  });

  const sync = () => {
    for (const [id, k] of [["noise", "noise"], ["gamma", "gamma"], ["living", "living"]]) { $(`#vi-${id}`).value = rules[k]; $(`#vi-${id}-v`).textContent = String(rules[k]).replace("-", "−"); }
  };
  $("#vi-preset").addEventListener("click", ev => {
    const b = ev.target.closest("button[data-p]"); if (!b) return;
    $$("#vi-preset button").forEach(x => x.setAttribute("aria-pressed", String(x === b)));
    Object.assign(rules, X.presets[b.dataset.p]); sync(); walker = { C: 0, P: 0 }; resolve();
  });
  for (const k of ["noise", "gamma", "living"]) $(`#vi-${k}`).addEventListener("input", ev => {
    rules[k] = +ev.target.value; sync(); walker = { C: 0, P: 0 };
    $$("#vi-preset button").forEach(x => x.setAttribute("aria-pressed", "false")); resolve();
  });

  // try it: an editable floor
  let mine = X.world.slice(), cur = [3, 4];
  const CYCLE = { ".": "P", P: "#", "#": "." };
  function rerun() {
    const v = M.valueIteration(mine, rules), S = M.find(mine, "S");
    const heat = new Map(), arrows = new Map();
    for (const [c, x] of v.V) if (!M.terminal(mine, c)) { heat.set(c, x); arrows.set(c, v.policy.get(c)); }
    const cv = $("#ty-cv"), cell = Math.min(56, RW.fit(cv, mine, 56));
    const { g, s } = RW.grid(cv, mine, { heat, heatMax: 10, arrows, ring: new Set([M.key(...cur)]), cell });
    const [r, c] = M.rc(S); RW.robot(g, c * s + s / 2, r * s + s / 2, s, look(v.policy.get(S)));
    const run = M.runPolicy(mine, k => v.policy.get(k), { noise: rules.noise, living: rules.living, episodes: 500 });
    $("#ty-note").textContent = `Value at the start ${v.V.get(S).toFixed(2)}, after ${v.deltas.length} sweeps. Played 500 times with real slides: ${run.C} reached the charger, ${run.P} fell into a pit, ${run.time} ran out of moves.`;
  }
  function flip(r, c) {
    if (r <= 0 || c <= 0 || r >= mine.length - 1 || c >= mine[0].length - 1) return;
    cur = [r, c]; const ch = mine[r][c];
    if (CYCLE[ch]) mine[r] = mine[r].slice(0, c) + CYCLE[ch] + mine[r].slice(c + 1);
    rerun();
  }
  $("#ty-cv").addEventListener("click", ev => { const b = $("#ty-cv").getBoundingClientRect(), s = b.width / mine[0].length; flip(Math.floor((ev.clientY - b.top) / s), Math.floor((ev.clientX - b.left) / s)); });
  $("#ty-cv").addEventListener("keydown", ev => {
    const d = { ArrowUp: [-1, 0], ArrowDown: [1, 0], ArrowLeft: [0, -1], ArrowRight: [0, 1] }[ev.key];
    if (d) { ev.preventDefault(); cur = [Math.min(mine.length - 2, Math.max(1, cur[0] + d[0])), Math.min(mine[0].length - 2, Math.max(1, cur[1] + d[1]))]; rerun(); }
    else if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); flip(cur[0], cur[1]); }
  });
  $("#ty-reset").addEventListener("click", () => { mine = X.world.slice(); rerun(); });

  const redraw = () => { draw(); rerun(); };
  if (window.TB && TB.onTheme) TB.onTheme(redraw);
  addEventListener("resize", redraw);
  sync(); redraw();
})();
