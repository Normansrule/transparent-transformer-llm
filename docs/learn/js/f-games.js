/* Track F, lesson 2: games. Plays a whole game from js/games.js on the robot world (js/robotworld.js): before each robot
   move, the value its search gave each move is written in the cell that move leads to. Then the states visited by
   minimax and alpha-beta, and 20 fresh games against a random drone. */
(function () {
  "use strict";
  const $ = s => document.querySelector(s), $$ = s => Array.from(document.querySelectorAll(s));
  const X = JSON.parse($("#gm-data").textContent), W = window.GAMES, RW = window.RW;
  const STEP = { north: [-1, 0], east: [0, 1], south: [1, 0], west: [0, -1], stay: [0, 0] };
  let kind = "minimax", depth = 2, policy = "chase", seed = 0, game = null;
  const fmt = v => (Math.abs(v) >= 100 ? Math.round(v) : Math.round(v * 10) / 10).toString();
  function board(s, values, spin, trail) {
    const arena = X.arena.map((row, r) => [...row].map((x, c) => (x === "#" ? "#" : s.bats.some(b => b[0] === r && b[1] === c) ? "b" : ".")).join(""));
    const marks = new Map();
    if (values) for (const [n, v] of values) { const [dr, dc] = STEP[n]; if (n !== "stay") marks.set(RW.key(s.robot[0] + dr, s.robot[1] + dc), fmt(v)); }
    const { g, s: z } = RW.grid($("#gm-cv"), arena, { marks, trail, cell: Math.min(56, RW.fit($("#gm-cv"), arena, 56)) });
    RW.drone(g, s.drone[1] * z + z / 2, s.drone[0] * z + z / 2, z, spin || 0, 1.6);
    RW.robot(g, s.robot[1] * z + z / 2, s.robot[0] * z + z / 2, z);
  }
  function show(k) {
    if (!game) game = W.play(kind, depth, policy, seed);
    const f = game.frames, i = Math.min(k, f.length - 1), fr = f[i], nx = f[i + 1];
    board(fr.s, nx && nx.who === "robot" ? nx.values : null, i * 0.7, f.slice(Math.max(0, i - 12), i + 1).filter(x => x.who !== "drone").map(x => x.s.robot));
    const robotMoves = f.slice(1, i + 1).filter(x => x.who === "robot").length;
    let cap = `Move ${robotMoves}. Score ${fr.s.score}. Batteries left: ${fr.s.bats.length}.`;
    if (nx && nx.who === "robot") cap += ` The robot's search visited ${nx.visited.toLocaleString("en")} states and picks ${nx.move} (${fmt(nx.values.find(v => v[0] === nx.move)[1])}).`;
    if (i === f.length - 1) cap = `${game.outcome === "win" ? "Won" : game.outcome === "caught" ? "Caught" : "Out of time"} after ${game.moves} robot moves. Final score ${game.score}.`;
    $("#gm-cap").textContent = cap;
  }
  const N = () => { if (!game) game = W.play(kind, depth, policy, seed); return game.frames.length; };
  PLAY.bind($("#gm-play"), { get n() { return N(); }, ms: 260, step: k => show(k), end: () => show(1e9) });
  const seg = (sel, attr, set) => $(sel).addEventListener("click", ev => { const b = ev.target.closest(`button[${attr}]`); if (!b) return; $$(`${sel} button`).forEach(x => x.setAttribute("aria-pressed", String(x === b))); set(b.getAttribute(attr)); game = null; show(0); });
  seg("#gm-kind", "data-k", v => (kind = v)); seg("#gm-depth", "data-d", v => (depth = +v)); seg("#gm-drone", "data-p", v => (policy = v));
  $("#gm-seed").addEventListener("click", () => {
    policy = "random"; seed = 1 + Math.floor(Math.random() * 1e6);
    $$("#gm-drone button").forEach(x => x.setAttribute("aria-pressed", String(x.dataset.p === "random")));
    game = null; show(0); $("#gm-cap").textContent += ` (Random drone, seed ${seed}.)`;
  });

  // states visited from the start, minimax against alpha-beta
  (function visits() {
    const G = W.setup(X.arena), rows = [];
    for (const d of [1, 2, 3, 4]) for (const k of ["minimax", "alphabeta"]) rows.push({ label: `${X.names[k]} ${d}`, v: W.searcher(G, k, d).choose(G.state).visited });
    const most = Math.max(...rows.map(r => r.v));
    TB.bars($("#gm-visits"), rows.map(r => ({ label: r.label, v: Math.log10(r.v) / Math.log10(most), text: r.v.toLocaleString("en") })), { max: 1 });
  })();

  // try it: 20 new games
  let tk = "expectimax", td = 2;
  const tseg = (sel, attr, set) => $(sel).addEventListener("click", ev => { const b = ev.target.closest(`button[${attr}]`); if (!b) return; $$(`${sel} button`).forEach(x => x.setAttribute("aria-pressed", String(x === b))); set(b.getAttribute(attr)); });
  tseg("#ty-kind", "data-k", v => (tk = v)); tseg("#ty-depth", "data-d", v => (td = +v));
  $("#ty-run").addEventListener("click", () => {
    $("#ty-note").textContent = "Playing…";
    setTimeout(() => {
      const base = 1 + Math.floor(Math.random() * 1e6), out = { win: 0, caught: 0, time: 0 }; let sum = 0;
      for (let i = 0; i < 20; i++) { const g = W.play(tk, td, "random", base + i); out[g.outcome]++; sum += g.score; }
      TB.bars($("#ty-bars"), [["won", "win"], ["caught", "caught"], ["out of time", "time"]].map(([l, k]) => ({ label: l, v: out[k] / 20, text: String(out[k]) })), { max: 1 });
      $("#ty-note").textContent = `${X.names[tk]}, depth ${td}: 20 games against a random drone (seeds ${base} to ${base + 19}). Mean score ${fmt(sum / 20)}.`;
    }, 30);
  });

  const redraw = () => show(game ? 1e9 : 0);
  if (window.TB && TB.onTheme) TB.onTheme(redraw);
  addEventListener("resize", redraw);
  show(0);
})();
