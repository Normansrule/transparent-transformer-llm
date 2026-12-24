/* Adversarial search on a small maze game (window.GAMES), the browser twin of
   transparent_transformer/classic_games.py. A robot gathers batteries while a drone chases it; they move in turn,
   robot first. +10 a battery, -1 a robot move, +500 for the last battery, -500 when the drone reaches the robot.
   Minimax assumes the drone plays its best move, alpha-beta gets the same answer while visiting fewer states, and
   expectimax assumes the drone moves at random. Every search counts the states it visits. */
(function (root) {
  "use strict";
  const ARENA = ["#########", "#b..#..b#", "#.#...#.#", "#...R...#", "#.#.#.#.#", "#b..D..b#", "#########"];
  const MOVES = [["north", -1, 0], ["east", 0, 1], ["south", 1, 0], ["west", 0, -1]];
  const WIN = 500, LOSE = -500, BATTERY = 10, STEP = -1;
  const k = p => p[0] * 100 + p[1], same = (a, b) => a[0] === b[0] && a[1] === b[1];
  function setup(arena = ARENA) {
    const wall = new Set(), bats = []; let robot, drone;
    arena.forEach((row, r) => [...row].forEach((x, c) => { if (x === "#") wall.add(k([r, c])); if (x === "b") bats.push([r, c]); if (x === "R") robot = [r, c]; if (x === "D") drone = [r, c]; }));
    const dist = new Map();
    const bfs = a => { const out = new Map([[k(a), 0]]); let fr = [a], d = 0; while (fr.length) { d++; const nx = []; for (const p of fr) for (const [, dr, dc] of MOVES) { const q = [p[0] + dr, p[1] + dc]; if (!wall.has(k(q)) && !out.has(k(q))) { out.set(k(q), d); nx.push(q); } } fr = nx; } return out; };
    const md = (a, b) => { if (!dist.has(k(a))) dist.set(k(a), bfs(a)); const v = dist.get(k(a)).get(k(b)); return v === undefined ? 1e6 : v; };
    return { arena, wall, md, state: { robot, drone, bats, score: 0 } };
  }
  const over = s => same(s.robot, s.drone) || !s.bats.length;
  function legal(G, pos, stay) { const out = []; for (const [n, dr, dc] of MOVES) { const q = [pos[0] + dr, pos[1] + dc]; if (!G.wall.has(k(q))) out.push([n, q]); } if (stay) out.push(["stay", pos]); return out; }
  function robotMoves(G, s) {
    return legal(G, s.robot, true).map(([n, p]) => {
      const got = s.bats.some(b => same(b, p)), left = s.bats.filter(b => !same(b, p));
      return [n, { robot: p, drone: s.drone, bats: left, score: s.score + STEP + (got ? BATTERY : 0) + (left.length ? 0 : WIN) + (same(p, s.drone) ? LOSE : 0) }];
    });
  }
  const droneMoves = (G, s) => legal(G, s.drone, false).map(([n, p]) => [n, { robot: s.robot, drone: p, bats: s.bats, score: s.score + (same(p, s.robot) ? LOSE : 0) }]);
  function evaluate(G, s) {
    if (over(s)) return s.score;
    const near = Math.min(...s.bats.map(b => G.md(s.robot, b)));
    return s.score - 2 * near - (G.md(s.robot, s.drone) <= 2 ? 20 : 0);
  }
  function searcher(G, kind, depth) {
    const S = { visited: 0 };
    function value(s, d, robotTurn, alpha = -Infinity, beta = Infinity) {
      S.visited++;
      if (over(s) || (robotTurn && d === depth)) return evaluate(G, s);
      if (robotTurn) {
        let best = -Infinity;
        for (const [, t] of robotMoves(G, s)) { best = Math.max(best, value(t, d, false, alpha, beta)); if (kind === "alphabeta") { if (best > beta) return best; alpha = Math.max(alpha, best); } }
        return best;
      }
      if (kind === "expectimax") { const v = droneMoves(G, s).map(([, t]) => value(t, d + 1, true)); return v.reduce((a, b) => a + b, 0) / v.length; }
      let best = Infinity;
      for (const [, t] of droneMoves(G, s)) { best = Math.min(best, value(t, d + 1, true, alpha, beta)); if (kind === "alphabeta") { if (best < alpha) return best; beta = Math.min(beta, best); } }
      return best;
    }
    // the robot's move: the first of the best; also each move's value, for the page
    S.choose = s => {
      S.visited = 1; let best = -Infinity, pick = null, alpha = -Infinity; const values = [];
      for (const [n, t] of robotMoves(G, s)) { const v = value(t, 0, false, alpha, Infinity); values.push([n, v]); if (v > best) { best = v; pick = n; } if (kind === "alphabeta") alpha = Math.max(alpha, best); }
      return { move: pick, value: best, values, visited: S.visited };
    };
    return S;
  }
  function rng(seed) { let a = seed >>> 0; return () => { a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }
  function droneStep(G, s, policy, r) {
    const m = droneMoves(G, s);
    if (policy === "random") return m[Math.floor(r() * m.length)];
    let best = m[0]; for (const x of m) if (G.md(x[1].drone, s.robot) < G.md(best[1].drone, s.robot)) best = x; return best;
  }
  // one game; frames list every state, so a page can replay it
  function play(kind = "minimax", depth = 2, policy = "chase", seed = 0, limit = 60, arena = ARENA) {
    const G = setup(arena), r = rng(seed); let s = G.state; const frames = [{ s, who: "start" }], trail = [];
    for (let i = 0; i < limit; i++) {
      const c = searcher(G, kind, depth).choose(s);
      s = robotMoves(G, s).find(([n]) => n === c.move)[1]; trail.push(c.move); frames.push({ s, who: "robot", move: c.move, values: c.values, visited: c.visited });
      if (over(s)) break;
      const [dn, t] = droneStep(G, s, policy, r); s = t; trail.push("drone"); frames.push({ s, who: "drone", move: dn });
      if (over(s)) break;
    }
    const outcome = !s.bats.length && !same(s.robot, s.drone) ? "win" : same(s.robot, s.drone) ? "caught" : "time";
    return { outcome, score: s.score, moves: trail.filter(t => t !== "drone").length, trail, frames };
  }
  root.GAMES = { ARENA, setup, robotMoves, droneMoves, evaluate, searcher, play, rng, over };
})(typeof window !== "undefined" ? window : globalThis);
