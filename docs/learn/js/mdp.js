/* Track F, lessons 3 and 4 (window.MDP): the browser twin of transparent_transformer/classic_mdp.py. A robot on a
   slippery floor: value iteration when it knows the floor, Q-learning when it does not, and Q-learning with features
   and weights. tests/test_classic_mdp.py checks that both give the same numbers, draw for draw.
   Cells are keys r * 100 + c. A learner steps one move at a time, so a page can animate it; run() plays whole
   episodes with the same draws. */
(function (root) {
  "use strict";
  const BRIDGE = [
    "###########",
    "#.........#",
    "#.#.#.#.#.#",
    "#S.......C#",
    "#PPPPPPPPP#",
    "###########",
  ];
  const HALL = [
    "##############",
    "#S....#......#",
    "#.##..#.##.#.#",
    "#.#P......P#.#",
    "#.#.####.#.#.#",
    "#...P..#.#...#",
    "###.##.#.#P#.#",
    "#......P....C#",
    "##############",
  ];
  const ACTIONS = ["north", "east", "south", "west"];
  const STEP = { north: [-1, 0], east: [0, 1], south: [1, 0], west: [0, -1] };
  const SIDES = { north: ["west", "east"], east: ["north", "south"], south: ["east", "west"], west: ["south", "north"] };
  const REWARD = { C: 10, P: -10 };
  const FEATURES = ["bias", "distance", "pits near", "charger"];
  const key = (r, c) => r * 100 + c, rc = k => [Math.floor(k / 100), k % 100];
  const at = (w, k) => w[Math.floor(k / 100)][k % 100];

  function find(w, ch) { for (let r = 0; r < w.length; r++) { const c = w[r].indexOf(ch); if (c >= 0) return key(r, c); } throw new Error(ch); }
  function states(w) { const out = []; w.forEach((row, r) => [...row].forEach((ch, c) => { if (ch !== "#") out.push(key(r, c)); })); return out; }
  const terminal = (w, k) => at(w, k) in REWARD;
  function move(w, k, a) { const [dr, dc] = STEP[a], t = k + dr * 100 + dc; return at(w, t) === "#" ? k : t; }
  function outcomes(w, k, a, noise) { const [l, r] = SIDES[a]; return [[1 - noise, move(w, k, a)], [noise / 2, move(w, k, l)], [noise / 2, move(w, k, r)]]; }
  const reward = (w, t, living) => living + (REWARD[at(w, t)] || 0);
  function qFrom(w, V, k, a, noise, gamma, living) { let q = 0; for (const [p, t] of outcomes(w, k, a, noise)) q += p * (reward(w, t, living) + gamma * V.get(t)); return q; }
  function greedy(qs) { let b = 0; for (let i = 1; i < qs.length; i++) if (qs[i] > qs[b]) b = i; return b; }

  function valueIteration(w, o = {}) {
    const noise = o.noise ?? 0.2, gamma = o.gamma ?? 0.9, living = o.living ?? -0.1, tol = o.tol ?? 1e-6, cap = o.cap ?? 500;
    const S = states(w).filter(k => !terminal(w, k));
    let V = new Map(states(w).map(k => [k, 0]));
    const sweeps = [new Map(V)], deltas = [];
    for (let i = 0; i < cap; i++) {
      const W = new Map(V); let d = 0;
      for (const k of S) { let m = -Infinity; for (const a of ACTIONS) m = Math.max(m, qFrom(w, V, k, a, noise, gamma, living)); W.set(k, m); d = Math.max(d, Math.abs(m - V.get(k))); }
      V = W; sweeps.push(new Map(V)); deltas.push(d);
      if (d < tol) break;
    }
    const qs = k => ACTIONS.map(a => qFrom(w, V, k, a, noise, gamma, living));
    const policy = new Map(S.map(k => [k, ACTIONS[greedy(qs(k))]]));
    return { V, sweeps, deltas, policy, qs };
  }

  function rng(seed) { let a = seed >>> 0; return () => { a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }
  function slide(w, k, a, noise, u) { const [l, r] = SIDES[a]; if (u < 1 - noise) return move(w, k, a); return u < 1 - noise / 2 ? move(w, k, l) : move(w, k, r); }

  function chargerDistance(w) {
    const g = find(w, "C"), D = new Map([[g, 0]]), q = [g];
    for (let h = 0; h < q.length; h++) { const k = q[h]; for (const a of ACTIONS) { const t = move(w, k, a); if (!D.has(t) && at(w, t) !== "P") { D.set(t, D.get(k) + 1); q.push(t); } } }
    return D;
  }
  function features(w, D, k, a, noise) {
    const t = move(w, k, a); let near = 0, ch = 0;
    for (const u of [t, ...ACTIONS.map(b => move(w, t, b))]) if (at(w, u) === "P") near = 1;
    for (const [p, u] of outcomes(w, k, a, noise)) if (at(w, u) === "C") ch += p;
    return [1, (D.has(t) ? D.get(t) : 30) / 10, near, ch];
  }
  function dot(wt, f) { let q = 0; for (let i = 0; i < wt.length; i++) q += wt[i] * f[i]; return q; }

  // one learner, tabular ("table") or with features ("features"); step() makes one move and one update
  function learner(w, o = {}) {
    const kind = o.kind || "table", alpha = o.alpha ?? (kind === "table" ? 0.5 : 0.1), epsilon = o.epsilon ?? 0.2;
    const gamma = o.gamma ?? 0.9, noise = o.noise ?? 0.2, living = o.living ?? -0.1, cap = o.cap ?? 100;
    const r = rng(o.seed ?? 1), start = find(w, "S"), D = chargerDistance(w);
    const Q = new Map(states(w).map(k => [k, [0, 0, 0, 0]])), wt = FEATURES.map(() => 0);
    const L = { kind, Q, w: wt, D, log: [], trace: [wt.slice()], s: start, ret: 0, n: 0, episode: 0, last: null };
    const qs = k => (kind === "table" ? Q.get(k) : ACTIONS.map(a => dot(wt, features(w, D, k, a, noise))));
    L.qs = qs;
    L.step = () => {
      const s = L.s, fs = kind === "table" ? null : ACTIONS.map(a => features(w, D, s, a, noise));
      const explore = r() < epsilon;
      const i = explore ? Math.floor(r() * 4) : greedy(kind === "table" ? Q.get(s) : fs.map(f => dot(wt, f)));
      const t = slide(w, s, ACTIONS[i], noise, r()), rw = reward(w, t, living);
      let nxt = 0;
      if (!terminal(w, t)) { const q = qs(t); nxt = q[0]; for (let j = 1; j < 4; j++) nxt = Math.max(nxt, q[j]); }
      let delta;
      if (kind === "table") { const row = Q.get(s); delta = rw + gamma * nxt - row[i]; row[i] += alpha * (rw + gamma * nxt - row[i]); }
      else { delta = rw + gamma * nxt - dot(wt, fs[i]); for (let j = 0; j < wt.length; j++) wt[j] = wt[j] + alpha * delta * fs[i][j]; }
      L.s = t; L.ret += rw; L.n += 1;
      L.last = { from: s, to: t, action: ACTIONS[i], explore, slid: t !== move(w, s, ACTIONS[i]), reward: rw, delta, f: fs ? fs[i] : null };
      if (terminal(w, t) || L.n >= cap) {
        L.log.push({ ret: L.ret, steps: L.n, end: terminal(w, t) ? at(w, t) : "time" });
        if (kind !== "table") L.trace.push(wt.slice());
        L.s = start; L.ret = 0; L.n = 0; L.episode += 1; L.last.ended = true;
      }
      return L.last;
    };
    L.run = episodes => { const e = L.episode + episodes; while (L.episode < e) L.step(); return L; };
    L.policy = k => ACTIONS[greedy(qs(k))];
    return L;
  }

  function runPolicy(w, choose, o = {}) {
    const episodes = o.episodes ?? 1000, noise = o.noise ?? 0.2, living = o.living ?? -0.1, cap = o.cap ?? 100;
    const r = rng(o.seed ?? 7), start = find(w, "S"), out = { C: 0, P: 0, time: 0 }; let total = 0;
    for (let e = 0; e < episodes; e++) {
      let s = start, n = 0, ret = 0;
      while (!terminal(w, s) && n < cap) { const t = slide(w, s, choose(s), noise, r()); ret += reward(w, t, living); s = t; n += 1; }
      out[terminal(w, s) ? at(w, s) : "time"] += 1; total += ret;
    }
    out.mean = total / episodes; return out;
  }

  root.MDP = { BRIDGE, HALL, ACTIONS, STEP, FEATURES, key, rc, at, find, states, terminal, move, outcomes, reward, valueIteration, greedy, rng, slide, chargerDistance, features, dot, learner, runPolicy };
})(typeof window !== "undefined" ? window : globalThis);
