/* Track F, lesson 5 (window.TRACK): the browser twin of transparent_transformer/classic_track.py. A drone hides in a
   yard; the robot patrols the edge and hears a noisy distance. The forward algorithm keeps an exact belief over every
   cell; a particle filter keeps a cloud of guesses. tests/test_classic_track.py checks that both give the same
   numbers, draw for draw. Cells are keys r * 100 + c; beliefs are Maps in reading order. */
(function (root) {
  "use strict";
  const YARD = [
    "#############",
    "#...........#",
    "#.##.###.##.#",
    "#.#.......#.#",
    "#...#.#.#...#",
    "#.#.......#.#",
    "#.##.###.##.#",
    "#...........#",
    "#############",
  ];
  const NOISE = [[-2, 0.1], [-1, 0.2], [0, 0.4], [1, 0.2], [2, 0.1]];
  const STEP = [[-1, 0], [0, 1], [1, 0], [0, -1]];
  const key = (r, c) => r * 100 + c, rc = k => [Math.floor(k / 100), k % 100];
  const at = (y, k) => y[Math.floor(k / 100)][k % 100];
  function rng(seed) { let a = seed >>> 0; return () => { a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }

  function cells(y) { const out = []; y.forEach((row, r) => [...row].forEach((ch, c) => { if (ch !== "#") out.push(key(r, c)); })); return out; }
  function patrol(y) {
    const h = y.length - 2, w = y[0].length - 2, out = [];
    for (let c = 1; c <= w; c++) out.push(key(1, c));
    for (let r = 2; r <= h; r++) out.push(key(r, w));
    for (let c = w - 1; c > 0; c--) out.push(key(h, c));
    for (let r = h - 1; r > 1; r--) out.push(key(r, 1));
    return out;
  }
  function options(y, x) { const out = [x]; for (const [dr, dc] of STEP) { const t = x + dr * 100 + dc; if (at(y, t) !== "#") out.push(t); } return out; }
  const distance = (a, b) => { const [r1, c1] = rc(a), [r2, c2] = rc(b); return Math.abs(r1 - r2) + Math.abs(c1 - c2); };
  function likelihood(e, d) { let p = 0; for (const [o, q] of NOISE) if (Math.max(0, d + o) === e) p += q; return p; }
  function read(d, u) { let acc = 0; for (const [o, q] of NOISE) { acc += q; if (u < acc) return Math.max(0, d + o); } return Math.max(0, d + NOISE[NOISE.length - 1][0]); }

  function simulate(y, steps = 30, seed = 1) {
    const r = rng(seed), C = cells(y), P = patrol(y), out = [];
    let x = C[Math.floor(r() * C.length)];
    for (let t = 0; t < steps; t++) {
      const opts = options(y, x); x = opts[Math.floor(r() * opts.length)];
      const me = P[t % P.length];
      out.push({ drone: x, robot: me, reading: read(distance(x, me), r()) });
    }
    return out;
  }
  function normalise(B, C) { let z = 0; for (const x of C) z += B.get(x); const out = new Map(); for (const x of C) out.set(x, z === 0 ? 1 / C.length : B.get(x) / z); return out; }
  function predict(y, B, C) {
    const out = new Map(C.map(x => [x, 0]));
    for (const x of C) { const opts = options(y, x), p = B.get(x) / opts.length; for (const t of opts) out.set(t, out.get(t) + p); }
    return out;
  }
  const observe = (B, C, robot, e) => normalise(new Map(C.map(x => [x, B.get(x) * likelihood(e, distance(x, robot))])), C);
  function forward(y, run) {
    const C = cells(y); let B = new Map(C.map(x => [x, 1 / C.length])); const out = [];
    for (const s of run) { B = observe(predict(y, B, C), C, s.robot, s.reading); out.push(B); }
    return out;
  }
  function sensorOnly(y, run) { const C = cells(y); return run.map(s => observe(new Map(C.map(x => [x, 1])), C, s.robot, s.reading)); }

  // a particle filter that steps one reading at a time, so a page can animate it; run() gives the same as particles()
  function filter(y, n = 200, seed = 101) {
    const r = rng(seed), C = cells(y);
    let ps = Array.from({ length: n }, () => C[Math.floor(r() * C.length)]);
    return {
      get ps() { return ps; },
      step(s) {
        const moved = ps.map(x => { const opts = options(y, x); return opts[Math.floor(r() * opts.length)]; });
        const w = moved.map(x => likelihood(s.reading, distance(x, s.robot)));
        let z = 0; for (const v of w) z += v;
        if (z === 0) ps = Array.from({ length: n }, () => C[Math.floor(r() * C.length)]);
        else {
          const u = r() / n; let acc = w[0] / z, j = 0; ps = [];
          for (let i = 0; i < n; i++) { const p = u + i / n; while (p > acc && j < n - 1) { j++; acc += w[j] / z; } ps.push(moved[j]); }
        }
        return { moved, w, after: ps };
      },
    };
  }
  function particles(y, run, n = 200, seed = 101) { const f = filter(y, n, seed); return run.map(s => f.step(s)); }
  function counts(ps, C) { const B = new Map(C.map(x => [x, 0])); for (const x of ps) B.set(x, B.get(x) + 1 / ps.length); return B; }
  function guess(B, C) { let b = C[0]; for (const x of C) if (B.get(x) > B.get(b)) b = x; return b; }
  function gap(A, B, C) { let t = 0; for (const x of C) t += Math.abs(A.get(x) - B.get(x)); return t / 2; }

  function score(y, runs = 200, steps = 30, sizes = [10, 50, 200, 1000]) {
    const C = cells(y), total = runs * steps;
    const out = { exact: 0, sensor: 0, hits: 0, sensorHits: 0, particles: {}, byStep: { exact: Array(steps).fill(0), sensor: Array(steps).fill(0) } };
    for (const n of sizes) out.particles[n] = { err: 0, gap: 0 };
    for (let seed = 1; seed <= runs; seed++) {
      const run = simulate(y, steps, seed), F = forward(y, run), S = sensorOnly(y, run);
      run.forEach((s, t) => {
        const g = guess(F[t], C), h = guess(S[t], C);
        out.exact += distance(g, s.drone) / total; out.sensor += distance(h, s.drone) / total;
        out.hits += g === s.drone ? 1 : 0; out.sensorHits += h === s.drone ? 1 : 0;
        out.byStep.exact[t] += distance(g, s.drone) / runs; out.byStep.sensor[t] += distance(h, s.drone) / runs;
      });
      for (const n of sizes) {
        const P = particles(y, run, n, 100 + seed);
        run.forEach((s, t) => { const B = counts(P[t].after, C); out.particles[n].err += distance(guess(B, C), s.drone) / total; out.particles[n].gap += gap(B, F[t], C) / total; });
      }
    }
    return out;
  }

  const api = { YARD, NOISE, key, rc, at, rng, cells, patrol, options, distance, likelihood, read, simulate, normalise, predict, observe, forward, sensorOnly, filter, particles, counts, guess, gap, score };
  (typeof window !== "undefined" ? window : root).TRACK = api;
})(typeof globalThis !== "undefined" ? globalThis : this);
