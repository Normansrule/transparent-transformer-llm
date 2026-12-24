/* Add against overwrite (window.DELTA_TOY): write pairs of random unit vectors (a key, a value) into one 16 x 16
   memory S, two ways, then ask each key for its value.
     adds (linear attention)    S <- S + v k^T
     overwrites (delta rule)    S <- S + (v - S k) k^T        (write strength beta = 1, no fading)
   An answer S k counts as right when, of all the values written, the right one is the closest (largest dot product).
   pool = 0: every key is new. pool = m: keys are drawn from m keys, so a key's value changes; ask for the latest. */
(function (root) {
  "use strict";
  function rng(seed) {                                  // mulberry32, as in grad.js
    let a = seed >>> 0;
    const next = () => { a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
    next.normal = () => { let u = 0; while (u === 0) u = next(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * next()); };
    next.int = n => Math.floor(next() * n);
    return next;
  }
  const D = 16;
  function write(S, k, v, delta) {
    for (let i = 0; i < D; i++) {
      let p = 0; if (delta) for (let j = 0; j < D; j++) p += S[i * D + j] * k[j];
      for (let j = 0; j < D; j++) S[i * D + j] += (v[i] - p) * k[j];
    }
  }
  function read(S, k) { const o = new Float64Array(D); for (let i = 0; i < D; i++) for (let j = 0; j < D; j++) o[i] += S[i * D + j] * k[j]; return o; }
  // one run: n writes; returns the share of asked keys answered right, for adding and for the delta rule
  function once(n, pool, r) {
    const unit = () => { const v = Array.from({ length: D }, () => r.normal()), s = Math.hypot(...v); return v.map(x => x / s); };
    const keys = pool ? Array.from({ length: pool }, unit) : null, K = [], Vs = [], last = new Map();
    for (let t = 0; t < n; t++) { const i = pool ? r.int(pool) : t, k = pool ? keys[i] : unit(); K.push(k); Vs.push(unit()); last.set(i, t); }
    const add = new Float64Array(D * D), del = new Float64Array(D * D);
    for (let t = 0; t < n; t++) { write(add, K[t], Vs[t], false); write(del, K[t], Vs[t], true); }
    const score = S => {
      let ok = 0;
      for (const t of last.values()) {
        const o = read(S, K[t]); let best = 0, bv = -Infinity;
        Vs.forEach((v, u) => { let c = 0; for (let i = 0; i < D; i++) c += v[i] * o[i]; if (c > bv) { bv = c; best = u; } });
        ok += best === t;
      }
      return ok / last.size;
    };
    return [score(add), score(del)];
  }
  function race(n, pool, trials, seed) {
    const r = rng(seed); let a = 0, d = 0;
    for (let k = 0; k < trials; k++) { const [x, y] = once(n, pool, r); a += x; d += y; }
    return { add: a / trials, delta: d / trials };
  }
  // exact toy: key (1, 0) written with value (3, 1), then the same key with (5, 2)
  function twice() {
    const S1 = [[0, 0], [0, 0]], S2 = [[0, 0], [0, 0]], k = [1, 0], vs = [[3, 1], [5, 2]];
    for (const v of vs) for (const [S, delta] of [[S1, false], [S2, true]]) for (let i = 0; i < 2; i++) {
      const p = delta ? S[i][0] * k[0] + S[i][1] * k[1] : 0;
      for (let j = 0; j < 2; j++) S[i][j] += (v[i] - p) * k[j];
    }
    return { add: [S1[0][0], S1[1][0]], delta: [S2[0][0], S2[1][0]] };
  }
  root.DELTA_TOY = { D, race, once, twice };
})(typeof window !== "undefined" ? window : globalThis);
