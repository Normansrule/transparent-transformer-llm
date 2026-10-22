/* The advanced lab's computations, the same as transparent_transformer/inference.py and modern.py, so the browser
   runs exactly what Python runs (tests/js/check_advanced.js). */
(function (root) {
  "use strict";
  const argmax = a => { let b = 0; for (let i = 1; i < a.length; i++) if (a[i] > a[b]) b = i; return b; };

  // greedy speculative decoding: the draft guesses k tokens, the target checks them all in one pass
  function speculative(draft, dName, target, tName, ids, maxNew, k = 4) {
    const out = ids.slice(), rounds = []; let passes = 0, proposed = 0, accepted = 0;
    while (out.length - ids.length < maxNew) {
      const want = Math.min(k, maxNew - (out.length - ids.length));
      const guess = draft.generate(dName, out, { temperature: 0, maxNew: want }).map(s => s.id);
      const rows = target.logitsFrom(tName, out.concat(guess), out.length - 1);   // ONE pass of the target
      passes++;
      const best = rows.map(argmax);
      let ok = 0;
      while (ok < guess.length && guess[ok] === best[ok]) ok++;
      const fix = best[ok];
      proposed += guess.length; accepted += ok;
      rounds.push({ guess, accepted: ok, target: fix });
      out.push(...guess.slice(0, ok));
      if (out.length - ids.length < maxNew) out.push(fix);
    }
    return { tokens: out.slice(ids.length, ids.length + maxNew), passes, proposed, accepted, rounds };
  }

  // rotary position embedding on one pair of numbers: rotate by position x frequency
  function rotate([x1, x2], angle) { return [x1 * Math.cos(angle) - x2 * Math.sin(angle), x1 * Math.sin(angle) + x2 * Math.cos(angle)]; }
  function ropeVec(v, pos, base = 10000) {
    const h = v.length / 2, out = new Array(v.length);
    for (let i = 0; i < h; i++) { const a = pos * Math.pow(base, -2 * i / v.length), r = rotate([v[i], v[i + h]], a); out[i] = r[0]; out[i + h] = r[1]; }
    return out;
  }
  const dot = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);

  // memory for one conversation's KV cache
  const kvBytes = (layers, kvHeads, headDim, tokens, bytes = 2) => 2 * layers * kvHeads * headDim * tokens * bytes;

  const api = { speculative, rotate, ropeVec, dot, kvBytes, argmax };
  root.Advanced = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})(typeof window !== "undefined" ? window : globalThis);
