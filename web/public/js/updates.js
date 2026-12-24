/* Keys that change (window.UPDATES): the recall lists of the update race, shared by tools/update_race.js (training
   and scoring in Node) and the lesson page, so both make the same lists from the same seed.
   A list holds `writes` (key, value) tokens over `nKeys` different keys. Every key is written at least once, and a
   key written again always gets a different value. Then come `queries` tokens that hold a key alone; the right
   answer is the latest value written for that key. old[i] lists that key's earlier values, so a wrong answer can be
   told apart as stale (an older value of the same key) or other. Values are 1..V; targets are value - 1. */
(function (root) {
  "use strict";
  function updateBatch(r, B, writes, nKeys, queries, K = 64, V = 32) {
    if (nKeys > writes || nKeys > K) throw new Error(`${writes} writes over ${nKeys} keys`);
    const T = writes + queries, keys = new Int32Array(B * T), vals = new Int32Array(B * T), tgt = new Int32Array(B * T), mask = new Uint8Array(B * T), old = [];
    for (let b = 0; b < B; b++) {
      const ks = []; while (ks.length < nKeys) { const k = 1 + r.int(K); if (!ks.includes(k)) ks.push(k); }
      const order = ks.slice(); while (order.length < writes) order.push(ks[r.int(nKeys)]);
      for (let i = order.length - 1; i > 0; i--) { const j = r.int(i + 1); [order[i], order[j]] = [order[j], order[i]]; }
      const now = new Map(), past = new Map(), o = b * T;
      order.forEach((k, i) => {
        let v = 1 + r.int(V); while (now.get(k) === v) v = 1 + r.int(V);
        if (now.has(k)) past.set(k, (past.get(k) || []).concat(now.get(k)));
        now.set(k, v); keys[o + i] = k; vals[o + i] = v;
      });
      for (let q = 0; q < queries; q++) {
        const k = ks[r.int(nKeys)], at = o + writes + q;
        keys[at] = k; tgt[at] = now.get(k) - 1; mask[at] = 1; old[at] = (past.get(k) || []).map(v => v - 1);
      }
    }
    return { keys, vals, tgt, mask, old, T };
  }
  /* share of questions answered with the latest value, and with an older value of the same key */
  function score(net, r, B, writes, nKeys, queries) {
    const { keys, vals, tgt, mask, old, T } = updateBatch(r, B, writes, nKeys, queries, net.cfg.K, net.cfg.V);
    const lg = net.forward(keys, vals, B, T), V = net.cfg.V; let latest = 0, stale = 0, n = 0;
    for (let i = 0; i < B * T; i++) {
      if (!mask[i]) continue; n++; let best = 0;
      for (let v = 1; v < V; v++) if (lg.data[i * V + v] > lg.data[i * V + best]) best = v;
      if (best === tgt[i]) latest++; else if (old[i].includes(best)) stale++;
    }
    return { latest: latest / n, stale: stale / n };
  }
  root.UPDATES = { updateBatch, score };
})(typeof window !== "undefined" ? window : globalThis);
