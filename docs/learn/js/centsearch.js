/* centsearch.js - looking ahead with the model, and pruning it. window.CSEARCH (no DOM; loads in Node too).

   1. A two-player game on the model's own choices. From a prompt, the writer (MAX) and the saboteur (MIN) take
      turns adding one character, each picking among the model's b most likely next characters. A finished line of
      d characters scores its log-probability under the model, ln P = sum of ln p(char | text so far): the writer
      wants a line the model believes, the saboteur one it doubts. Minimax finds the value of the game; alpha-beta
      finds the same value while skipping branches that cannot change it (Knuth and Moore, 1975, "An analysis of
      alpha-beta pruning", Artificial Intelligence 6(4): 293-326; Russell and Norvig, AIMA 4th ed., ch. 5).
      Every search returns its events in order (enter, leaf, update, cut, done) so a page can replay it.
   2. Weight pruning: zero the smallest weights of the layer matrices, by one threshold for all of them (global) or
      one per matrix, with random pruning of the same count as the control (Han, Pool, Tran and Dally, 2015,
      "Learning both weights and connections for efficient neural networks", NeurIPS). */
(function (root) {
  "use strict";
  const topk = (p, k) => Array.from(p, (v, i) => [v, i]).sort((a, b) => b[0] - a[0] || a[1] - b[1]).slice(0, k);

  // Knuth and Moore's best case: with perfect move order alpha-beta scores b^ceil(d/2) + b^floor(d/2) - 1 leaves
  const bestCase = (b, d) => Math.pow(b, Math.ceil(d / 2)) + Math.pow(b, Math.floor(d / 2)) - 1;

  /* The game tree. next(ids) returns the model's next-character probabilities after ids. Children are stored in the
     model's order (most likely first, ties by character number). Leaves sit at depth d; every node keeps its path
     score, so a search to a shallower depth k can stop at depth k and use the same numbers. onNode(count) reports
     progress (one call per model forward). */
  function build(next, ids, b, d, onNode) {
    let id = 0, forwards = 0;
    const nodes = [];
    function grow(ids, depth, ch, lp, path, parent) {
      const n = { id: id++, depth, ch, lp, path, max: depth % 2 === 0, parent, kids: [] };
      nodes.push(n);
      if (depth === d) return n;
      const p = next(ids); forwards++; if (onNode) onNode(forwards);
      n.kids = topk(p, b).map(([q, i]) => grow(ids.concat(i), depth + 1, i, Math.log(q), path + Math.log(q), n.id));
      return n;
    }
    const rootNode = grow(ids.slice(), 0, -1, 0, 0, -1);
    return { root: rootNode, nodes, b, d, forwards };
  }

  const isLeaf = (n, d) => n.depth === d || !n.kids.length;
  const leavesUnder = (n, d) => (isLeaf(n, d) ? 1 : n.kids.reduce((a, k) => a + leavesUnder(k, d), 0));
  const nodesUnder = (n, d) => 1 + (isLeaf(n, d) ? 0 : n.kids.reduce((a, k) => a + nodesUnder(k, d), 0));

  // exact minimax value of every node (to depth d), used by the "perfect" order and by the checks
  function values(tree, d = tree.d) {
    const v = new Float64Array(tree.nodes.length);
    (function rec(n) { if (isLeaf(n, d)) return (v[n.id] = n.path); let best = n.max ? -Infinity : Infinity;
      for (const k of n.kids) { const x = rec(k); best = n.max ? Math.max(best, x) : Math.min(best, x); } return (v[n.id] = best); })(tree.root);
    return v;
  }

  /* Move orders. model: most likely first for both players. guess: each player tries its own quick guess first
     (the writer the likeliest character, the saboteur the least likely of its b). worst: the reverse of guess.
     alpha: dictionary order of the characters. perfect: by the true minimax value (an oracle: the best case). */
  const ORDERS = ["guess", "model", "alpha", "worst", "perfect"];
  function orderer(how, tree, d) {
    const vals = how === "perfect" ? values(tree, d) : null;
    return n => {
      const ks = n.kids.slice();
      if (how === "guess") return n.max ? ks : ks.reverse();
      if (how === "worst") return n.max ? ks.reverse() : ks;
      if (how === "alpha") return ks.sort((a, b) => a.ch - b.ch);
      if (how === "perfect") return ks.sort((a, b) => (n.max ? vals[b.id] - vals[a.id] : vals[a.id] - vals[b.id]) || 0);
      return ks;                                                          // model order
    };
  }

  /* One search. kind "minimax", "alphabeta" or "expectimax" (the writer still maximises; at the other player's turns the
     model draws the next character from its b likeliest, renormalised, i.e. top-k sampling with k = b, and the node is
     worth the probability-weighted average of its children; Michie, 1966; AIMA 5.5). Expectimax cannot cut a branch:
     any unseen child could still move the average. o.order (alpha-beta only); o.order (default "model"); o.depth (default the tree's). Returns the
     root value, the best line (principal variation: the moves both players would really make), counts and events. */
  function search(tree, kind = "alphabeta", o = {}) {
    const d = o.depth || tree.d, ex = kind === "expectimax", ord = ex ? (n => n.kids) : orderer(o.order || "model", tree, d), ab = kind === "alphabeta";
    const events = [], best = new Map();
    let visited = 0, leaves = 0, cuts = 0, pruned = 0, prunedNodes = 0, calls = 0;
    function rec(n, a, b) {
      visited++; events.push({ t: "enter", id: n.id, a, b });
      if (isLeaf(n, d)) { leaves++; events.push({ t: "leaf", id: n.id, v: n.path }); return n.path; }
      calls++;                                                            // this node needs the model's next-character spread
      if (ex && !n.max) {                                                 // a chance node: the model draws the character itself
        const ks = n.kids; let z = 0, v = 0; for (const k of ks) z += Math.exp(k.lp);
        best.set(n.id, ks[0].id);                                         // the likeliest draw, for the line shown
        for (const k of ks) { const x = rec(k, a, b); v += Math.exp(k.lp) / z * x; events.push({ t: "up", id: n.id, v, kid: k.id, partial: k !== ks[ks.length - 1] }); }
        events.push({ t: "done", id: n.id, v }); return v;
      }
      const ks = ord(n); let v = n.max ? -Infinity : Infinity;
      for (let i = 0; i < ks.length; i++) {
        const x = rec(ks[i], a, b);
        if (n.max ? x > v : x < v) { v = x; best.set(n.id, ks[i].id); }
        if (ab) { if (n.max) a = Math.max(a, v); else b = Math.min(b, v); }
        events.push({ t: "up", id: n.id, v, a, b, kid: ks[i].id });
        if (ab && (n.max ? v >= b : v <= a) && i < ks.length - 1) {
          const skip = ks.slice(i + 1); cuts++;
          skip.forEach(k => { pruned += leavesUnder(k, d); prunedNodes += nodesUnder(k, d); });
          events.push({ t: "cut", id: n.id, skip: skip.map(k => k.id), a, b });
          break;
        }
      }
      events.push({ t: "done", id: n.id, v });
      return v;
    }
    const value = rec(tree.root, -Infinity, Infinity);
    const pv = []; let at = tree.root.id;
    while (best.has(at)) { at = best.get(at); pv.push(at); }
    return { kind, order: o.order || "model", depth: d, value, pv, visited, leaves, cuts, pruned, prunedNodes, calls, events,
      total: { leaves: leavesUnder(tree.root, d), nodes: nodesUnder(tree.root, d) }, best: bestCase(tree.b, d) };
  }

  // the tree without the model: ids, characters, scores and links only (for the page record and the Python check)
  function plain(tree) { return { b: tree.b, d: tree.d, nodes: tree.nodes.map(n => ({ id: n.id, depth: n.depth, ch: n.ch, lp: n.lp, path: n.path, kids: n.kids.map(k => k.id) })) }; }
  function revive(p) {
    const nodes = p.nodes.map(n => ({ id: n.id, depth: n.depth, ch: n.ch, lp: n.lp, path: n.path, max: n.depth % 2 === 0, kids: [] }));
    nodes.forEach(n => (n.parent = -1));
    p.nodes.forEach(n => { nodes[n.id].kids = n.kids.map(k => nodes[k]); n.kids.forEach(k => (nodes[k].parent = n.id)); });
    return { root: nodes[0], nodes, b: p.b, d: p.d, forwards: p.nodes.filter(n => n.kids.length).length };
  }

  // ------------------------------------------------------------------------------------------------ weight pruning
  const PRUNABLE = /^L\d+\.(att\.in|mix\.out|gdn\.in|ffn\.W[123]|e(\d+|s)\.W[123])$/;
  function rng(seed) { let a = seed >>> 0; return () => { a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }
  /* Zero a share frac of the layer matrices' weights in model m (changed in place; pass a clone). how: "global" (one
     magnitude threshold over all of them), "matrix" (the same share of each matrix) or "random" (the same count as
     global, picked at random: the control). Returns the counts. */
  function prune(m, frac, how = "global", seed = 1) {
    const ps = m.named.filter(p => PRUNABLE.test(p.name));
    const total = ps.reduce((a, p) => a + p.data.length, 0);
    let zeroed = 0;
    if (frac <= 0) return { total, zeroed, matrices: ps.length };
    if (how === "matrix") {
      for (const p of ps) { const w = p.data, k = Math.round(frac * w.length); if (!k) continue;
        const idx = Array.from(w, (v, i) => i).sort((a, b) => Math.abs(w[a]) - Math.abs(w[b]) || a - b);
        for (let i = 0; i < k; i++) w[idx[i]] = 0; zeroed += k; }
    } else {
      const k = Math.round(frac * total), all = [];
      ps.forEach((p, pi) => { for (let i = 0; i < p.data.length; i++) all.push(pi * 1e7 + i); });
      const val = c => ps[Math.floor(c / 1e7)].data[c % 1e7];
      if (how === "random") { const r = rng(seed); for (let i = all.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); const t = all[i]; all[i] = all[j]; all[j] = t; } }
      else all.sort((a, b) => Math.abs(val(a)) - Math.abs(val(b)) || a - b);
      for (let i = 0; i < k; i++) ps[Math.floor(all[i] / 1e7)].data[all[i] % 1e7] = 0;
      zeroed = k;
    }
    return { total, zeroed, matrices: ps.length };
  }

  root.CSEARCH = { build, search, values, bestCase, ORDERS, plain, revive, prune, PRUNABLE, topk, leavesUnder };
})(typeof window !== "undefined" ? window : globalThis);
