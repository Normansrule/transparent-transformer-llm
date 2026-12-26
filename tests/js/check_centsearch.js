// Grow the "Look ahead" game tree with the shipped Centurion-20 and search it every way (web/public/js/centsearch.js);
// print the tree and the results as JSON for tests/test_centurion_search.py, which searches the same tree in Python.
// Also prunes a copy of the twin and reports the counts.
const fs = require("fs"), path = require("path"), ROOT = path.join(__dirname, "..", "..");
const C = require(path.join(ROOT, "tools/cent_load.js"))();
const w = {}; new Function("window", "globalThis", fs.readFileSync(path.join(ROOT, "web/public/js/centsearch.js"), "utf8"))(w, w);
const S = w.CSEARCH, src = fs.readFileSync(path.join(ROOT, "docs/centurion_record.js"), "utf8"), R = JSON.parse(src.slice(src.indexOf("{"), src.lastIndexOf("}") + 1));
const D = C.data(fs.readFileSync(path.join(ROOT, "data/pretrain.txt"), "utf8")), m = C.unpack(R.weights.full_0), V = m.cfg.V;
const next = ids => { const x = Int32Array.from(ids.slice(-m.cfg.T)), lg = m.forward(x, 1, x.length, {}).logits.data, o = (x.length - 1) * V;
  let mx = -Infinity; for (let v = 0; v < V; v++) mx = Math.max(mx, lg[o + v]); const p = new Float64Array(V); let z = 0; for (let v = 0; v < V; v++) { p[v] = Math.exp(lg[o + v] - mx); z += p[v]; } for (let v = 0; v < V; v++) p[v] /= z; return p; };
const b = +(process.argv[2] || 3), d = +(process.argv[3] || 4), tree = S.build(next, Array.from(D.enc("The weather in Rome is")), b, d);
const runs = [];
for (let k = 1; k <= d; k++) {
  const mm = S.search(tree, "minimax", { depth: k }); runs.push({ kind: "minimax", order: "model", depth: k, value: mm.value, leaves: mm.leaves, visited: mm.visited, cuts: mm.cuts, pv: mm.pv });
  const ex = S.search(tree, "expectimax", { depth: k }); runs.push({ kind: "expectimax", order: "model", depth: k, value: ex.value, leaves: ex.leaves, visited: ex.visited, cuts: ex.cuts, pv: ex.pv });
  for (const o of S.ORDERS) { const r = S.search(tree, "alphabeta", { depth: k, order: o }); runs.push({ kind: "alphabeta", order: o, depth: k, value: r.value, leaves: r.leaves, visited: r.visited, cuts: r.cuts, pruned: r.pruned, pv: r.pv }); }
}
const tw = C.clone(C.unpack(R.weights.c100_0)), pr = S.prune(tw, 0.3, "global"), zeros = tw.named.filter(p => S.PRUNABLE.test(p.name)).reduce((a, p) => a + p.data.filter(v => v === 0).length, 0);
process.stdout.write(JSON.stringify({ tree: S.plain(tree), runs, chars: D.chars, prune: Object.assign(pr, { zeros }) }));
