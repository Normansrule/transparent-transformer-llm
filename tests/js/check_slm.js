// Runs web/public/js/slm.js on the shipped tiny models and prints what tests/test_tiny_lm.py compares with Python.
const fs = require("fs"), path = require("path"), root = path.resolve(__dirname, "../..");
const w = { atob: s => Buffer.from(s, "base64").toString("binary") };
new Function("window", fs.readFileSync(root + "/web/public/data/slm_models.js", "utf8"))(w);
new Function("window", "atob", fs.readFileSync(root + "/web/public/js/slm.js", "utf8"))(w, w.atob);
const S = w.SLM, out = {};
for (const kind of ["char", "byte", "bpe"]) {
  const M = S.load(kind), lines = M.lines, ids = lines.map(l => M.tok.encode(l));
  const o = { ids, round: lines.map((l, i) => M.tok.decode(ids[i]) === l), pieces: ids[6].map(i => M.tok.pieces[i]) };
  for (const name of ["untrained", "trained"]) {
    const P = M[name], ex = ids[1], C = S.forward(P, ex.slice(0, -1), M.cfg), G = S.backward(P, C, ex.slice(1), M.cfg);
    const grads = {}; for (const k in P) grads[k] = G[k];
    o[name] = { loss: S.loss(C, ex.slice(1)), logp: C.logp, x_mid1: C.blocks[1].x_mid, att0: C.blocks[0].att[1], grads,
      d_pre0: G.blocks[0].pre, d_scores1: G.blocks[1].scores[0], dx0: G.dx0 };
  }
  o.answers = lines.map(l => { const q = l.split("?")[0] + "?", g = S.generate(M.trained, M.tok, q, M.cfg); return M.tok.decode(g.ids.slice(g.start)); });
  out[kind] = o;
}
process.stdout.write(JSON.stringify(out));
