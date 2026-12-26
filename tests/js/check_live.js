/* v84: training the twin live. The whole-text loss of traceGrad (a list of [position, target] rows) is the mean
   cross-entropy of those rows; its slopes match finite differences; kept steps lower the text loss; putting the saved
   weights back restores the model bit for bit. tests/test_units.py reads the output. */
const fs = require("fs"), path = require("path"), ROOT = path.resolve(__dirname, "../..");
const C = require(path.join(ROOT, "tools/cent_load.js"))(), w = {};
new Function("window", fs.readFileSync(path.join(ROOT, "docs/centurion_record.js"), "utf8"))(w);
const REC = w.CENT_RECORD, m = C.unpack(REC.weights.c100_0), D = C.data(fs.readFileSync(path.join(ROOT, "data/pretrain.txt"), "utf8"));
const ids = Array.from(D.enc(REC.question)), V = m.cfg.V, rows = ids.slice(0, -1).map((v, i) => [i, ids[i + 1]]);
const textLoss = () => { const o = m.trace(ids), L = o.logits.data; let s = 0; for (const [t, y] of rows) { let mx = -Infinity; for (let v = 0; v < V; v++) mx = Math.max(mx, L[t * V + v]); let z = 0; for (let v = 0; v < V; v++) z += Math.exp(L[t * V + v] - mx); s -= L[t * V + y] - mx - Math.log(z); } return s / rows.length; };
const orig = m.named.map(q => Float32Array.from(q.data));
const g = m.traceGrad(ids, rows, null), mean = textLoss();
// finite differences on a few weights of three matrices (central, closest of three step sizes)
const fd = [];
for (const name of ["head", "L100.ffn.out", "L50.att.out"]) { const q = m.named.find(p => p.name === name) || m.named.find(p => p.name.startsWith(name.split(".")[0])); if (!q) continue;
  const gq = g.pgrad.get(q); let i = 0, best = -1; for (let k = 0; k < gq.length; k++) if (Math.abs(gq[k]) > best) { best = Math.abs(gq[k]); i = k; }
  let rel = Infinity; for (const h of [1e-2, 3e-3, 1e-3]) { const x0 = q.data[i]; q.data[i] = x0 + h; const lp = textLoss(); q.data[i] = x0 - h; const lm = textLoss(); q.data[i] = x0; rel = Math.min(rel, Math.abs((lp - lm) / (2 * h) - gq[i]) / Math.abs(gq[i])); }
  fd.push({ name: q.name, g: gq[i], rel }); }
const steps = [{ n: 0, text: mean }];
for (let k = 1; k <= 3; k++) { const gg = m.traceGrad(ids, rows, null); m.named.forEach(q => { const a = gg.pgrad.get(q); for (let i = 0; i < q.size; i++) q.data[i] -= 0.1 * a[i]; }); steps.push({ n: k, text: textLoss(), gloss: gg.loss }); }
m.named.forEach((q, i) => q.data.set(orig[i]));
const same = m.named.every((q, i) => q.data.every((v, k) => Object.is(v, orig[i][k])));
console.log(JSON.stringify({ gloss: g.loss, mean, fd, steps, restored: same, back: textLoss() }));
