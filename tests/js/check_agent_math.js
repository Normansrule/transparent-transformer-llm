// Node twin check for tests/test_agent_math.py: reruns every recorded number of artifacts/agent_math.json with
// web/public/js/agentmath.js and prints the largest gaps as JSON.
const fs = require("fs"), path = require("path"), ROOT = path.join(__dirname, "..", "..");
const w = {}; new Function("window", fs.readFileSync(path.join(ROOT, "web/public/js/agentmath.js"), "utf-8"))(w);
const M = w.AGENTMATH, R = JSON.parse(fs.readFileSync(path.join(ROOT, "artifacts/agent_math.json"), "utf-8"));
const full = process.argv.includes("--full");
let gap = 0; const flags = { mismatch: [] };
const cmp = (a, b) => { if (Array.isArray(a)) a.forEach((v, i) => cmp(v, b[i])); else gap = Math.max(gap, Math.abs(a - b)); };
const T = M.tasks(); let labels = 0;
for (const k in T) { if (JSON.stringify(T[k].y) !== JSON.stringify(R.tasks[k].y)) labels++; cmp(T[k].x, R.tasks[k].x); }
// the walk
const Wk = R.walk, X = T.xor.x, Y = T.xor.y, P0 = M.init(Wk.seed), F = M.forward(P0, X, Wk.acts), B = M.backward(P0, F, Y, Wk.acts);
cmp(P0.map(p => p.W), Wk.init.map(p => p.W)); cmp(F.Z, Wk.Z); cmp(F.A, Wk.A); cmp(B.D, Wk.D); cmp(B.E, Wk.E); cmp(B.g.map(q => q.W), Wk.g.map(q => q.W)); cmp(B.g.map(q => q.b), Wk.g.map(q => q.b));
const walkGap = gap; gap = 0;
const fd = M.finiteDiff(P0, X, Y, Wk.acts);
const tr = M.train(T.xor, Wk.acts, Wk.seed); cmp(tr.curve, Wk.curve); const trainGap = gap; gap = 0;
// the comparison: every task, activation and seed
let cmpGap = 0, seen = 0;
for (const k in R.compare) for (const a in R.compare[k]) for (let s = 0; s < R.seeds; s++) {
  if (!full && s > 1) continue;
  const r = M.train(T[k], [a, a, a], s + 1), rec = R.compare[k][a];
  cmpGap = Math.max(cmpGap, Math.abs(r.loss - rec.loss[s]) / Math.max(1, Math.abs(rec.loss[s])));
  if (r.right !== rec.right[s] || r.first !== rec.first[s]) flags.mismatch.push(`${k} ${a} seed ${s + 1}: right ${r.right}/${rec.right[s]} first ${r.first}/${rec.first[s]}`);
  seen++;
}
let mixGap = 0, mixSeen = 0; const keys = Object.keys(R.mix);
for (let i = 0; i < keys.length; i += full ? 1 : 17) {
  const acts = keys[i].split("-"), rec = R.mix[keys[i]];
  let solved = 0;
  for (let s = 0; s < R.seeds; s++) { const r = M.train(T.xor, acts, s + 1); if (r.right === 4 && r.loss < R.solved_below) solved++; mixGap = Math.max(mixGap, Math.abs(r.loss - rec.loss[s]) / Math.max(1, Math.abs(rec.loss[s]))); }
  if (solved !== rec.solved) flags.mismatch.push(`mix ${keys[i]}: solved ${solved}/${rec.solved}`);
  mixSeen++;
}
console.log(JSON.stringify({ labels, walkGap, trainGap, fd, cmpGap, seen, mixGap, mixSeen, mismatch: flags.mismatch }));
