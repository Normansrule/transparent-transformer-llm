// Run by tests/test_routing.py: the browser twin (web/public/js/routing.js on docs/engine.js and docs/agent.js)
// recomputes artifacts/routing.json (transparent_transformer/routing.py) and prints a JSON report.
//   node tests/js/check_routing.js           features, rules, checkers, the router's training and every statistic
//   node tests/js/check_routing.js --full    also reruns all 240 requests down all four routes (about a minute)
const fs = require("fs"), path = require("path"), vm = require("vm");
const root = path.join(__dirname, "..", "..");
const ctx = { console, TextEncoder, TextDecoder, atob: s => Buffer.from(s, "base64").toString("binary") };
ctx.window = ctx; ctx.globalThis = ctx;
vm.createContext(ctx);
for (const f of ["docs/model.js", "docs/engine.js", "docs/agent.js", "web/public/js/routing.js"]) vm.runInContext(fs.readFileSync(path.join(root, f), "utf8"), ctx, { filename: f });
const REC = JSON.parse(fs.readFileSync(path.join(root, "artifacts", "routing.json"), "utf8"));
const E = ctx.Engine, A = ctx.ToolAgent, R = ctx.ROUTING, full = process.argv.includes("--full");
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
const bad = [];
const reqs = REC.requests;

// 1. features: the base model's last vector, float32 in the browser against Python's float32
let featDiff = 0;
const jsX = reqs.map(r => { const f = R.features(E, r.text); if (!same(f.ids, r.ids)) bad.push(`ids ${r.i}`); f.h.forEach((v, j) => { featDiff = Math.max(featDiff, Math.abs(v - r.x[j])); }); return f.h; });

// 2. rules and checkers on the recorded answers
reqs.forEach(r => {
  if (R.ROUTES[R.rules(r.text).route] !== r.rules) bad.push(`rules ${r.i}`);
  R.ROUTES.forEach(q => { if (R.passed(r.kind, r.need, r.routes[q].answer) !== r.routes[q].pass) bad.push(`checker ${r.i} ${q}`); });
  if (r.kind === "live" && A.weather(r.need.city) !== `${r.need.temp} degrees, ${r.need.sky}`) bad.push(`live need ${r.i}`);
});

// 3. the router and every statistic, from the recorded features: bit for bit
const res = R.analyse(reqs);
const bits = { W: same(res.W, REC.W), b: same(res.b, REC.b), mu: same(res.mu, REC.mu), sd: same(res.sd, REC.sd),
  P: R.SPLITS.every(sp => same(res.P[sp], REC.P[sp])) };
let curveDiff = 0;
res.curve.forEach((row, i) => Object.keys(row).forEach(k => { curveDiff = Math.max(curveDiff, Math.abs(row[k] - REC.curve[i][k])); }));
const stratSame = R.SPLITS.every(sp => Object.keys(REC.strategies[sp]).every(k => {
  const a = res.strategies[sp][k], b = REC.strategies[sp][k];
  return a.pass === b.pass && same(a.marks, b.marks) && same(a.chosen, b.chosen) && Math.abs(a.cost - b.cost) < 1e-12 && Math.abs(a.wilson.lo - b.wilson.lo) < 1e-15 && Math.abs(a.wilson.hi - b.wilson.hi) < 1e-15;
}));
const mcSame = R.EVAL.every(sp => Object.keys(REC.mcnemar[sp]).every(k => { const a = res.mcnemar[sp][k], b = REC.mcnemar[sp][k]; return a.b10 === b.b10 && a.b01 === b.b01 && a.tail === b.tail && Math.abs(a.p - b.p) < 1e-15; }));
const ccSame = R.EVAL.every(sp => res.cost_curve[sp].every((c, i) => { const b = REC.cost_curve[sp][i]; return c.pass === b.pass && Math.abs(c.cost - b.cost) < 1e-12 && same(c.share, b.share); }));
const calSame = R.SPLITS.every(sp => { const a = res.calibration[sp], b = REC.calibration[sp]; return Math.abs(a.ece - b.ece) < 1e-12 && Math.abs(a.brier - b.brier) < 1e-12 && a.bins.every((x, i) => x.n === b.bins[i].n && x.pos === b.bins[i].pos); });

// 4. the router on the browser's own features: same routes?
const own = {};
R.SPLITS.forEach(sp => {
  const idx = reqs.filter(r => r.split === sp).map(r => r.i), Xo = R.zscore(idx.map(i => jsX[i]), REC.mu, REC.sd);
  const sel = R.choose(R.predict(Xo, REC.W, REC.b));
  own[sp] = sel.filter((s, j) => s !== REC.strategies[sp].router.chosen[j]).length;
});

// 5. --full: every request down every route
const routes = { checked: 0, answers: 0, tokens: 0, cost: 0, pass: 0 };
if (full) reqs.forEach(r => R.ROUTES.forEach(q => {
  const g = R.runRoute(E, A, q, r.text), rec = r.routes[q];
  routes.checked++;
  if (g.answer !== rec.answer) routes.answers++;
  if (!same(g.calls.map(c => c.out), rec.calls.map(c => c.out))) routes.tokens++;
  if (g.cost !== rec.cost) routes.cost++;
  if (R.passed(r.kind, r.need, g.answer) !== rec.pass) routes.pass++;
}));

process.stdout.write(JSON.stringify({ bad, featDiff, bits, curveDiff, stratSame, mcSame, ccSame, calSame, own, routes }));
