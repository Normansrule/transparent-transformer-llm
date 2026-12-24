// Run by tests/test_track_b_lessons.py: every number of the four Track B lessons recomputed by the browser's
// web/public/js/classic.js (as built into docs/learn/js), for Python to compare with artifacts/classic_ml.json.
const fs = require("fs"), path = require("path"), vm = require("vm");
const root = path.join(__dirname, "..", "..");
const ctx = {}; ctx.window = ctx; vm.createContext(ctx);
vm.runInContext(fs.readFileSync(path.join(root, "docs", "learn", "js", "classic.js"), "utf8"), ctx);
const CL = ctx.CL, rows = fs.readFileSync(path.join(root, "data", "iris.csv"), "utf8").trim().split("\n").slice(1).map(l => l.split(","));
const X = rows.map(r => r.slice(0, 4).map(Number)), sp = rows.map(r => +r[4]), test = rows.map(r => r[5] === "test");
const pick = (f, k) => X.map((r, i) => [r, i]).filter(([, i]) => f(i)).map(([r]) => r[k]);
const tr = i => !test[i], te = i => test[i];
const x = pick(tr, 2), y = pick(tr, 3), L = CL.leastSquares(x, y), out = {};
out.linreg = { w: L.w, b: L.b, mse_train: CL.mse(L.w, L.b, x, y), mse_test: CL.mse(L.w, L.b, pick(te, 2), pick(te, 3)) };
out.descent = {};
for (const [k, xx] of [["raw", x], ["centred", x.map(v => v - L.xm)]]) {
  const { lam } = CL.bowl(xx), t = CL.leastSquares(xx, y), best = 2 / (lam[0] + lam[1]);
  out.descent[k] = { lam, steps: CL.descend(xx, y, best, { target: [t.w, t.b] }).steps, diverges_above: !!CL.descend(xx, y, 1.02 * 2 / lam[1], { steps: 400 }).diverged };
}
const OR = [[0, 0], [0, 1], [1, 0], [1, 1]], o = CL.perceptron(OR, [0, 1, 1, 1]);
out.or = { w: o.w, b: o.b, mistakes: o.log.length, bound: CL.novikoff(OR, [0, 1, 1, 1], [2, 2], -1).bound };
const keep = i => !test[i] && sp[i] < 2, Xp = X.filter((_, i) => keep(i)).map(r => [r[2], r[3]]), yp = sp.filter((_, i) => keep(i));
const p = CL.perceptron(Xp, yp);
out.iris_perceptron = { w: p.w, b: p.b, mistakes: p.log.length, epochs: p.epochs, ...CL.novikoff(Xp, yp, p.w, p.b) };
out.xor = { epochs: CL.perceptron(OR, [0, 1, 1, 0]).epochs, mistakes: CL.perceptron(OR, [0, 1, 1, 0]).log.length };
const D = JSON.parse(fs.readFileSync(path.join(root, "artifacts", "classic_ml.json"), "utf8")).overfit;
const z = X.map(r => (r[0] - D.mu) / D.sd), fit = D.fit_idx;
out.overfit = D.rows.map(r => { const c = CL.polyfit(fit.map(i => z[i]), fit.map(i => X[i][2]), r.degree); return { coef: c, fit: CL.mean(fit.map(i => (CL.polyval(c, z[i]) - X[i][2]) ** 2)) }; });
process.stdout.write(JSON.stringify(out));
