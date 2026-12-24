// Run by tests/test_track_c_lessons.py: every run of the stage-C5 lesson re-done by the browser trainer
// (web/public/js/optim.js), for Python to compare with artifacts/optimizers.json.
const fs = require("fs"), path = require("path"), vm = require("vm");
const root = path.join(__dirname, "..", "..");
const ctx = {}; ctx.window = ctx; vm.createContext(ctx);
vm.runInContext(fs.readFileSync(path.join(root, "docs", "learn", "js", "optim.js"), "utf8"), ctx);
const D = JSON.parse(fs.readFileSync(path.join(root, "artifacts", "optimizers.json"), "utf8")), { run } = ctx.OPT;
const out = {};
for (const [key, T] of Object.entries(D.tasks)) {
  out[key] = { grid: {}, curves: {} };
  for (const [opt, rows] of Object.entries(T.grid)) {
    out[key].grid[opt] = rows.map(r => T.inits.map(p => run(p, T.X, T.Y, { opt, lr: r.lr, steps: D.steps, stopAtSolve: true }).solved));
    out[key].curves[opt] = run(T.inits[0], T.X, T.Y, { opt, lr: T.best[opt], steps: D.steps, every: 10 }).curve;
  }
}
process.stdout.write(JSON.stringify(out));
