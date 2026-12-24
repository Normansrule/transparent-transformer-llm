// Checks for the course shell's browser code (docs/learn/js), printed as JSON for tests/test_course.py and
// tests/test_logic_gates.py:
//   gates     gates.js retrains every network from Python's start; largest difference from Python's weights,
//             final loss, recorded activations and decision map
//   progress  progress.js: seeing angles, quizzes, labs, merging two records, surviving broken storage
const fs = require("fs"), path = require("path"), vm = require("vm");
const LEARN = path.join(__dirname, "..", "..", "docs", "learn");
const ctx = { Math, Float64Array, Array, JSON, Object, Date }; ctx.window = ctx; ctx.globalThis = ctx; vm.createContext(ctx);
for (const f of ["data/gates.js", "js/gates.js", "js/progress.js"]) vm.runInContext(fs.readFileSync(path.join(LEARN, f), "utf8"), ctx, { filename: f });
const G = ctx.Gates, P = ctx.Progress, maxGap = (a, b) => a.flat(3).reduce((m, v, k) => Math.max(m, Math.abs(v - b.flat(3)[k])), 0);

const gates = {};
for (const n of ctx.GATES.networks) {
  const r = G.train(n.init, n.X, n.Y, n.steps, n.lr);
  const hs = G.forward(n.params, n.X), tr = G.trace(n, n.params, n.activations);
  gates[n.key] = {
    weights: maxGap(r.params, n.params), loss: Math.abs(r.losses.at(-1)[1] - n.final_loss),
    curve: maxGap(r.losses, n.loss), activations: maxGap(hs, n.activations),
    boundary: n.boundary ? maxGap(G.boundary(n.params, 33), n.boundary) : 0,
    correct: G.correct(hs.at(-1), n.Y), rows: n.Y.length, trace_ops: tr.ops.length, trace_loss: tr.byId.loss.data[0],
  };
}

// progress: a scripted session
const mem = new Map(), storage = { getItem: k => (mem.has(k) ? mem.get(k) : null), setItem: (k, v) => mem.set(k, String(v)) };
const broken = { getItem: () => { throw new Error("blocked"); }, setItem: () => { throw new Error("blocked"); } };
let p = P.load(storage);
const angles = ["intuition", "picture", "math", "hand", "code", "try", "check"];
angles.slice(0, 6).forEach((a, i) => P.see(p, "gates", a, 1000 + i));
P.see(p, "gates", "math", 2000);                                   // seeing an angle twice counts once
const before = P.status(p, "gates", 7);
P.quiz(p, "gates", 3, 5, 3000); const afterFail = P.status(p, "gates", 7);
P.see(p, "gates", "check", 3100); P.quiz(p, "gates", 5, 5, 3200); P.quiz(p, "gates", 2, 5, 3300);
const done = P.status(p, "gates", 7);
P.visit(p, "c2", 3400);
P.save(storage, p);
const reloaded = P.load(storage);
const other = P.empty(); P.see(other, "gates", "intuition", 9000); P.visit(other, "d1", 9000); P.quiz(other, "x9", 1, 1, 9500);
const merged = P.merge(reloaded, other);
mem.set(P.KEY, "{not json"); const fromGarbage = P.load(storage);
const progress = {
  before, afterFail, done, best: reloaded.lessons.gates.best, visited: P.status(reloaded, "c2", 7).visited,
  mergedSeen: merged.lessons.gates.seen.length, mergedPassed: merged.lessons.gates.passed, mergedVisited: merged.lessons.d1.visited,
  mergedLast: merged.last, garbageIsEmpty: Object.keys(fromGarbage.lessons).length === 0,
  brokenLoad: Object.keys(P.load(broken).lessons).length, brokenSave: P.save(broken, p),
};
console.log(JSON.stringify({ gates, progress }));
