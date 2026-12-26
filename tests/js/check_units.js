/* v81: the "Every unit" view. Prints the starter network trained by web/public/js/units.js (weights, biases, log)
   and, for the 100-layer twin reading the question, the unit view's size, its largest difference from the trace,
   every stage that carries a bias, and a few units recomputed by hand. tests/test_units.py checks them. */
const fs = require("fs"), path = require("path"), ROOT = path.resolve(__dirname, "../..");
const C = require(path.join(ROOT, "tools/cent_load.js"))(), w = {};
new Function("window", fs.readFileSync(path.join(ROOT, "docs/centurion_record.js"), "utf8"))(w);
new Function("window", fs.readFileSync(path.join(ROOT, "web/public/js/units.js"), "utf8"))(w);
const U = w.UNITS, REC = w.CENT_RECORD;
const rows = fs.readFileSync(path.join(ROOT, "data/iris.csv"), "utf8").trim().split("\n").slice(1).map(l => { const a = l.split(","); return { x: [+a[2], +a[3]], y: +a[4], split: a[5].trim() }; });
const DS = U.dataset(rows), P = U.init(U.STARTER.seed), log = U.train(P, DS);
const m = C.unpack(REC.weights.c100_0), D = C.data(fs.readFileSync(path.join(ROOT, "data/pretrain.txt"), "utf8")), ids = Array.from(D.enc(REC.question));
const twin = [false, true].map(p2 => { const tr = m.trace(ids, { passes: p2 ? 2 : 1 }), S = U.stages(m, tr, ids, ids.length - 1, { chars: i => D.chars[i], pass2: p2 });
  const f = S.findIndex(s => s.id === "L4.f"), a = S.findIndex(s => s.id === "L1.a"), out = S[S.length - 1];
  return { pass2: p2, steps: S.length, units: S.reduce((q, s) => q + s.n, 0), worst: U.check(S), biased: S.filter(s => s.bias).map(s => s.id),
    // one dense unit by hand: z of L1.a unit 0 = sum over incoming of w x
    a0: { z: S[a].z[0], sum: U.incoming(S, a, 0).reduce((q, e) => q + e.c, 0) },
    outTop: out.out.indexOf(Math.max(...out.out)), logitsTop: (() => { const lg = Array.from(tr.logits.data.slice((ids.length - 1) * m.cfg.V, ids.length * m.cfg.V)); return lg.indexOf(Math.max(...lg)); })(),
    psum: out.out.reduce((q, v) => q + v, 0), fIn: U.incoming(S, f, 0).length, chosen: S.find(s => s.id === "L4.r").chosen };
});
const names = m.named.map(p => p.name);
// v83: other shapes and activations, trained the same way, and one flower's backward pass through each
const CUSTOM = [{ sizes: [2, 6, 4, 3], acts: ["tanh", "relu"], lr: 0.1 }, { sizes: [2, 3, 5, 4, 3], acts: ["leaky", "sigmoid", "tanh"], lr: 0.5 }, { sizes: [2, 8, 3], acts: ["relu"], lr: 1 },
  // (at learning rate 0.5 this GELU net is chaotic enough that float rounding grows to 1e-4 over 1,500 steps, so 0.2 here)
  { sizes: [2, 5, 4, 3], acts: ["gelu", "silu"], lr: 0.2, init: "he" }, { sizes: [2, 6, 6, 3], acts: ["silu", "gelu"], lr: 0.1 }];
const flower = DS.sc.apply([4.5, 1.5]);
const custom = CUSTOM.map(c => { const Q = U.init(U.STARTER.seed, c.sizes, c.acts, c.init || "glorot"), log2 = U.train(Q, DS, { lr: c.lr, epochs: 1500, at: [1500] }), B = U.backprop(Q, flower, 1);
  return Object.assign({ seed: U.STARTER.seed, epochs: 1500, P: Q, log: log2, x: flower, back: { y: 1, loss: B.loss, dz: B.dz, da: B.da, gW: B.gW, gb: B.gb }, share: U.activeShare(Q, DS.train.X) }, c); });
// v85: the slope of each hidden activation against a central difference, on a grid of z
const slopeFD = Object.fromEntries(Object.entries(U.HIDDEN).map(([k, A]) => { let mx = 0; for (let z = -5.05; z <= 5; z += 0.37) { const h = 1e-5; mx = Math.max(mx, Math.abs((A.f(z + h) - A.f(z - h)) / (2 * h) - A.d(z, A.f(z)))); } return [k, mx]; }));
const race = Object.fromEntries(Object.entries(U.race(DS, U.STARTER.sizes, { at: [U.STARTER.epochs] })).map(([k, v]) => [k, v.log[0]]));
console.log(JSON.stringify({ starter: { P, log, mu: DS.sc.mu, sd: DS.sc.sd, cfg: U.STARTER }, twin, names, custom, race, slopeFD }));
