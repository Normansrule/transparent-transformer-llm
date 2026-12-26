// Train Centurion models (web/public/js/centurion.js on grad.js) on the course's pretraining text, one character per
// token, and record them for the Centurion page.
//   node tools/centurion_train.js KIND SEED [STEPS]   train one model, write artifacts/centurion/KIND_SEED.json
//   node tools/centurion_train.js --merge             write docs/centurion_record.js from artifacts/centurion/*.json
// KIND "c100" is the 100-layer twin of Centurion-100 (the same layer map, every module); the other kinds are 20-layer
// models for the research arena, each changing one thing from "full". Run four side by side (one core each).
const fs = require("fs"), path = require("path"), C = require("./cent_load.js")();
const ROOT = path.join(__dirname, ".."), DIR = process.env.CENT_DIR || path.join(ROOT, "artifacts", "centurion");
const OFF = k => Object.fromEntries(k.map(n => [n, false]));
const KINDS = {
  c100: { name: "Centurion-100 twin (100 layers)", cfg: { L: 100 }, steps: 1500 },
  full: { name: "Centurion-20, every module", cfg: { L: 20 } },
  plain: { name: "Plain transformer: global attention, dense SwiGLU, nothing else", cfg: { L: 20, f: Object.assign(OFF(["registers", "qknorm", "gate", "taps", "correct", "loop", "verifier", "mtp", "moe", "balance", "zloss", "hybrid", "muon"])) } },
  no_taps: { name: "No taps (no deep supervision, no drafts)", cfg: { L: 20, f: OFF(["taps", "correct"]) } },
  no_correct: { name: "Taps but no draft-and-correct", cfg: { L: 20, f: OFF(["correct"]) } },
  no_loop: { name: "No loop block", cfg: { L: 20, f: OFF(["loop"]) } },
  no_mtp: { name: "No multi-token prediction", cfg: { L: 20, f: OFF(["mtp"]) } },
  dense: { name: "Dense SwiGLU everywhere (no experts)", cfg: { L: 20, f: OFF(["moe"]) } },
  all_global: { name: "Global attention in every layer", cfg: { L: 20, f: OFF(["hybrid"]) } },
  no_linear: { name: "No linear (delta-rule) layers: sliding instead", cfg: { L: 20, f: Object.assign(OFF(["hybrid"]), { hybridAs: "sliding" }) } },
  no_registers: { name: "No memory registers", cfg: { L: 20, f: OFF(["registers"]) } },
  no_qknorm: { name: "No QK-Norm", cfg: { L: 20, f: OFF(["qknorm"]) } },
  no_gate: { name: "No attention output gate", cfg: { L: 20, f: OFF(["gate"]) } },
  no_balance: { name: "No router bias balancing", cfg: { L: 20, f: OFF(["balance"]) } },
  adamw: { name: "AdamW for everything (no Muon)", cfg: { L: 20, f: OFF(["muon"]) } },
};
// v81: the same arena at twice the width (d 32, expert and dense hidden sizes doubled), to see whether the modules that
// did not pay off at width 16 start to pay off when the model is bigger. Kinds "w_full", "w_no_loop", ...
const WIDE = { d: 32, eh: 16, ff: 64 };
for (const k of ["full", "no_loop", "no_taps", "no_registers", "dense", "plain"]) KINDS["w_" + k] = { name: KINDS[k].name.replace("Centurion-20", "Centurion-20 wide"), cfg: Object.assign({}, KINDS[k].cfg, WIDE), wide: k };
const RUN = { steps: 1200, B: 8, lr: 1e-2, seeds: [0, 1], evalN: 64 };
const text = () => fs.readFileSync(path.join(ROOT, "data", "pretrain.txt"), "utf8");
function train(kind, seed, steps) {
  const K = KINDS[kind], D = C.data(text()), model = new C.Model(Object.assign({ V: D.V }, K.cfg), 1 + seed);
  steps = steps || K.steps || RUN.steps;
  const run = new C.Run(model, D, { steps, B: RUN.B, lr: +(process.env.LR || RUN.lr), seed }), t0 = Date.now(), curve = [];
  for (let s = 1; s <= steps; s++) {
    const r = run.step();
    if (s % 100 === 0 || s === steps) {
      const ev = model.evaluate(D, { n: 32 }); curve.push({ s, train: run.log.slice(-100).reduce((a, x) => a + x.final, 0) / Math.min(100, run.log.length), val: ev.loss, acc: ev.acc, taps: ev.taps.map(t => t.loss) });
      console.log(kind, seed, s, "val", ev.loss.toFixed(3), "acc", ev.acc.toFixed(3), "taps", ev.taps.map(t => t.loss.toFixed(2)).join(" "), Math.round((Date.now() - t0) / 1000) + "s", r.skipped || "");
    }
  }
  const sec = (Date.now() - t0) / 1000, ev1 = model.evaluate(D, { n: RUN.evalN }), ev2 = model.cfg.f.loop ? model.evaluate(D, { n: RUN.evalN, passes: 2 }) : null;
  const packed = C.pack(model), q = C.unpack(packed), evq = q.evaluate(D, { n: RUN.evalN });   // the shipped FP8 model
  const out = { kind, seed, name: K.name, cfg: K.cfg, steps, params: model.nParams, seconds: sec, curve, eval: ev1, eval2: ev2, evalFP8: evq, events: run.events,
    load: model.layers.filter(b => b.router).map(b => Array.from(b.load)), gates: model.layers.filter(b => b.gate).map(b => 1 / (1 + Math.exp(-b.gate.data[0]))), log: run.log.filter((_, i) => i % 10 === 9).map(x => [x.s, +x.loss.toFixed(4), +x.final.toFixed(4)]), weights: packed };
  fs.mkdirSync(DIR, { recursive: true }); fs.writeFileSync(path.join(DIR, `${kind}_${seed}.json`), JSON.stringify(out));
  console.log("done", kind, seed, "val", ev1.loss.toFixed(4), "fp8", evq.loss.toFixed(4), Math.round(sec) + "s");
}
module.exports = { KINDS, RUN };
if (require.main === module) { if (process.argv[2] === "--merge") require("./centurion_merge.js")(); else train(process.argv[2], +process.argv[3], +process.argv[4] || 0); }
