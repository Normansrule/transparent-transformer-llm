// Distil the 100-layer Centurion twin (the teacher, artifacts/centurion/c100_0.json) into small students.
//   node tools/centurion_distill.js MODE SEED    MODE: hard (labels only), mix (alpha 0.5), soft (teacher only); tau 2
// writes artifacts/centurion/distill_MODE_SEED.json (about 15 minutes; the teacher's forward pass is most of it)
const fs = require("fs"), path = require("path"), C = require("./cent_load.js")();
const ROOT = path.join(__dirname, ".."), DIR = process.env.CENT_DIR || path.join(ROOT, "artifacts", "centurion");
const OFF = ["registers", "qknorm", "gate", "taps", "correct", "loop", "verifier", "mtp", "moe", "balance", "zloss", "hybrid"];
const STUDENT = { L: 4, f: Object.fromEntries(OFF.map(k => [k, false])) };
const MODES = { hard: 0, mix: 0.5, soft: 1 }, DRUN = { steps: +(process.env.DSTEPS || 1200), B: 8, lr: 1e-2, tau: 2, seeds: [0, 1] };
function run(mode, seed) {
  const D = C.data(fs.readFileSync(path.join(ROOT, "data/pretrain.txt"), "utf8"));
  const teacher = C.unpack(JSON.parse(fs.readFileSync(path.join(DIR, "c100_0.json"), "utf8")).weights);
  const st = new C.Model(Object.assign({ V: D.V }, STUDENT), 11 + seed), R = new C.DistillRun(st, teacher, D, { steps: DRUN.steps, B: DRUN.B, lr: DRUN.lr, tau: DRUN.tau, alpha: MODES[mode], seed }), t0 = Date.now(), curve = [];
  for (let s = 1; s <= DRUN.steps; s++) {
    R.step();
    if (s % 100 === 0) { const ev = st.evaluate(D, { n: 32 }), ag = C.agreement(st, teacher, D, { n: 16 }); curve.push({ s, val: ev.loss, acc: ev.acc, agree: ag.agree, kl: ag.kl }); console.log(mode, seed, s, ev.loss.toFixed(3), ag.agree.toFixed(3), Math.round((Date.now() - t0) / 1000) + "s"); }
  }
  const ev = st.evaluate(D, { n: 64 }), ag = C.agreement(st, teacher, D, { n: 64 }), packed = C.pack(st), q = C.unpack(packed);
  const out = { mode, seed, alpha: MODES[mode], tau: DRUN.tau, student: STUDENT, params: st.nParams, teacherParams: teacher.nParams, steps: DRUN.steps, curve, eval: ev, agree: ag, evalFP8: q.evaluate(D, { n: 64 }), agreeFP8: C.agreement(q, teacher, D, { n: 64 }), seconds: (Date.now() - t0) / 1000,
    log: R.log.filter((_, i) => i % 10 === 9).map(x => [x.s, +x.hard.toFixed(4), +x.soft.toFixed(4)]), weights: packed };
  fs.mkdirSync(DIR, { recursive: true }); fs.writeFileSync(path.join(DIR, `distill_${mode}_${seed}.json`), JSON.stringify(out));
  console.log("done", mode, seed, ev.loss.toFixed(4), ag.agree.toFixed(3));
}
module.exports = { STUDENT, MODES, DRUN };
if (require.main === module) run(process.argv[2], +process.argv[3]);
