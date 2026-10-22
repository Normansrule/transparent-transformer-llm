// Run by tests/test_trainer_js.py: splitting a batch across "threads" must give the same training as one thread.
const fs = require("fs"), path = require("path");
const T = require(path.join(__dirname, "..", "..", "docs", "trainer.js"));
const text = fs.readFileSync(path.join(__dirname, "..", "..", "data", "pretrain.txt"), "utf8").slice(0, 40000);
const bpe = T.BPE.train(text, 320), cfg = { context_length: 16, d_model: 16, n_heads: 2, n_layers: 2, d_ff: 64 };
const mk = () => new T.Run({ bpe, text, cfg, batch: 7, steps: 4, lr: 1e-2 });
(async () => {
  const one = mk(), many = mk(), Tn = one.cfg.context_length, V = one.cfg.vocab_size;
  // three in-process "helpers", each with its own copy of the current weights
  const remotes = [0, 1, 2].map(() => async (x, y, B) => { const m = new T.Model(many.cfg); for (const k in m.p) m.p[k].set(many.model.p[k]); return T.Run.gradOn(m, x, y, B, Tn, V); });
  const a = [], b = [];
  for (let s = 0; s < 4; s++) { a.push(one.trainStep(s === 3).loss); b.push((await many.trainStepParallel(remotes, s === 3)).loss); }
  let d = 0; for (const k in one.model.p) for (let i = 0; i < one.model.p[k].length; i++) d = Math.max(d, Math.abs(one.model.p[k][i] - many.model.p[k][i]));
  process.stdout.write(JSON.stringify({ loss_one: a, loss_many: b, max_param_diff: d }));
})();
