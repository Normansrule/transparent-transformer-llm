// Run by tests/test_trainer_js.py: read a case from Python, redo it with docs/trainer.js, print the results as JSON.
const fs = require("fs"), path = require("path");
const T = require(path.join(__dirname, "..", "..", "docs", "trainer.js"));
const c = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
const bpe = T.BPE.train(c.text, c.vocab_size);
const out = { merges: bpe.merges, encoded: bpe.encode(c.probe) };
const model = new T.Model(c.cfg, c.params), opt = new T.AdamW(model), V = c.cfg.vocab_size, B = c.B, L = c.cfg.context_length;
const x = Int32Array.from(c.x), y = Int32Array.from(c.y);
out.loss = []; out.gnorm = [];
for (let s = 0; s < c.steps; s++) {
  const { loss, dlogits } = T.crossEntropy(model.forward(x, B, L), y, B * L, V);
  const G = model.backward(dlogits);
  if (s === 0) { out.grads = {}; for (const [k, g] of Object.entries(G)) out.grads[k] = Array.from(g); }
  out.loss.push(loss); out.gnorm.push(T.clipGradients(G, 1));
  opt.step(G, T.cosineSchedule(s, c.steps, c.lr));
}
out.params = {}; for (const [k, p] of Object.entries(model.p)) out.params[k] = Array.from(p);
out.exported = T.exportModel(model, bpe, { steps: c.steps });           // the file the train page saves
out.logits_after = Array.from(model.forward(x, B, L));
process.stdout.write(JSON.stringify(out));
