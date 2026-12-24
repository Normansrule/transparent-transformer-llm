// The Agent Workshop starter recipe, run under Node with the page's own code (trainer.js, forge.js), timed and scored.
//   node tools/workshop_recipe.js PRETRAIN_STEPS TUNE_STEPS WIDTH MLP_WIDTH TUNE_LR [base] [fresh] [drill] > artifacts/workshop/NAME.json
// e.g. from scratch: 400 1600 48 192 0.002     on the course base: 0 800 64 256 0.001 base
const R = require('path').join(__dirname, '..', 'docs') + '/';
const T = require(R + 'trainer.js'); global.Trainer = T; const F = require(R + 'concepts/forge.js');
const vm = require('vm'), fs = require('fs'); const c = { window: {} }; vm.createContext(c);
vm.runInContext(fs.readFileSync(R + 'corpus.js', 'utf8'), c); vm.runInContext(fs.readFileSync(R + 'concepts/workshop_data.js', 'utf8'), c);
const W = c.window.WORKSHOP_DATA, CORPUS = c.window.CORPUS;
const [pre, tune, d, ff, lrt] = process.argv.slice(2).map(Number); const BASE = process.argv[7] === 'base'; const FRESH = process.argv.includes('fresh'); const DRILL = process.argv.includes('drill');
(async () => {
  const cl = F.clean([{ title: 'pretrain', text: CORPUS }]);
  if (DRILL) { cl.lines = F.mixDrill(cl.lines); cl.text = cl.lines.join('\n'); }     // the page's copy drill
  const chat = W.chat.map(p => ({ kind: 'chat', q: p.q, a: p.a, held: !!p.held })), tool = F.toolEpisodes(W.cities.concat(F.invented(T.rng(5), 150)), 0);
  const all = chat.concat(tool), train = all.filter(e => !e.held), held = all.filter(e => e.held);
  const extra = train.flatMap(F.rows).map(r => r.p + ' ' + r.c + '<|end|>').join('\n');
  let bpe = T.BPE.train(cl.text + '\n' + extra, 640);
  let model = new T.Model({ seed: 1337, context_length: 64, d_model: d, n_layers: 2, n_heads: 4, d_ff: ff, vocab_size: bpe.vocabSize });
  if (BASE) { const mc = { window: {} }; vm.createContext(mc); vm.runInContext(fs.readFileSync(R + 'model.js', 'utf8'), mc); const M = mc.window.MODEL; const r = T.importJSON({ config: M.config, merges: M.merges, params: M.models.base }); bpe = r.bpe; model = r.model; }
  const opt = new T.AdamW(model), st = new F.Stream(bpe.encode(cl.text), 64); let t0 = Date.now(), g;
  for (let s = 0; s < pre; s++) { g = await F.gradBatch(model, st.batch(8), []); F.update(model, opt, g.G, s, pre, 3e-3); }
  const tPre = (Date.now() - t0) / 1000, val = st.valLoss(model);
  const e0 = await F.evaluate(model, bpe, held, 40);
  t0 = Date.now(); const tu = new F.Tuner({ model, bpe, examples: train, steps: tune, batch: 8, lr: lrt || 1e-3, fresh: FRESH }); let r;
  for (let s = 0; s < tune; s++) r = await tu.trainStep([]);
  const tTune = (Date.now() - t0) / 1000; t0 = Date.now(); const e1 = await F.evaluate(model, bpe, held, 40);
  const out = { options: { pretrainSteps: pre, tuneSteps: tune, width: d, mlp: ff, tuneLr: lrt || 1e-3, base: BASE, fresh: FRESH, drill: DRILL }, params: model.nParams, vocab: bpe.vocabSize, pretrain: { steps: pre, seconds: tPre, val }, tune: { steps: tune, seconds: tTune, rows: tu.data.length, skipped: tu.skipped, loss: r.loss },
    before: e0.summary, after: e1.summary, evalSeconds: (Date.now() - t0) / 1000, examples: { answers: e1.answers.slice(0, 6), tools: e1.tools.slice(0, 14) } };
  console.log(JSON.stringify(out, null, 1));
})();
