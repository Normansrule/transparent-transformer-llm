// Checks of the Agent Workshop engine (docs/concepts/forge.js), run by tests/test_workshop.py. Prints JSON.
global.Float32Array = Float32Array;
const T = require("../../docs/trainer.js"); global.Trainer = T;
const F = require("../../docs/concepts/forge.js");
const out = {};
// 1 cleaning: each step does what it says
const docs = [{ title: "Lisbon", text: "Lisbon (/x/; Portuguese: Lisboa) is the capital of Portugal [1]. It is “old” – very old. It is “old” – very old. Hi. São Paulo is far away from here." }];
const c = F.clean(docs);
out.clean = c.lines;
out.cleanSteps = c.steps.map(s => [s.id, s.before, s.after]);
// 2 rows: the mask covers the completion only, and the call row stops at the call
const eps = F.toolEpisodes(["Oslo", "Paris"], 0, ["Torrance"]);
out.toolRows = F.rows(eps[0]).map(r => [r.kind, r.p, r.c]); out.toolResult = eps[0].result;
out.held = eps.filter(e => e.held).map(e => [e.c, e.held]);
const bpe = T.BPE.train("What is the weather in Oslo right now? It is 40 degrees and snowy in Oslo. <tool>weather Oslo</tool> result: 40 degrees, snowy", 300);
const enc = F.encodeRow(bpe, F.rows(eps[0])[1]);
out.maskStart = enc.ids.length - enc.mask.filter(Boolean).length;
out.maskTail = bpe.decode(enc.ids.slice(out.maskStart));
// 3 the masked loss: its gradient matches finite differences, and masked positions get none
const V = 7, N = 4, lg = Float32Array.from({ length: N * V }, (_, i) => Math.sin(i * 1.7)), y = Int32Array.of(1, 2, 3, 4), m = Uint8Array.of(1, 0, 1, 1);
const ce = F.maskedCE(lg, y, m, N, V); let worst = 0;
for (let i = 0; i < N * V; i++) { const a = Float32Array.from(lg); a[i] += 1e-3; const b = Float32Array.from(lg); b[i] -= 1e-3; const num = (F.maskedCE(a, y, m, N, V).loss - F.maskedCE(b, y, m, N, V).loss) / 2e-3; worst = Math.max(worst, Math.abs(num - ce.dlogits[i])); }
out.maskedGradErr = worst; out.maskedRowZero = Array.from(ce.dlogits.slice(V, 2 * V)).every(v => v === 0);
// 4 splitting a batch across helper threads gives the same gradient as one thread
(async () => {
  const cfg = { vocab_size: bpe.vocabSize, context_length: 16, d_model: 16, n_layers: 1, n_heads: 2, d_ff: 32, seed: 3 };
  const model = new T.Model(cfg), helper = new T.Model(cfg);
  const st = new F.Stream(bpe.encode("What is the weather in Oslo right now? It is 40 degrees and snowy in Oslo. ".repeat(8)), 12);
  const b = st.batch(5); b.m[3] = 0; b.m[20] = 0;
  const one = await F.gradBatch(model, b, []);
  const remote = s => Promise.resolve(F.gradOn(Object.assign(helper, { p: model.p }), s.x, s.y, s.m, s.B, s.L));
  const two = await F.gradBatch(new T.Model(cfg, model.p), b, [remote, remote]);
  let gw = 0; for (const k of Object.keys(one.G)) for (let i = 0; i < one.G[k].length; i++) gw = Math.max(gw, Math.abs(one.G[k][i] - two.G[k][i]));
  out.splitGradErr = gw; out.splitLossErr = Math.abs(one.loss - two.loss);
  // 5 fine-tuning lowers the loss, and the agent loop runs a tool
  const m2 = new T.Model(Object.assign({}, cfg, { context_length: 64, seed: 5 }));
  const tu = new F.Tuner({ model: m2, bpe, examples: F.toolEpisodes(["Oslo"], 0, []), steps: 60, batch: 4, lr: 3e-3 });
  const first = (await tu.trainStep([])).loss; let last; for (let i = 0; i < 59; i++) last = (await tu.trainStep([])).loss;
  out.tuneLoss = [first, last];
  const run = await F.runAgent(m2, bpe, "What is the weather in Oslo right now?", async () => "40 degrees, snowy");
  out.agentRuns = run.steps.length > 0;
  // the loop itself, with a scripted model: call -> tool -> answer
  const script = [" <tool>weather Oslo</tool>", " It is 40 degrees and snowy in Oslo."], seen = [];
  const stub = { generate: ids => { seen.push(bpe.decode(ids)); return bpe.encode(script.shift()); } };
  const r2 = await F.runAgent(stub, bpe, "What is the weather in Oslo right now?", async place => `40 degrees, snowy (for ${place})`);
  out.agent = { steps: r2.steps.map(s => [s.kind, s.text, s.arg || null, s.result || null]), answer: r2.answer, secondPrompt: seen[1] };
  out.practice = F.practiceWeather("Torrance");
  const drill = F.copyDrill(3, 11);
  out.drill = drill.map(l => { const n = l.match(/\d+/g); return n[0] === n[1]; });            // every drill line repeats its reading
  out.mixDrill = F.mixDrill(["a b c d", "e f g h"]).length;
  const tf = new F.Tuner({ model: m2, bpe, examples: F.toolEpisodes(["Oslo"], 0, []), steps: 10, batch: 2, lr: 1e-3, fresh: true }), seenRes = new Set();
  for (let i = 0; i < 40; i++) { const d = tf.draw(); seenRes.add(bpe.decode(d.ids)); }
  out.freshVariety = seenRes.size;
  out.repair = [F.repairArgument("What is the weather like in Long Beach today?", "Limi"), F.repairArgument("Is it cold in Pasadena right now?", "Pasa"), F.repairArgument("What is the weather in Oslo right now?", "Oslo")];
  const script2 = [" <tool>weather Olso</tool>", " It is 40 degrees and snowy in Oslo."], stub2 = { generate: () => bpe.encode(script2.shift()) };
  const r3 = await F.runAgent(stub2, bpe, "What is the weather in Oslo right now?", async place => place, 2, true);
  out.repaired = [r3.steps[0].repairedFrom, r3.steps[0].arg, r3.steps[0].result];
  out.f1 = [F.f1("It is 40 degrees", "It is 40 degrees"), F.f1("the cat", "a dog"), +F.f1("It is 40", "It is 40 degrees").toFixed(4)];
  console.log(JSON.stringify(out));
})();
