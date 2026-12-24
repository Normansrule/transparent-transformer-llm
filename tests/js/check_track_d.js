// Runs the Track D lessons' model (web/public/js/tb.js TB.forward) under Node with parts switched off, and the
// worked steps each lesson shows (concepts/steps.js), and prints what tests/test_track_d.py compares with Python.
globalThis.window = globalThis; globalThis.document = { querySelector: () => null };
const [docs, web] = process.argv.slice(2);
for (const f of ["/model.js", "/engine.js", "/concepts/trace.js", "/concepts/steps.js"]) require(docs + f);
require(web + "/public/js/tb.js");
const E = Engine, ids = E.encode(E.formatPrompt("What is the weather in Los Angeles?"));
const all = new Set(Array.from({ length: E.config.d_ff }, (_, k) => k));
const CASES = {
  real: {}, head00: { offHeads: ["0.0"] }, heads1: { offHeads: ["1.0", "1.1", "1.2", "1.3"] },
  neurons: { offNeurons: { 1: new Set([0, 66, 69, 211, 247]) } }, nomlp: { offNeurons: { 0: all, 1: all } },
  relu: { act: "relu" }, linear: { act: "none" }, nores: { noResidual: true }, nonorm: { noNorm: true },
};
const out = { ids, selfCheck: TB.selfCheck(ids), cases: {} };
for (const [k, o] of Object.entries(CASES)) out.cases[k] = Array.from(TB.forward(ids, o).logits);
TB.load();
const steps = { input: ["bytes", "template"], tokens: ["bpe"], embedding: ["tok_emb", "pos_emb", "x0"], heads: ["mix", "proj", "res1"],
  mlp: ["up", "gelu", "down", "res2"], residual: ["L0.ln1.mean", "L0.ln1.var", "L0.ln1.norm", "res1"], sampling: ["logit", "softmax", "sample", "detok"] };
const built = Steps.build(TB.tr, {});
out.steps = Object.fromEntries(Object.entries(steps).map(([k, want]) => {
  const got = built.filter(s => want.includes(s.id));
  return [k, { found: got.length, want: want.length, worst: Math.max(0, ...got.filter(s => s.model != null).map(s => Math.abs(s.value - s.model))) }];
}));
console.log(JSON.stringify(out));
