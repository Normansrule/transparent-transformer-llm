// Prints Steps.build values (docs/concepts/steps.js) as JSON for tests/test_steps.py: [{opts, steps: [{id, value, model}]}]
globalThis.window = globalThis;
const docs = process.argv[2], prompt = process.argv[3], cases = JSON.parse(process.argv[4]);
require(docs + "/model.js"); require(docs + "/engine.js"); require(docs + "/concepts/trace.js"); require(docs + "/concepts/steps.js");
const tr = Trace.run(prompt);
console.log(JSON.stringify(cases.map(o => ({ opts: o, steps: Steps.build(tr, o).map(s => ({ id: s.id, value: s.value, model: s.model })) }))));
