// Runs the concept pages' Trace (docs/concepts/trace.js) under Node and prints what the Python test compares.
globalThis.window = globalThis;
const docs = process.argv[2];
require(docs + "/model.js"); require(docs + "/engine.js"); require(docs + "/concepts/trace.js");
const tr = Trace.run(process.argv[3] || "What is the weather in Los Angeles?"), v = Trace.verify(tr);
const bad = tr.ops.filter(o => o.data.length !== o.shape.reduce((a, b) => a * b, 1) || !o.eq || (o.from || []).some(f => !tr.byId[f])).map(o => o.id);
console.log(JSON.stringify({ ids: tr.ids, logits: Array.from(tr.byId.logits.data), worst: v.worst, check: tr.check, n: tr.ops.length, bad,
  sum: Array.from(tr.byId.probs.data).reduce((a, b) => a + b, 0), verified: Object.keys(v.perOp).length }));
