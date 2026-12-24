// Run by tests/test_transformer_alignment_lessons.py: the numbers the stage-4 and stage-11 lessons compute in the
// browser (web/public/js/tb.js TB.forward / TB.greedy on docs/model.js weights), for Python to recompute.
const fs = require("fs"), path = require("path"), vm = require("vm");
const docs = path.join(__dirname, "..", "..", "docs");
const ctx = { console, TextEncoder, TextDecoder, atob: s => Buffer.from(s, "base64").toString("binary"), document: { querySelector: () => null } };
ctx.window = ctx; ctx.globalThis = ctx; vm.createContext(ctx);
for (const f of ["model.js", "engine.js", "learn/js/tb.js"]) vm.runInContext(fs.readFileSync(path.join(docs, f), "utf8"), ctx, { filename: f });
const { Engine: E, TB } = ctx, V = E.config.vocab_size;
const { question, chosen, rejected, stacks } = JSON.parse(process.argv[2]);
function logp(model, a) {
  const P = E.encode(E.formatPrompt(question)).length, ids = E.encode(E.formatPrompt(question) + " " + a + "<|end|>"), T = ids.length - 1;
  const { all } = TB.forward(ids.slice(0, T), { model, allLogits: true }); let s = 0;
  for (let t = P - 1; t < T; t++) { const r = all.subarray(t * V, (t + 1) * V); let mx = -Infinity; for (const v of r) mx = Math.max(mx, v); let z = 0; for (const v of r) z += Math.exp(v - mx); s += r[ids[t + 1]] - mx - Math.log(z); }
  return s;
}
const lp = {}; for (const m of ["sft", "aligned"]) lp[m] = [logp(m, chosen), logp(m, rejected)];
const stacked = stacks.map(b => TB.greedy(question, { blocks: b }).text);
let params = 0; for (const a of Object.values(E.weights("aligned"))) params += a.length;
process.stdout.write(JSON.stringify({ lp, stacked, params }));
