// Run by tests/test_backprop_lesson.py: the backprop lesson's numbers from the browser trainer (docs/trainer.js) on the
// lesson model's aligned weights (docs/model.js via docs/engine.js), with the answer-only loss of web/public/js/tb.js.
const fs = require("fs"), path = require("path"), vm = require("vm");
const docs = path.join(__dirname, "..", "..", "docs");
const ctx = { console, TextEncoder, TextDecoder, atob: s => Buffer.from(s, "base64").toString("binary"), document: { querySelector: () => null } };
ctx.window = ctx; ctx.globalThis = ctx; vm.createContext(ctx);
for (const f of ["model.js", "engine.js", "trainer.js", "learn/js/tb.js"]) vm.runInContext(fs.readFileSync(path.join(docs, f), "utf8"), ctx, { filename: f });
const { Engine: E, Trainer: Tr, TB } = ctx, cfg = Object.assign({}, E.config), V = cfg.vocab_size;
const { question, answer, lr, steps } = JSON.parse(process.argv[2]);
const prompt = E.formatPrompt(question), P = E.encode(prompt).length, ids = E.encode(prompt + answer + "<|end|>"), T = ids.length - 1;
const m = new Tr.Model(cfg, E.weights("aligned"));
const pass = () => { const lg = m.forward(Int32Array.from(ids.slice(0, T)), 1, T), c = TB.ce(lg, ids.slice(1), P - 1, V); return { c, G: m.backward(c.d) }; };
const r = pass(), norms = {}; for (const [k, g] of Object.entries(r.G)) norms[k] = Math.sqrt(g.reduce((s, v) => s + v * v, 0));
const losses = [r.c.loss];
for (let s = 0; s < steps; s++) { const q = pass(); for (const [k, p] of Object.entries(m.p)) { const g = q.G[k]; for (let i = 0; i < p.length; i++) p[i] -= lr * g[i]; } losses.push(pass().c.loss); }
const said = E.decode(m.generate(E.encode(prompt), 24, { temperature: 0, stop: E.encode("<|end|>")[0] }));
process.stdout.write(JSON.stringify({ ids, P, norms, losses, said }));
