// Run by tests/test_parallel.py: web/public/js/parallel.js on docs/engine.js's weights. Prints, as JSON, whether the
// rewritten pass equals engine.js bit for bit, the split passes against it, the paged decoding, and the answers.
const fs = require("fs"), path = require("path"), vm = require("vm");
const root = path.join(__dirname, "..", "..");
const ctx = { console, TextEncoder, TextDecoder, atob: s => Buffer.from(s, "base64").toString("binary") };
ctx.window = ctx; ctx.globalThis = ctx;
vm.createContext(ctx);
for (const f of ["docs/model.js", "docs/engine.js", "web/public/js/parallel.js"]) vm.runInContext(fs.readFileSync(path.join(root, f), "utf8"), ctx, { filename: f });
const REC = JSON.parse(fs.readFileSync(path.join(root, "artifacts", "parallel.json"), "utf8"));
const E = ctx.Engine, P = ctx.PAR.make(E.config), w = E.weights("aligned"), END = E.encode("<|end|>")[0];
const q = E.encode(E.formatPrompt(REC.question)), base = E.forward(w, q, false).logits;
const maxd = (a, b) => { let m = 0; for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i])); return m; };
const same = (a, b) => a.length === b.length && a.every((v, i) => Object.is(v, b[i]));
const out = { plain_bitwise: same(P.forward(w, q), base), tp: [1, 2, 4].map(n => ({ workers: n, max_diff: maxd(P.forward(w, q, n), base), ids: P.greedy(w, q, END, 40, n) })) };
const pp = P.forwardPP(w, q, 1); out.pp_bitwise = same(pp.logits, base);
const d = P.decodePaged(w, q, END, 40);
let bit = true; d.logits.forEach((l, i) => { if (!same(l, E.forward(w, q.concat(d.ids.slice(0, i)), false).logits)) bit = false; });
out.kv = { ids: d.ids, bitwise: bit, table: d.table };
out.requests = REC.requests.map(r => { const ids = E.encode(E.formatPrompt(r.q)); return { prompt: ids.length, ids: E.generate("aligned", ids, { temperature: 0, maxNew: 40 }).map(s => s.id) }; });
process.stdout.write(JSON.stringify(out));
