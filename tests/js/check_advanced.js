// Run by tests/test_inference.py: the advanced lab's speculative decoding and RoPE, in JavaScript, as JSON.
const fs = require("fs"), path = require("path"), vm = require("vm");
const docs = path.join(__dirname, "..", "..", "docs");
const ctx = { console, TextEncoder, TextDecoder, atob: s => Buffer.from(s, "base64").toString("binary") };
ctx.window = ctx; ctx.globalThis = ctx;
vm.createContext(ctx);
for (const f of ["model.js", "engine.js", "model_nano.js", "advanced.js"]) vm.runInContext(fs.readFileSync(path.join(docs, f), "utf8"), ctx, { filename: f });
const c = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
const E = ctx.Engine, EN = ctx.createEngine(ctx.MODEL_NANO), A = ctx.Advanced;
const spec = c.prompts.map(p => { const r = A.speculative(EN, "nano", E, "base", E.encode(p), 30, 4); return { tokens: r.tokens, passes: r.passes, accepted: r.accepted }; });
const rope = c.rope.map(([v, pos]) => A.ropeVec(v, pos));
process.stdout.write(JSON.stringify({ spec, rope, kv: A.kvBytes(80, 8, 128, 8192) }));
