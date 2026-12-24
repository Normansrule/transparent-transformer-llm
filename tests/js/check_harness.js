// Run by tests/test_agent_harness.py: the browser's harness (docs/agent_harness.js on docs/engine.js and docs/agent.js)
// on the demo session, with every part on and with each part off, printed as JSON for Python to compare.
const fs = require("fs"), path = require("path"), vm = require("vm");
const docs = path.join(__dirname, "..", "..", "docs");
const ctx = { console, TextEncoder, TextDecoder, atob: s => Buffer.from(s, "base64").toString("binary") };
ctx.window = ctx; ctx.globalThis = ctx;
vm.createContext(ctx);
for (const f of ["model.js", "engine.js", "agent.js", "agent_harness.js"]) vm.runInContext(fs.readFileSync(path.join(docs, f), "utf8"), ctx, { filename: f });
const H = ctx.AgentHarness, out = {};
for (const off of [null, ...H.PARTS]) {
  const s = H.session(ctx.Engine, ctx.ToolAgent, { off: off ? [off] : [] });
  out[off || "all"] = H.DEMO.map(q => { const t = s.ask(q);
    return { question: t.question, rewrites: t.rewrites, asked: t.asked, answer: t.answer, memory: t.memory, plain: t.plain, cached: t.cached, max_prompt: t.max_prompt,
             steps: t.steps.map(x => ({ prompt: x.prompt, reply: x.reply, result: x.result, plain: x.plain, cached: x.cached })) }; });
}
process.stdout.write(JSON.stringify(out));
