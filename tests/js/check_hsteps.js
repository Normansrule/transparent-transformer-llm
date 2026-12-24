// Run by tests/test_harness_steps.py: the browser twin (web/public/js/hsteps.js on docs/engine.js, agent.js and
// agent_harness.js) recomputes every record of transparent_transformer/harness_steps.py and prints it as JSON.
const fs = require("fs"), path = require("path"), vm = require("vm");
const root = path.join(__dirname, "..", "..");
const ctx = { console, TextEncoder, TextDecoder, atob: s => Buffer.from(s, "base64").toString("binary") };
ctx.window = ctx; ctx.globalThis = ctx;
vm.createContext(ctx);
for (const f of ["docs/model.js", "docs/engine.js", "docs/agent.js", "docs/agent_harness.js", "web/public/js/hsteps.js"]) vm.runInContext(fs.readFileSync(path.join(root, f), "utf8"), ctx, { filename: f });
const REC = JSON.parse(fs.readFileSync(path.join(root, "artifacts", "harness_steps.json"), "utf8"));
const E = ctx.Engine, A = ctx.ToolAgent, H = ctx.AgentHarness, S = ctx.HSTEPS;
const temps = Object.keys(REC.retries).map(Number).sort((a, b) => a - b), cities = REC.retries[temps[0]].rows.map(r => r.city);
const out = {
  turn: S.turn(E, A, REC.question),
  prefixes: S.prefixes(E, A, REC.question, REC.prefixes.map(p => p.prefix)),
  chat: S.conversation(E, A, H, REC.chat.raw.map(t => t.question)),
  retries: S.retries(E, A, cities, temps, REC.retries[temps[0]].rows[0].drafts.length),
};
process.stdout.write(JSON.stringify(out));
