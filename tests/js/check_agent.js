// Run by tests/test_tool_use.py: the browser's agent (docs/agent.js on docs/engine.js) on the questions given,
// printed as JSON so Python can compare it with transparent_transformer/tool_use.py, step by step.
const fs = require("fs"), path = require("path"), vm = require("vm");
const docs = path.join(__dirname, "..", "..", "docs");
const ctx = { console, TextEncoder, TextDecoder, atob: s => Buffer.from(s, "base64").toString("binary") };
ctx.window = ctx; ctx.globalThis = ctx;
vm.createContext(ctx);
for (const f of ["model.js", "engine.js", "agent.js"]) vm.runInContext(fs.readFileSync(path.join(docs, f), "utf8"), ctx, { filename: f });
const { questions, model } = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
const out = questions.flatMap(q => [false, true]).map((repair, i) => {
  const q = questions[Math.floor(i / 2)], r = ctx.ToolAgent.runAgent(ctx.Engine, model, q, 3, 32, repair);
  return { answer: r.answer, steps: r.steps.map(s => ({ reply: s.reply, kind: s.kind, tool: s.tool, arg: s.arg, result: s.result, prompt: s.prompt })) };
});
out.push({ repair: [["What is the weather like in Pasadena today?", "Pasa"], ["How many Celsius is 5 F?", "50"], ["Is it cold in Long Beach right now?", "B Phoenix"]].map(([q, a]) => ctx.ToolAgent.repairArgument(q, a)),
           weather: ["Torrance", "Long Beach", "Zürich"].map(ctx.ToolAgent.weather), celsius: ["212", "-40", "77", "x"].map(ctx.ToolAgent.celsius) });
process.stdout.write(JSON.stringify(out));
