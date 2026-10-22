/* The tool-use agent of stage 12, in JavaScript: the same prompt builder, parser, tools and loop as
   transparent_transformer/tool_use.py, so the browser runs exactly what Python runs (tests/js/check_agent.js). */
(function (root) {
  "use strict";
  const SKIES = ["sunny", "cloudy", "rainy", "windy", "foggy", "clear", "snowy", "stormy"];

  function weather(city) {                                   // canned and different for every city, as offline_weather()
    let h = 0;
    [...city].forEach((ch, i) => { h += ch.codePointAt(0) * (i + 1); });
    return `${35 + (h % 70)} degrees, ${SKIES[h % SKIES.length]}`;
  }
  function celsius(f) {
    if (!/^-?\d{1,3}$/.test(f.trim())) return "error: give a whole number";
    return `${Math.round((parseInt(f, 10) - 32) * 5 / 9)} C`;
  }
  const TOOLS = { weather, celsius };

  function buildPrompt(question, transcript = []) {          // the ONLY place prompts are made
    let s = `<|user|>${question}<|assistant|>`;
    for (const [call, result] of transcript) s += ` ${call}<|end|><|user|>result: ${result}<|assistant|>`;
    return s;
  }
  const CALL = /^<tool>([a-z]+) ([^<>]{1,40})<\/tool>$/;
  function parse(reply) {
    reply = reply.trim();
    if (reply.startsWith("<")) {
      const m = reply.match(CALL);
      return m ? { kind: "tool", name: m[1], arg: m[2].trim() } : { kind: "malformed", text: reply };
    }
    return { kind: "final", text: reply };
  }

  function editDistance(a, b) {                              // as harness.edit_distance: swapped neighbours cost 1
    const d = Array.from({ length: a.length + 1 }, (_, i) => Array.from({ length: b.length + 1 }, (_, j) => (i * j ? 0 : i + j)));
    for (let i = 1; i <= a.length; i++) for (let j = 1; j <= b.length; j++) {
      d[i][j] = Math.min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (a[i - 1] !== b[j - 1] ? 1 : 0));
      if (i > 1 && j > 1 && a[i - 1] === b[j - 2] && a[i - 2] === b[j - 1]) d[i][j] = Math.min(d[i][j], d[i - 2][j - 2] + 1);
    }
    return d[a.length][b.length];
  }
  function repairArgument(question, arg) {                   // the argument check: names and numbers from the question only
    const words = (question.match(/[A-Za-z]+|-?\d+/g) || []).slice(1), cands = []; let run = [];
    for (const w of words.concat([""])) {
      if (/^[A-Z]/.test(w)) { run.push(w); continue; }
      if (run.length) { cands.push(run.join(" ")); run = []; }
      if (/^-?\d+$/.test(w)) cands.push(w);
    }
    if (!cands.length || cands.includes(arg)) return arg;
    let best = cands[0], bv = Infinity;
    for (const c of cands) { const v = editDistance(arg.toLowerCase(), c.toLowerCase()) / Math.max(arg.length, c.length); if (v < bv) { bv = v; best = c; } }
    return best;
  }

  function runAgent(E, model, question, maxSteps = 3, numPredict = 32, repair = false) {
    const transcript = [], steps = [];
    for (let n = 0; n <= maxSteps; n++) {
      const prompt = buildPrompt(question, transcript), ids = E.encode(prompt);
      const gen = E.generate(model, ids, { temperature: 0, maxNew: numPredict });
      const reply = E.textOf(gen), p = parse(reply);
      const step = { prompt, ids, gen, reply, kind: p.kind };
      steps.push(step);
      if (p.kind !== "tool") return { answer: reply, steps, ok: p.kind === "final" };
      let arg = p.arg, call = reply;
      if (repair && repairArgument(question, arg) !== arg) { step.repairedFrom = arg; arg = repairArgument(question, arg); call = `<tool>${p.name} ${arg}</tool>`; }
      step.tool = p.name; step.arg = arg;
      step.result = TOOLS[p.name] ? TOOLS[p.name](arg) : `error: no tool named ${p.name}. tools: ${Object.keys(TOOLS).join(", ")}`;
      transcript.push([call, step.result]);
    }
    return { answer: "", steps, ok: false };
  }

  const api = { SKIES, TOOLS, weather, celsius, buildPrompt, parse, runAgent, repairArgument, editDistance };
  root.ToolAgent = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})(typeof window !== "undefined" ? window : globalThis);
