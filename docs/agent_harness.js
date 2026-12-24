/* The six parts of an agent harness (Raschka, "Components of a Coding Agent", 2026) around the tool-use model of
   stage 12, in JavaScript: the same logic as transparent_transformer/agent_harness.py, line for line, so the browser
   runs exactly what Python runs (tests/test_agent_harness.py compares them turn by turn).
   Needs docs/engine.js (Engine) and docs/agent.js (ToolAgent).
     const s = AgentHarness.session(Engine, ToolAgent, { off: ["memory"] });  s.ask("And in Celsius?") -> turn  */
(function (root) {
  "use strict";
  const PARTS = ["context", "cache", "tools", "compact", "memory", "subagents"];
  const DEMO = ["What is the weather in LA right now?", "What about Tokio?", "And in Celsius?", "Is it warmer in Paris or Cairo right now?"];
  const ALIASES = { "LA": "Los Angeles", "L.A.": "Los Angeles", "NYC": "New York", "SF": "San Francisco", "DC": "Washington",
                    "Vegas": "Las Vegas", "Philly": "Philadelphia", "BA": "Buenos Aires", "CDMX": "Mexico City" };   // = harness.ALIASES
  const NAME = "([A-Z][A-Za-z]*(?: [A-Z][A-Za-z]*)*)";
  const CMP = new RegExp(`\\b(warmer|colder|hotter|cooler)\\b.*?\\bin ${NAME} or (?:in )?${NAME}`);
  const ABOUT = new RegExp(`^(?:[Ww]hat|[Hh]ow) about ${NAME}\\s*\\??$`);
  const reEsc = s => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

  function expandAliases(q) {                                  // 1. context
    for (const [s, full] of Object.entries(ALIASES)) q = q.replace(new RegExp(`(?<![\\w.])${reEsc(s)}(?![\\w])`, "g"), full);
    return q;
  }
  function rewriteFollowup(q, mem) {                           // 5. memory
    if (/\bcelsius\b/i.test(q) && !/\d/.test(q) && mem.f !== null && mem.f !== undefined) return `What is ${mem.f} F in Celsius?`;
    const m = q.trim().match(ABOUT);
    if (m && mem.task === "weather") return `What is the weather in ${m[1]} right now?`;
    return q;
  }
  const lcp = (a, b) => { let n = 0; while (n < Math.min(a.length, b.length) && a[n] === b[n]) n++; return n; };

  function session(E, A, opts = {}) {
    const off = new Set(opts.off || []), on = p => !off.has(p), model = opts.model || "tools", CTX = E.config.context_length;
    const END = E.encode("<|end|>")[0];
    const S = { memory: { task: null, city: null, f: null }, transcript: [], history: "", cache: { ids: [] } };

    function call(prompt, cache) {                             // one model call; forward passes counted with and without a cache
      const ids = E.encode(prompt), steps = E.generate(model, ids, { temperature: 0, maxNew: 32 });
      const gen = steps.map(s => s.id).filter(id => id !== END);
      let plain = 0, cached = 0;
      const windows = [];
      for (let k = 0; k < steps.length; k++) {
        const w = ids.concat(gen.slice(0, k)).slice(-CTX), keep = lcp(w, cache.ids);
        plain += w.length; cached += w.length - keep;          // 2. cache: only positions after the shared prefix
        windows.push({ n: w.length, reused: keep });
        cache.ids = w;
      }
      return { prompt, ids, n_prompt: ids.length, reply: E.textOf(steps), plain, cached, windows, gen: steps };
    }

    function agent(question, prefix, cache, allowed = Object.keys(A.TOOLS), maxSteps = 3) {
      const transcript = [], steps = [];
      for (let n = 0; n <= maxSteps; n++) {
        const c = call(prefix + A.buildPrompt(question, transcript), cache), p = A.parse(c.reply);
        c.kind = p.kind; steps.push(c);
        if (p.kind !== "tool") return { answer: c.reply, steps };
        let arg = p.arg, callText = c.reply;
        c.checks = [];
        if (on("tools")) {                                     // 3. the tool gate
          const fixed = A.repairArgument(question, arg);
          c.checks.push(["argument copied from the question", fixed === arg ? "yes" : `no: "${arg}" → "${fixed}"`]);
          if (fixed !== arg) { c.repaired_from = arg; arg = fixed; callText = `<tool>${p.name} ${fixed}</tool>`; }
          const ok = allowed.includes(p.name);
          c.checks.push([`tool "${p.name}" allowed here`, ok ? "yes" : "no"]);
          c.result = ok ? A.TOOLS[p.name](arg) : `error: tool ${p.name} is not allowed here`;
        } else {
          c.result = A.TOOLS[p.name] ? A.TOOLS[p.name](arg) : `error: no tool named ${p.name}. tools: ${Object.keys(A.TOOLS).join(", ")}`;
        }
        c.tool = p.name; c.arg = arg;
        transcript.push([callText, c.result]);
      }
      return { answer: "", steps };
    }

    function ask(question) {
      const turn = { question, rewrites: [] };
      let q = question;
      if (on("context") && expandAliases(q) !== q) { q = expandAliases(q); turn.rewrites.push(["context", q]); }
      if (on("memory") && rewriteFollowup(q, S.memory) !== q) { q = rewriteFollowup(q, S.memory); turn.rewrites.push(["memory", q]); }
      turn.asked = q;
      const m = on("subagents") ? q.match(CMP) : null;
      if (m) {                                                 // 6. two bounded subagents, compared in code
        const word = m[1], subs = [m[2], m[3]].map(city => {
          const r = agent(`What is the weather in ${city} right now?`, "", { ids: [] }, ["weather"], 2);
          const s = r.steps.find(s => s.tool === "weather" && /^\d/.test(s.result));
          return Object.assign({ city, degrees: s ? parseInt(s.result, 10) : null }, r);
        });
        turn.subagents = subs; turn.steps = subs.flatMap(r => r.steps);
        const [a, b] = subs;
        if (a.degrees === null || b.degrees === null) turn.answer = "I could not get the weather for " + subs.filter(s => s.degrees === null).map(s => s.city).join(" and ") + ".";
        else if (a.degrees === b.degrees) turn.answer = `It is ${a.degrees} degrees in both ${a.city} and ${b.city}.`;
        else { const [hi, lo] = ((a.degrees > b.degrees) === (word === "warmer" || word === "hotter")) ? [a, b] : [b, a];
               turn.answer = `${hi.city} is ${word}: ${hi.degrees} degrees, against ${lo.degrees} in ${lo.city}.`; }
        const w = subs.reduce((x, y) => ((y.degrees ?? -999) > (x.degrees ?? -999) ? y : x));
        S.memory = { task: "weather", city: w.city, f: w.degrees };
      } else {
        const prefix = on("compact") ? "" : S.history;          // 4. compact
        turn.prefixTokens = prefix ? E.encode(prefix).length : 0;
        const r = agent(q, prefix, S.cache);
        turn.answer = r.answer; turn.steps = r.steps;
        for (const s of r.steps) {                             // 5. memory
          if (s.tool === "weather" && /^\d/.test(s.result)) S.memory = { task: "weather", city: s.arg, f: parseInt(s.result, 10) };
          else if (s.tool === "celsius") S.memory = { task: "celsius", city: S.memory.city, f: /^-?\d+$/.test(s.arg) ? parseInt(s.arg, 10) : null };
        }
        S.history += r.steps[r.steps.length - 1].prompt.slice(prefix.length) + " " + r.answer + "<|end|>";
      }
      turn.memory = Object.assign({}, S.memory);
      turn.plain = turn.steps.reduce((a, s) => a + s.plain, 0);
      turn.cached = turn.steps.reduce((a, s) => a + s.cached, 0);
      turn.max_prompt = Math.max(...turn.steps.map(s => s.n_prompt));
      S.transcript.push(turn);
      return turn;
    }
    return { ask, state: S, on };
  }

  const api = { PARTS, DEMO, ALIASES, expandAliases, rewriteFollowup, session };
  root.AgentHarness = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})(typeof window !== "undefined" ? window : globalThis);
