/* Every step of a harness: the browser twin of transparent_transformer/harness_steps.py. window.HSTEPS.
   segments(q, transcript, prefix)   build_prompt's text cut by where each piece came from
   labelled(E, segs)                 its token ids, each with its source (special, question, call, harness, result)
   write(E, w, ids, maxNew)          greedy writing that keeps every token's chance and the five best candidates
   turn(E, A, q)                     the agent loop, greedy, with labelled prompts, the parse, the tool's arithmetic
                                     and the positions a key/value cache saves
   prefixes(E, A, q, items)          text in front of the template ("system prompt"): its tokens and the first reply
   conversation(E, A, H, qs, strat)  agent_harness sessions with parts switched off, one per way of filling the window
   retries(E, A, cities, temps, n)   seeded drafts of the first call at a temperature, each checked by the harness
   Loaded by the lesson in the page and by its build (Node), which checks every number against artifacts/harness_steps.json. */
(function (root) {
  "use strict";
  const SKIES = ["sunny", "cloudy", "rainy", "windy", "foggy", "clear", "snowy", "stormy"];
  const MAX_NEW = 32;
  const STRATEGIES = { raw: ["tools", "cache"], fresh: ["tools", "cache", "compact"], memory: ["tools", "cache", "compact", "memory"] };

  function segments(question, transcript = [], prefix = "") {
    const s = prefix ? [[prefix, "prefix"]] : [];
    s.push(["<|user|>", "special"], [question, "question"], ["<|assistant|>", "special"]);
    for (const [call, result] of transcript)
      s.push([" " + call, "call"], ["<|end|>", "special"], ["<|user|>", "special"], ["result:", "harness"], [" " + result, "result"], ["<|assistant|>", "special"]);
    return s;
  }
  function labelled(E, segs) {
    const out = [];
    for (const [text, role] of segs) for (const id of E.encode(text)) out.push({ id, piece: E.piece(id), role });
    const whole = E.encode(segs.map(s => s[0]).join(""));
    if (whole.length !== out.length || whole.some((v, i) => v !== out[i].id)) throw new Error("segments must encode like the whole prompt");
    return out;
  }
  function softmax(l) { let m = -Infinity; for (const v of l) if (v > m) m = v; const e = Array.from(l, v => Math.exp(v - m)); let z = 0; for (const v of e) z += v; return e.map(v => v / z); }

  function write(E, w, ids, maxNew = MAX_NEW) {
    const END = E.encode("<|end|>")[0], CTX = E.config.context_length, seq = ids.slice(), out = [];
    for (let n = 0; n < maxNew; n++) {
      const win = seq.slice(-CTX), p = softmax(E.forward(w, win, false).logits);
      const order = p.map((_, i) => i).sort((a, b) => p[b] - p[a]), best = order[0];
      out.push({ id: best, piece: best === END ? "<|end|>" : E.piece(best), p: p[best], window: win.length, top: order.slice(0, 5).map(i => ({ id: i, p: p[i] })) });
      if (best === END) break;
      seq.push(best);
    }
    return out;
  }
  const textOf = (E, steps) => { const END = E.encode("<|end|>")[0]; return E.decode(steps.filter(s => s.id !== END).map(s => s.id)).trim(); };
  const lcp = (a, b) => { let n = 0; while (n < Math.min(a.length, b.length) && a[n] === b[n]) n++; return n; };

  function toolMath(city) {
    const terms = Array.from(city).map((ch, i) => ({ ch, cp: ch.codePointAt(0), k: i + 1, v: ch.codePointAt(0) * (i + 1) }));
    const h = terms.reduce((s, t) => s + t.v, 0);
    return { city, terms, h, t: 35 + h % 70, sky_i: h % SKIES.length, sky: SKIES[h % SKIES.length], result: `${35 + h % 70} degrees, ${SKIES[h % SKIES.length]}` };
  }

  function turn(E, A, question, o = {}) {
    const w = E.weights(o.model || "tools"), CTX = E.config.context_length, END = E.encode("<|end|>")[0];
    const transcript = [], calls = []; let cache = [];
    for (let n = 0; n <= (o.maxSteps ?? 3); n++) {
      const segs = segments(question, transcript), lab = labelled(E, segs), ids = lab.map(t => t.id);
      const steps = write(E, w, ids), reply = textOf(E, steps), p = A.parse(reply);
      const gen = steps.filter(s => s.id !== END).map(s => s.id); let plain = 0, cached = 0;
      for (let k = 0; k < steps.length; k++) { const win = ids.concat(gen.slice(0, k)).slice(-CTX); plain += win.length; cached += win.length - lcp(win, cache); cache = win; }
      const c = { prompt: segs.map(s => s[0]).join(""), tokens: lab, steps, reply, kind: p.kind, plain, cached };
      calls.push(c);
      if (p.kind !== "tool") break;
      c.tool = p.name; c.arg = p.arg; c.result = A.TOOLS[p.name](p.arg); c.math = p.name === "weather" ? toolMath(p.arg) : null;
      transcript.push([reply, c.result]);
    }
    return { question, calls, answer: calls[calls.length - 1].reply, plain: calls.reduce((s, c) => s + c.plain, 0), cached: calls.reduce((s, c) => s + c.cached, 0) };
  }

  function prefixes(E, A, question, items) {
    const w = E.weights("tools");
    return items.map(pre => {
      const ids = E.encode(pre + A.buildPrompt(question)), reply = textOf(E, write(E, w, ids)), p = A.parse(reply);
      return { prefix: pre, n: ids.length, n_prefix: pre ? E.encode(pre).length : 0, reply, kind: p.kind, arg: p.kind === "tool" ? p.arg : null, ok: p.kind === "tool" && p.arg === "Los Angeles" };
    });
  }

  function conversation(E, A, H, questions, strategies = STRATEGIES) {
    const out = {};
    for (const [key, on] of Object.entries(strategies)) {
      const s = H.session(E, A, { off: H.PARTS.filter(p => !on.includes(p)) });
      out[key] = questions.map(q => { const t = s.ask(q); return { question: q, asked: t.asked, answer: t.answer, calls: t.steps.map(st => ({ n: st.n_prompt, prompt: st.prompt, reply: st.reply, kind: st.kind })), memory: t.memory }; });
    }
    return out;
  }

  function rng(seed) { let a = seed >>> 0; return () => { a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }
  function draft(E, w, ids, T, seed, maxNew = MAX_NEW) {
    const rand = rng(seed), END = E.encode("<|end|>")[0], CTX = E.config.context_length, seq = ids.slice(), out = [];
    for (let n = 0; n < maxNew; n++) {
      const s = E.sampleNext(E.forward(w, seq.slice(-CTX), false).logits, { temperature: T }, rand);
      out.push(s.id); if (s.id === END) break; seq.push(s.id);
    }
    return out;
  }
  function checkDraft(A, question, reply) {
    const p = A.parse(reply);
    if (p.kind !== "tool") return { kind: p.kind, ok: false, why: p.kind === "malformed" ? "does not parse as a tool call" : "no tool call" };
    if (!A.TOOLS[p.name]) return { kind: p.kind, ok: false, why: `no tool named ${p.name}` };
    if (A.repairArgument(question, p.arg) !== p.arg) return { kind: p.kind, ok: false, why: `argument "${p.arg}" is not in the question`, fixable: true };
    return { kind: p.kind, ok: true, why: "ok" };
  }
  function retries(E, A, cities, temps, tries) {
    const w = E.weights("tools"), out = {};
    for (const T of temps) {
      const rows = cities.map(c => {
        const q = `What is the weather in ${c}?`, ids = E.encode(A.buildPrompt(q)), drafts = [];
        for (let a = 0; a < tries; a++) { const ids2 = draft(E, w, ids, T, a + 1), reply = E.decode(ids2.filter(i => i !== E.encode("<|end|>")[0])).trim(); drafts.push(Object.assign({ ids: ids2, reply }, checkDraft(A, q, reply))); }
        const g = textOf(E, write(E, w, ids));
        return { city: c, drafts, greedy: g, greedy_ok: checkDraft(A, q, g).ok };
      });
      const within = [], repaired = [];
      for (let k = 1; k <= tries; k++) {
        within.push(rows.filter(r => r.drafts.slice(0, k).some(d => d.ok)).length);
        repaired.push(rows.filter(r => r.drafts.slice(0, k).some(d => d.ok || d.fixable)).length);
      }
      out[String(T)] = { rows, within, repaired, drafts_ok: rows.reduce((s, r) => s + r.drafts.filter(d => d.ok).length, 0), drafts: rows.length * tries, greedy_ok: rows.filter(r => r.greedy_ok).length };
    }
    return out;
  }

  root.HSTEPS = { SKIES, STRATEGIES, MAX_NEW, segments, labelled, write, textOf, toolMath, turn, prefixes, conversation, draft, checkDraft, retries, softmax };
})(typeof window !== "undefined" ? window : globalThis);
