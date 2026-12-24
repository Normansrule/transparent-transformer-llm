/* The journey's numbers: one question followed through the whole lesson model, as plain functions with no page in
   them, so the build (web/src/lib/data.js model()) and the browser run exactly the same code. Needs Engine, TB,
   Trainer, ToolAgent and AgentHarness on the same root.

   JOURNEY.input(q)          the question's UTF-8 bytes and the chat-template prompt
   JOURNEY.tokens(q)         [{ id, piece }] of the prompt (byte-pair encoding)
   JOURNEY.machine(q, set)   one pass with parts switched or restacked (TB.forward): top guesses, attention, MLP,
                             the stream after every step, and the greedy answer with the same settings
   JOURNEY.teacher(q, o)     one step per next(); JOURNEY.teach(q, o) runs 8. Plain gradient descent from the base model toward the aligned model's own answer, the
                             gradient's size at each stream point, the loss and what the model says after each step
   JOURNEY.versions(q)       base, SFT and aligned answers, and each one's first-token guesses
   JOURNEY.draw(q, tau, n)   the aligned model's first-token chances at temperature tau, and n seeded answers
   JOURNEY.turn(q)           the tool-use model inside the agent harness: each call, the tool's result, the answer */
(function (root) {
  "use strict";
  const E = () => root.Engine, TB = () => root.TB;
  const ROWS = ["embedding", "after attention 0", "after MLP 0", "after attention 1", "after MLP 1"];
  const norm = a => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * a[i]; return Math.sqrt(s); };

  function input(q) {
    const prompt = E().formatPrompt(q);
    return { q, prompt, bytes: Array.from(new TextEncoder().encode(q)) };
  }
  function tokens(q) { return E().encode(E().formatPrompt(q)).map(id => ({ id, piece: E().piece(id) })); }

  const DEFAULT = { model: "aligned", blocks: [0, 1], offHeads: [], act: "gelu", residual: true, norm: true };
  function opts(set) {
    const s = Object.assign({}, DEFAULT, set || {});
    return { model: s.model, blocks: s.blocks.slice(), offHeads: s.offHeads.slice(), act: s.act, noResidual: !s.residual, noNorm: !s.norm };
  }
  function machine(q, set, o = {}) {
    const ids = E().encode(E().formatPrompt(q)), op = opts(set), att = [], acts = [];
    const r = TB().forward(ids, Object.assign({}, op, { att, acts }));
    const out = { ids, top: r.top.slice(0, 5), att, acts, streams: r.streams.map(s => ({ name: s.name, last: Array.from(s.x.subarray((ids.length - 1) * r.D, ids.length * r.D)) })) };
    if (o.answer !== false) out.answer = TB().greedy(q, op).text;
    return out;
  }

  /** gradient descent on the answer tokens only, from the base model to the aligned model's own greedy answer.
      teacher() gives one step per next() call (for a page that draws between steps); teach() runs them all. */
  function teacher(q, o = {}) {
    const Eng = E(), Tr = root.Trainer, cfg = Object.assign({}, Eng.config), V = cfg.vocab_size;
    const lr = o.lr ?? 0.05, prompt = Eng.formatPrompt(q), P = Eng.encode(prompt).length, END = Eng.encode("<|end|>")[0];
    const goal = Eng.textOf(Eng.generate("aligned", Eng.encode(prompt), { temperature: 0 })).trim();
    const ids = Eng.encode(prompt + " " + goal + "<|end|>"), T = ids.length - 1;
    const m = new Tr.Model(cfg, Eng.weights(o.from || "base"));
    const say = () => Eng.decode(m.generate(Eng.encode(prompt), 24, { temperature: 0, stop: END })).trim();
    const pass = () => { m.keepStreamGrads = true; const lg = m.forward(Int32Array.from(ids.slice(0, T)), 1, T), c = TB().ce(lg, ids.slice(1), P - 1, V); return { c, G: m.backward(c.d) }; };
    let step = 0;
    function next() {                                       // measure at the current weights, then take one step
      const r = pass(), grads = m.streamGrads.map(g => norm(g)), said = say();
      const rec = { step, loss: r.c.loss, said, hit: said === goal, grads };
      for (const [name, p] of Object.entries(m.p)) { const g = r.G[name]; for (let i = 0; i < p.length; i++) p[i] -= lr * g[i]; }
      step++;
      return rec;
    }
    return { goal, lr, rows: ROWS, answerTokens: T - P + 1, next };
  }
  function teach(q, o = {}) {
    const t = teacher(q, o), log = [];
    for (let s = 0; s <= (o.steps ?? 8); s++) log.push(t.next());
    return { goal: t.goal, lr: t.lr, rows: ROWS, log, hit: log.findIndex(x => x.hit), answerTokens: t.answerTokens };
  }

  function versions(q) {
    const out = {};
    for (const name of ["base", "sft", "aligned"]) {
      const g = TB().greedy(q, { model: name }, name === "base" ? 40 : 24);
      out[name] = { text: g.text, first: g.first.map(x => ({ piece: x.piece, p: x.p })) };
    }
    return out;
  }

  function draw(q, tau, n = 4, seed0 = 0) {
    const Eng = E(), ids = Eng.encode(Eng.formatPrompt(q)), logits = Eng.logitsFor("aligned", ids), p = TB().softmax(logits, tau);
    const top = TB().top(p, 8);
    const answers = Array.from({ length: n }, (_, k) => ({ seed: seed0 + k, text: Eng.textOf(Eng.generate("aligned", ids, { temperature: tau, seed: seed0 + k, maxNew: 40 })) }));
    return { tau, top, answers, greedy: Eng.textOf(Eng.generate("aligned", ids, { temperature: 0 })) };
  }

  function turn(q) {
    const t = root.AgentHarness.session(E(), root.ToolAgent).ask(q);
    return { answer: t.answer, steps: t.steps.map(s => ({ reply: s.reply, tool: s.tool || null, arg: s.arg ?? null, result: s.result ?? null, kind: s.kind || null })) };
  }

  root.JOURNEY = { ROWS, DEFAULT, input, tokens, machine, teacher, teach, versions, draw, turn };
})(typeof window !== "undefined" ? window : globalThis);
