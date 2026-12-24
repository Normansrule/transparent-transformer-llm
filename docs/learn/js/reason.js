/* The lamp task of the Reasoning models lesson, in JavaScript: the same prompt, target and greedy loop as
   transparent_transformer/reasoning.py, run on trainer.js's Model. The page build and the browser use this file. */
(function (root) {
  "use strict";
  const VOCAB = "01:,=.", END = VOCAB.indexOf(".");
  const enc = s => Array.from(s, c => VOCAB.indexOf(c)), dec = ids => ids.map(i => VOCAB[i]).join("");
  const prompt = (presses, style) => presses + (style === "working" ? ":" : "=");
  function solve(presses) { const run = []; let s = 0; for (const c of presses) { s = (s + +c) % 2; run.push(s); } return { run, answer: s }; }
  function softmax(l) { let m = -Infinity; for (const v of l) if (v > m) m = v; const e = Array.from(l, v => Math.exp(v - m)), z = e.reduce((a, b) => a + b, 0); return e.map(v => v / z); }
  // greedy writing, one forward pass per token; returns each token with its chance
  function think(model, presses, style, maxNew = 30) {
    const ids = enc(prompt(presses, style)), out = [];
    for (let i = 0; i < maxNew && ids.length < model.cfg.context_length; i++) {
      const lg = model.lastLogits(ids); let b = 0; for (let j = 1; j < lg.length; j++) if (lg[j] > lg[b]) b = j;
      out.push({ id: b, ch: VOCAB[b], p: softmax(lg)[b] }); ids.push(b);
      if (b === END) break;
    }
    return out;
  }
  // sampled writing at a temperature, with trainer.js's sampleNext and a seeded random number generator r
  function sample(model, presses, temperature, r, maxNew = 26) {
    const ids = enc(prompt(presses, "working")), out = [];
    for (let i = 0; i < maxNew && ids.length < model.cfg.context_length; i++) {
      const lg = model.lastLogits(ids), b = root.Trainer.sampleNext(lg, { temperature }, r);
      out.push({ id: b, ch: VOCAB[b], p: softmax(Array.from(lg, v => v / temperature))[b] }); ids.push(b);
      if (b === END) break;
    }
    return out;
  }
  const thinks = w => !w.startsWith("=");
  // one GRPO group: G sampled answers to one list, each scored 1 or 0, and its advantage (reward minus the group's
  // mean, over the group's standard deviation), as grpo.py's grpo_step
  function group(model, presses, G, temperature, r) {
    const ws = Array.from({ length: G }, () => wrote(sample(model, presses, temperature, r)));
    const rw = ws.map(w => (right(presses, "working", w) ? 1 : 0)), mean = rw.reduce((a, b) => a + b, 0) / G;
    const std = Math.sqrt(rw.reduce((a, v) => a + (v - mean) ** 2, 0) / G);
    return { mean, std, rows: ws.map((w, i) => ({ w, r: rw[i], think: thinks(w), adv: std > 0 ? (rw[i] - mean) / (std + 1e-6) : 0 })) };
  }
  // test-time compute (test_time.py): does every step of the working hold; the most common answer (a tie goes to
  // the one seen first; unreadable answers do not vote); the first try whose working checks, else the vote
  function checks(presses, w) {
    if (!w.includes("=") || !w.endsWith(".")) return false;
    const i = w.indexOf("="), work = w.slice(0, i), ans = w.slice(i + 1, -1), states = work ? work.split(",") : [];
    if (states.length !== presses.length) return false;
    let lamp = 0;
    for (let j = 0; j < presses.length; j++) { if (states[j] !== String((lamp + +presses[j]) % 2)) return false; lamp = +states[j]; }
    return ans === String(lamp);
  }
  function vote(presses, tries) {
    const as = tries.map(w => answerOf(prompt(presses, "working") + w)).filter(a => a !== null);
    if (!as.length) return null;
    const n = {}; as.forEach(a => (n[a] = (n[a] || 0) + 1));
    return as.reduce((b, a) => (n[a] > n[b] ? a : b), as[0]);
  }
  function bestOf(presses, tries) {
    for (const w of tries) if (checks(presses, w)) return answerOf(prompt(presses, "working") + w);
    return vote(presses, tries);
  }
  // process reward model (prm.py): where the PRM gives a verdict in a written answer, and whether it should be good.
  // Each step on its own: a state is good if it follows from the state written before it (the lamp starts off) and
  // its press; the answer is good if there is one state per press and it repeats the last one.
  function labels(presses, w) {
    if (!w.includes("=")) return [];
    const eq = w.indexOf("="), out = []; let prev = 0, j = 0;
    for (let i = 0; i < eq; i++) if (w[i] === "0" || w[i] === "1") { out.push([i, j < presses.length && +w[i] === (prev + +presses[j]) % 2 ? 1 : 0]); prev = +w[i]; j++; }
    if (eq + 1 < w.length && (w[eq + 1] === "0" || w[eq + 1] === "1")) out.push([eq + 1, j === presses.length && +w[eq + 1] === prev ? 1 : 0]);
    return out;
  }
  // the PRM's chance that each labelled step is good: one forward pass, softmax over the tokens 1 and 0 there
  function prmScores(model, presses, w) {
    const at = labels(presses, w);
    if (!at.length) return [];
    const p = prompt(presses, "working").length, ids = enc(prompt(presses, "working") + w), V = VOCAB.length, G = VOCAB.indexOf("1"), B = VOCAB.indexOf("0");
    const lg = model.forward(Int32Array.from(ids), 1, ids.length, false);
    return at.map(([i, good]) => ({ i, good, p: 1 / (1 + Math.exp(lg[(p + i) * V + B] - lg[(p + i) * V + G])) }));
  }
  const prmScore = (model, presses, w) => { const s = prmScores(model, presses, w); return s.length ? Math.min(...s.map(x => x.p)) : 0; };
  function prmPick(model, presses, tries) { const sc = tries.map(w => prmScore(model, presses, w)); let b = 0; sc.forEach((v, i) => { if (v > sc[b]) b = i; }); return answerOf(prompt(presses, "working") + tries[b]); }
  function answerOf(text) { const parts = text.split("="), last = parts[parts.length - 1]; return parts.length < 2 || !last.includes(".") ? null : last.split(".")[0]; }
  const wrote = steps => steps.map(s => s.ch).join("");
  const right = (presses, style, w) => answerOf(prompt(presses, style) + w) === String(solve(presses).answer);
  root.REASON = { VOCAB, enc, dec, prompt, solve, think, sample, thinks, group, checks, vote, bestOf, answerOf, wrote, right, labels, prmScores, prmScore, prmPick };
})(typeof window !== "undefined" ? window : globalThis);
