/* Track F, lesson 6 (window.LEARN): the browser twin of transparent_transformer/classic_learn.py. The robot's commands,
   a perceptron and softmax regression that learn which job each asks for, and softmax regression from one word to the
   next: the smallest language model. tests/test_classic_learn.py checks both give the same weights and predictions. */
(function (root) {
  "use strict";
  const JOBS = ["charge", "dodge", "careful", "track"];
  const COMMANDS = [
    ["charge", "your battery is low so go to the charger"],
    ["charge", "head back to the charger now"],
    ["charge", "go and charge your battery"],
    ["charge", "the battery is almost empty"],
    ["charge", "find the charger before you run out"],
    ["charge", "you need power so go home to charge"],
    ["charge", "top up your battery at the pad"],
    ["charge", "drive to the charging pad"],
    ["charge", "plug in and charge for a while"],
    ["charge", "your power is running out"],
    ["charge", "charge up before the next job"],
    ["charge", "the charger is at the end of the hall"],
    ["charge", "go home and rest on the pad"],
    ["charge", "recharge your battery please"],
    ["charge", "low power so return to the charger"],
    ["charge", "you are almost out of power"],
    ["charge", "get some power from the charger"],
    ["charge", "the pad will fill your battery"],
    ["charge", "stop and charge now"],
    ["charge", "your battery needs a top up"],
    ["dodge", "the drone is coming so run"],
    ["dodge", "get away from the drone"],
    ["dodge", "run before the drone catches you"],
    ["dodge", "keep away from the drone"],
    ["dodge", "the drone is chasing you so move fast"],
    ["dodge", "hide from the drone behind the wall"],
    ["dodge", "do not let the drone catch you"],
    ["dodge", "escape from the drone now"],
    ["dodge", "the drone is close so run away"],
    ["dodge", "stay far from the drone"],
    ["dodge", "move away before it catches you"],
    ["dodge", "it is chasing you so get out"],
    ["dodge", "run to the far corner away from the drone"],
    ["dodge", "the drone wants to catch you"],
    ["dodge", "go fast the drone is behind you"],
    ["dodge", "keep running and do not stop"],
    ["dodge", "duck behind the wall so it cannot reach you"],
    ["dodge", "get out of its way"],
    ["dodge", "flee from the chasing drone"],
    ["dodge", "the drone is near so get away"],
    ["careful", "watch out for the pits"],
    ["careful", "the floor is slippery so go slowly"],
    ["careful", "careful there is a pit ahead"],
    ["careful", "do not fall into the pit"],
    ["careful", "go round the pits not over the bridge"],
    ["careful", "the bridge is slippery so take the long way"],
    ["careful", "slow down near the edge"],
    ["careful", "mind the pit on your left"],
    ["careful", "keep away from the edge of the bridge"],
    ["careful", "step slowly the floor is wet"],
    ["careful", "the pits are along the bridge"],
    ["careful", "take care you might slide"],
    ["careful", "stay off the slippery bridge"],
    ["careful", "you could slip into a pit"],
    ["careful", "go the safe way round"],
    ["careful", "be careful near the pits"],
    ["careful", "do not slide off the edge"],
    ["careful", "walk slowly and stay safe"],
    ["careful", "the floor slides so take care"],
    ["careful", "avoid the pits on the way"],
    ["track", "where is the drone hiding"],
    ["track", "find the hidden drone"],
    ["track", "listen for the drone and guess where it is"],
    ["track", "the drone is hiding somewhere in the yard"],
    ["track", "can you tell where the drone is"],
    ["track", "look for the drone in the yard"],
    ["track", "which cell is the drone in"],
    ["track", "track the drone as it moves"],
    ["track", "use the sensor to find the drone"],
    ["track", "the sensor says the drone is far"],
    ["track", "guess where the hidden drone went"],
    ["track", "keep a belief about the drone"],
    ["track", "how far away is the drone"],
    ["track", "search the yard for the drone"],
    ["track", "the reading says it is close"],
    ["track", "follow the drone with your sensor"],
    ["track", "where did the drone go"],
    ["track", "the drone moved so update your guess"],
    ["track", "work out where the drone is hiding"],
    ["track", "the hidden drone is near the wall"],
  ];
  const START = "<s>", END = "</s>";
  function rng(seed) { let a = seed >>> 0; return () => { a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }
  const words = text => text.toLowerCase().split(/\s+/).filter(Boolean);
  function split() {
    const train = [], test = [], seen = Object.fromEntries(JOBS.map(j => [j, 0]));
    for (const [job, text] of COMMANDS) { (seen[job] % 4 === 3 ? test : train).push([job, text]); seen[job]++; }
    return { train, test };
  }
  function vocabulary(rows) { const V = []; for (const [, t] of rows) for (const w of words(t)) if (!V.includes(w)) V.push(w); return V; }
  function bag(text, V) { const ws = new Set(words(text)); const out = []; V.forEach((w, i) => { if (ws.has(w)) out.push(i); }); return out; }
  function scores(W, b, ids) { const out = b.slice(); for (const i of ids) for (let k = 0; k < out.length; k++) out[k] += W[i][k]; return out; }
  function argmax(xs) { let m = 0; for (let i = 1; i < xs.length; i++) if (xs[i] > xs[m]) m = i; return m; }
  function softmax(z) { const m = Math.max(...z), e = z.map(v => Math.exp(v - m)); let s = 0; for (const v of e) s += v; return e.map(v => v / s); }
  function order(n, r) { const idx = Array.from({ length: n }, (_, i) => i); for (let i = n - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [idx[i], idx[j]] = [idx[j], idx[i]]; } return idx; }
  function accuracy(W, b, rows, V) { let n = 0; for (const [j, t] of rows) if (argmax(scores(W, b, bag(t, V))) === JOBS.indexOf(j)) n++; return n / rows.length; }

  // both classifiers step one command at a time, so a page can animate them; run(epochs) plays whole passes
  function classifier(kind = "softmax", { lr = 0.5, seed = 1 } = {}) {
    const { train, test } = split(), V = vocabulary(train), K = JOBS.length, r = rng(seed);
    const C = { V, W: V.map(() => Array(K).fill(0)), b: Array(K).fill(0), log: [], epoch: 0, i: 0, idx: order(train.length, r), mistakes: 0, loss: 0, last: null };
    C.step = () => {
      const [job, text] = train[C.idx[C.i]], ids = bag(text, V), y = JOBS.indexOf(job);
      if (kind === "perceptron") {
        const p = argmax(scores(C.W, C.b, ids));
        if (p !== y) { C.mistakes++; for (const i of ids) { C.W[i][y] += 1; C.W[i][p] -= 1; } C.b[y] += 1; C.b[p] -= 1; }
        C.last = { text, job, ids, guess: JOBS[p], wrong: p !== y };
      } else {
        const p = softmax(scores(C.W, C.b, ids));
        C.loss += -Math.log(p[y]) / train.length;
        for (let k = 0; k < K; k++) { const g = p[k] - (k === y ? 1 : 0); C.b[k] -= lr * g; for (const i of ids) C.W[i][k] -= lr * g; }
        C.last = { text, job, ids, p, guess: JOBS[argmax(p)], wrong: argmax(p) !== y };
      }
      if (++C.i === train.length) {
        C.log.push(kind === "perceptron" ? { mistakes: C.mistakes, train: accuracy(C.W, C.b, train, V), test: accuracy(C.W, C.b, test, V) } : { loss: C.loss, train: accuracy(C.W, C.b, train, V), test: accuracy(C.W, C.b, test, V) });
        C.epoch++; C.i = 0; C.mistakes = 0; C.loss = 0; C.idx = order(train.length, r);
      }
      return C.last;
    };
    C.run = epochs => { while (C.epoch < epochs) C.step(); return C; };
    C.predict = text => { const ids = bag(text, V), z = scores(C.W, C.b, ids); return { ids, z, p: softmax(z), job: JOBS[argmax(z)] }; };
    return C;
  }
  // the shuffle draws one order per epoch ahead of time; Python draws it at the start of each epoch: same draws, same order
  const perceptron = (epochs = 10, seed = 1) => classifier("perceptron", { seed }).run(epochs);
  const softmaxRegression = (epochs = 30, lr = 0.5, seed = 1) => classifier("softmax", { lr, seed }).run(epochs);

  const tokens = text => [START, ...words(text), END];
  function nextWord(epochs = 200, lr = 2) {
    const { train } = split(), V = [START, ...vocabulary(train), END], ix = new Map(V.map((w, i) => [w, i])), n = V.length;
    const count = V.map(() => Array(n).fill(0));
    for (const [, text] of train) { const t = tokens(text); for (let i = 0; i < t.length - 1; i++) count[ix.get(t[i])][ix.get(t[i + 1])]++; }
    let total = 0; for (const row of count) for (const c of row) total += c;
    const W = V.map(() => Array(n).fill(0)), log = [], snaps = [];
    for (let e = 0; e < epochs; e++) {
      let loss = 0;
      for (let a = 0; a < n; a++) {
        let na = 0; for (const c of count[a]) na += c;
        if (na === 0) continue;
        const p = softmax(W[a]);
        for (let k = 0; k < n; k++) if (count[a][k]) loss -= count[a][k] * Math.log(p[k]) / total;
        for (let k = 0; k < n; k++) W[a][k] -= lr * (p[k] - count[a][k] / na);
      }
      log.push(loss);
    }
    let best = 0;
    for (let a = 0; a < n; a++) { let na = 0; for (const c of count[a]) na += c; for (const c of count[a]) if (c) best -= c * Math.log(c / na) / total; }
    return { V, W, log, count, pairs: total, best };
  }
  function write(model, first, steps = 12) {
    const { V, W } = model, out = [first];
    for (let s = 0; s < steps; s++) { const w = V[argmax(softmax(W[V.indexOf(out[out.length - 1])]))]; if (w === END) break; out.push(w); }
    return out;
  }
  function sample(model, first, seed = 1, steps = 12) {
    const { V, W } = model, r = rng(seed), out = [first];
    for (let s = 0; s < steps; s++) {
      const p = softmax(W[V.indexOf(out[out.length - 1])]), u = r(); let acc = 0, k = 0;
      for (k = 0; k < V.length; k++) { acc += p[k]; if (u < acc) break; }
      if (k === V.length) k = V.length - 1;
      if (V[k] === END) break; out.push(V[k]);
    }
    return out;
  }

  const api = { JOBS, COMMANDS, START, END, rng, words, split, vocabulary, bag, scores, argmax, softmax, order, accuracy, classifier, perceptron, softmaxRegression, tokens, nextWord, write, sample };
  (typeof window !== "undefined" ? window : root).LEARN = api;
})(typeof globalThis !== "undefined" ? globalThis : this);
