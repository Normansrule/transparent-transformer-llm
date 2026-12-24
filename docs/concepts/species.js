/* Field guide page: the five jobs, the recall race (recorded, or retrained live in Web Workers with grad.js),
   the specimen cards, and the "which would you reach for" table. Measured numbers come from race_record.js
   (tools/record_race.js) and ../advanced_data.js (advanced chapter 8, artifacts/families_*.json). */
(function () {
  "use strict";
  const $ = s => document.querySelector(s), $$ = s => [...document.querySelectorAll(s)];
  const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const K = (t, el, display) => window.katex ? katex.render(t, el, { throwOnError: false, strict: "ignore", displayMode: !!display }) : (el.textContent = t);
  const G = window.Grad, REC = window.RACE_RECORD, ADV = window.ADV || {}, FAM = ADV.families || {};
  const pct = v => `${Math.round(v * 100)}%`;
  const ICON = {
    recall: '<path d="M10 3a7 7 0 1 0 4.2 12.6l4.6 4.6 1.4-1.4-4.6-4.6A7 7 0 0 0 10 3zm0 2a5 5 0 1 1 0 10 5 5 0 0 1 0-10z"/>',
    long: '<path d="M5 3h11l3 3v15H5zm2 2v14h10V7h-2V5zm2 4h6v1.6H9zm0 3.2h6v1.6H9zm0 3.2h4v1.6H9z"/>',
    cheap: '<path d="M7 2h10v2h2v3h2v2h-2v6h2v2h-2v3h-2v2H7v-2H5v-3H3v-2h2V9H3V7h2V4h2zm0 4v12h10V6zm3 3h4v6h-4z"/>',
    plan: '<path d="M5 3a3 3 0 0 1 1 5.8V12h7a3 3 0 0 0 3-3V8.2A3 3 0 1 1 18 8.2V9a5 5 0 0 1-5 5H6v1.2A3 3 0 1 1 4 15.2V8.8A3 3 0 0 1 5 3z"/>',
    act: '<path d="M14.7 6.3a4 4 0 0 0-5.1 4.9L3 17.8 6.2 21l6.6-6.6a4 4 0 0 0 4.9-5.1l-2.4 2.4-2.4-.6-.6-2.4z"/>',
    attention: '<path d="M12 5C6.5 5 2.7 9.6 2 12c.7 2.4 4.5 7 10 7s9.3-4.6 10-7c-.7-2.4-4.5-7-10-7zm0 3a4 4 0 1 1 0 8 4 4 0 0 1 0-8zm0 2.3a1.7 1.7 0 1 0 0 3.4 1.7 1.7 0 0 0 0-3.4z"/>',
    linear: '<path d="M4 6h16v2.2H4zm0 4.9h16v2.2H4zm0 4.9h16V18H4z"/>',
    ssm: '<path d="M2 13c2.5 0 2.5-5 5-5s2.5 8 5 8 2.5-8 5-8 2.5 5 5 5v2.4c-2.5 0-2.5-5-5-5s-2.5 8-5 8-2.5-8-5-8-2.5 5-5 5z"/>',
    hybrid: '<path d="M12 3a9 9 0 1 0 0 18zm0 2.2v13.6A6.8 6.8 0 0 1 12 5.2z"/>',
    moe: '<path d="M11 3h2v5.2l4.5 4.5H21v2h-4.3L12 10l-4.7 4.7H3v-2h3.5L11 8.2zm-7 14h4v4H4zm6 0h4v4h-4zm6 0h4v4h-4z"/>',
    diffusion: '<path d="M5 5h2v2H5zm4 0h2v2H9zm4 0h2v2h-2zm4 0h2v2h-2zM5 9h2v2H5zm8 0h2v2h-2zm-4 4h2v2H9zm8 0h2v2h-2zM5 17h14v2H5z"/>',
    memory: '<path d="M4 4h7a3 3 0 0 1 1 .2A3 3 0 0 1 13 4h7v15h-7a2 2 0 0 0-1 .3 2 2 0 0 0-1-.3H4zm2 2v11h5l.1-10.6L11 6zm7 0v11h5V6z"/>',
    beyond: '<path d="M12 2a10 10 0 1 0 0 20 10 10 0 0 0 0-20zm0 2a8 8 0 1 1 0 16 8 8 0 0 1 0-16zm4 4-5.5 2.5L8 16l5.5-2.5zm-4 2.8a1.2 1.2 0 1 1 0 2.4 1.2 1.2 0 0 1 0-2.4z"/>',
  };
  const svg = (k, cls = "") => `<svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true" class="${cls}">${ICON[k]}</svg>`;

  // ---------------------------------------------------------------------------------------------- the five jobs
  const JOBS = [
    ["recall", "Recall exactly", "Give back a number, a name or a line it read in a tool result or a document, word for word."],
    ["long", "Read long inputs", "Files, web pages, logs and long conversations: thousands to millions of tokens."],
    ["cheap", "Stay cheap per step", "An agent loops many times. Memory and work per token decide its cost and speed."],
    ["plan", "Plan several steps", "Choose a sequence of actions that reaches a goal, and recover when one fails."],
    ["act", "Act precisely", "Write tool calls and structured output that a program can run, every time."],
  ];
  $("#jobs").innerHTML = JOBS.map(([k, t, p]) => `<article class="job">${svg(k)}<h3>${t}</h3><p>${p}</p></article>`).join("");

  // ---------------------------------------------------------------------------------------------- the race
  const COLOR = { attention: "var(--sp-attention)", linear: "var(--sp-linear)", ssm: "var(--sp-ssm)", hybrid: "var(--sp-hybrid)", window: "var(--sp-window)" };
  const TESTS = REC ? REC.test_pairs : [8, 16, 32, 48];
  let source = "recorded", live = {}, workers = [];
  function lanes(data, label) {
    const head = `<div class="lane head" role="row"><span role="columnheader">Model</span>${TESTS.map(p => `<span role="columnheader">${p} pairs</span>`).join("")}<span role="columnheader">Memory after 64 tokens</span></div>`;
    $("#lanes").innerHTML = head + Object.keys(G.SPECIES).map(k => {
      const d = data[k] || {}, acc = d.final || TESTS.map(() => null), st = d.state || new G.Net(k, REC ? REC.cfg : {}).state(64);
      const mem = st.map((n, i) => (G.SPECIES[k].blocks[i] === "attention" ? `${n.toLocaleString("en")}↑` : n.toLocaleString("en"))).join(" + ");
      return `<div class="lane" role="row" style="--c: ${COLOR[k]}"><div class="who" role="rowheader"><i></i><span>${esc(G.SPECIES[k].name)}<small>${d.params ? d.params.toLocaleString("en") + " parameters" : ""}${d.step ? ` · step ${d.step}` : ""}</small></span></div>`
        + acc.map(v => { const inside = v !== null && v >= 0.55;                // the label sits inside a long bar, just after a short one
          return `<div class="cell" role="cell" style="--v: ${v === null ? 0 : v}"><span></span><b class="${inside ? "on" : ""}" style="${v === null ? "" : inside ? `right: calc(${(1 - v) * 100}% + 8px)` : `left: calc(${v * 100}% + 8px)`}">${v === null ? "–" : pct(v)}</b></div>`; }).join("")
        + `<div class="mem" role="cell" title="numbers each block keeps while generating; ↑ grows with the text">${mem}</div></div>`;
    }).join("");
    $("#race-note").innerHTML = label;
  }
  function recordedNote() {
    if (!REC) return "No recorded race in this build: press Train all five.";
    const r = REC.species, best = k => r[k].final[r[k].final.length - 1];
    return `Recorded ${esc(REC.recorded)} on the build machine with this page's code: each model trained ${REC.steps.toLocaleString("en")} steps of ${REC.batch} lists with 4 to 48 pairs, width ${REC.cfg.d}, then tested on 256 new lists. `
      + `Guessing gets ${pct(1 / REC.cfg.V)}. With 48 pairs: attention ${pct(best("attention"))}, linear attention ${pct(best("linear"))}, the selective state space model ${pct(best("ssm"))}, the hybrid ${pct(best("hybrid"))}, and attention that sees only the last ${G.WINDOW} tokens ${pct(best("window"))}. `
      + `Attention can look straight back at the pair it needs; the others must have packed every pair into a fixed state of about 500 numbers per block, and the longer the list, the more the pairs blur together. One attention block is enough to bring recall back, which is why Jamba and Griffin keep a few. A sliding window keeps attention's exact lookup but caps its memory, so it forgets everything older than the window: Mistral 7B uses one of 4,096 tokens (Jiang et al., 2023). `
      + `The state space model was still improving when training stopped (${REC.species.ssm.curve.filter((_, i) => i % 5 === 4).map(([st, a]) => `${pct(a[0])} at step ${st}`).join(", ")}, on 8 pairs), so it learns this more slowly as well as less completely.`;
  }
  function showRecorded() { lanes(REC ? REC.species : {}, recordedNote()); $("#probe").hidden = !REC; if (REC) probe(); }
  $$("[data-results]").forEach(b => b.addEventListener("click", () => {
    source = b.dataset.results; $$("[data-results]").forEach(x => x.setAttribute("aria-pressed", String(x === b)));
    if (source === "recorded") showRecorded(); else lanes(live, `Press <b>Train all five</b>: one background thread per model, ${REC ? REC.steps : 1000} steps each. Each took about 2.5 minutes on the build machine with a processor core to itself; with fewer cores than models they share and take longer. The results fill in as they come.`);
  }));

  // live training: one worker per species, same code (grad.js) and seeds as the recorded run
  function raceWorker() {
    self.onmessage = e => {
      const G = self.Grad, m = e.data, net = new G.Net(m.kind, m.cfg), opt = new G.Adam(net.params, m.lr), r = G.rng(m.seed), t0 = performance.now();
      for (let s = 1; s <= m.steps; s++) {
        const pairs = m.pairs[r.int(m.pairs.length)], lr = m.lr * Math.min(1, s / 100) * (0.1 + 0.9 * 0.5 * (1 + Math.cos(Math.PI * s / m.steps)));
        G.trainStep(net, opt, r, m.batch, pairs, m.queries, lr);
        if (s % m.every === 0 || s === m.steps) {
          const final = m.tests.map(p => G.accuracy(net, G.rng(99 + p), s === m.steps ? 256 : 32, p, m.queries));
          self.postMessage({ kind: m.kind, step: s, final, seconds: (performance.now() - t0) / 1000, params: net.nParams, state: net.state(64), weights: s === m.steps ? net.params.map(p => p.data) : null });
        }
      }
    };
  }
  $("#race-go").addEventListener("click", () => {
    $$("[data-results]")[1].click(); stopRace(); live = {};
    const cfg = REC ? REC.cfg : { d: 32, H: 2, N: 16, ff: 64 }, src = "self.Grad = " + G.source + ";\n(" + raceWorker.toString() + ")();";
    $("#race-go").disabled = true; $("#race-stop").disabled = false; let done = 0;
    for (const kind of Object.keys(G.SPECIES)) {
      const w = new Worker(URL.createObjectURL(new Blob([src], { type: "text/javascript" })));
      w.onmessage = e => {
        const m = e.data; live[m.kind] = m; lanes(live, $("#race-note").innerHTML);
        if (m.weights) { liveNets[m.kind] = m.weights; done++; }
        $("#race-status").textContent = Object.values(live).map(x => `${G.SPECIES[x.kind].name.split(" (")[0]}: step ${x.step}, ${Math.round(x.seconds)} s`).join(" · ");
        if (done === Object.keys(G.SPECIES).length) { $("#race-go").disabled = false; $("#race-stop").disabled = true; $("#race-status").textContent += " · done"; probe(); }
      };
      w.postMessage({ kind, cfg, lr: REC ? REC.lr : 3e-3, seed: REC ? REC.seed : 7, steps: REC ? REC.steps : 1000, batch: REC ? REC.batch : 16, pairs: REC ? REC.train_pairs : [4, 8, 16, 24, 32, 48], queries: REC ? REC.queries : 16, tests: TESTS, every: 100 });
      workers.push(w);
    }
  });
  function stopRace() { workers.forEach(w => w.terminate()); workers = []; $("#race-go").disabled = false; $("#race-stop").disabled = true; }
  $("#race-stop").addEventListener("click", () => { stopRace(); $("#race-status").textContent += " · stopped"; });

  // try one list: the trained weights of each species answer the same questions
  const liveNets = {};
  function netFor(kind) {
    const src = source === "live" && liveNets[kind] ? liveNets[kind] : REC && REC.species[kind].weights ? REC.species[kind].weights.map(b64) : null;
    if (!src) return null;
    const net = new G.Net(kind, REC ? REC.cfg : {}); net.params.forEach((p, i) => p.data.set(src[i])); return net;
  }
  function b64(s) { const bin = atob(s), u = new Uint8Array(bin.length); for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i); return new Float32Array(u.buffer); }
  let probeSeed = 1;
  function probe() {
    const pairs = 16, queries = 6, b = G.recallBatch(G.rng(1000 + probeSeed), 1, pairs, queries, REC ? REC.cfg.K : 64, REC ? REC.cfg.V : 32);
    $("#probe").hidden = false;
    $("#seq").innerHTML = Array.from({ length: b.T }, (_, t) => t < pairs ? `<span>k${b.keys[t]}→v${b.vals[t]}</span>` : `<span class="q">k${b.keys[t]}→?</span>`).join("");
    $("#answers").innerHTML = Object.keys(G.SPECIES).map(k => {
      const net = netFor(k); if (!net) return "";
      const lg = net.forward(b.keys, b.vals, 1, b.T).data, V = net.cfg.V, got = [];
      for (let t = pairs; t < b.T; t++) { let best = 0; for (let v = 1; v < V; v++) if (lg[t * V + v] > lg[t * V + best]) best = v; got.push([b.keys[t], best + 1, best === b.tgt[t]]); }
      return `<div style="--c: ${COLOR[k]}"><b>${esc(G.SPECIES[k].name)}</b><br>${got.map(([kk, v, ok]) => `<span class="${ok ? "r" : "w"}">k${kk}→v${v} ${ok ? "✓" : "✗"}</span>`).join(" ")}</div>`;
    }).join("");
  }
  $("#probe-new").addEventListener("click", () => { probeSeed++; probe(); });
  showRecorded();

  // ---------------------------------------------------------------------------------------------- the specimen cards
  const fam = name => (FAM.rows || []).find(r => r.name === name), avg = r => r ? (r.vals.reduce((a, b) => a + b, 0) / r.vals.length).toFixed(3) : "?";
  const copy = (name, L) => { const c = FAM.copy && FAM.copy.runs && Object.values(FAM.copy.runs).find(r => r.name === name && r.length === L); return c ? pct(c.accuracy) : "?"; };
  const race = k => REC ? `In the race above: ${REC.test_pairs.map((p, i) => `${p} pairs ${pct(REC.species[k].final[i])}`).join(", ")}.` : "";
  const moe = n => { const rs = (ADV.moe && ADV.moe.runs || []).filter(r => r.name === n); return rs.length ? (rs.reduce((a, r) => a + r.best_val, 0) / rs.length).toFixed(3) : "?"; };
  const flag = ADV.flagship && ADV.flagship.study, hyb = flag ? (flag.runs.filter(r => r.pattern === "ra").reduce((a, r) => a + r.best_val, 0) / flag.runs.filter(r => r.pattern === "ra").length).toFixed(3) : "?";
  const hybCopy = flag && flag.copy && flag.copy["recurrence, then attention | 32"] ? pct(flag.copy["recurrence, then attention | 32"].accuracy) : "?";
  const GUIDE = [
    { fam: "Mixers: how a token learns from the tokens before it", cards: [
      { k: "attention", seal: "attention", name: "Attention (the transformer)", latin: "Attentio omnividens, the all-seeing",
        eq: ["y_t=\\sum_{j\\le t}\\operatorname{softmax}_j\\!\\Big(\\tfrac{q_t\\cdot k_j}{\\sqrt{d_h}}\\Big)\\,v_j"],
        mem: "every earlier token's key and value: 2·T·d numbers per layer, growing with the text (the KV cache)", work: "the weights, plus a look at all T earlier tokens",
        good: "exact recall and copying from anywhere it has read; trains in parallel", weak: "cost and memory grow with the text; reading past its training length needs tricks. A sliding window (Mistral 7B: the last 4,096 tokens) caps the memory but forgets everything older",
        where: "GPT, Claude, Gemini, Llama, Qwen, and the lesson model", first: "Vaswani et al. (2017), Attention Is All You Need",
        measured: () => `On the novels: held-out loss ${avg(fam("transformer, LLaMA style"))} (LLaMA style). Copying 32 random tokens: ${copy("transformer, LLaMA style", 32)}. ${race("attention")}` },
      { k: "linear", seal: "linear", name: "Linear attention and retention", latin: "Memoria compressa, the packer",
        eq: ["S_t=S_{t-1}+\\phi(k_t)\\,v_t^{\\top},\\quad z_t=z_{t-1}+\\phi(k_t)", "y_t=\\dfrac{S_t^{\\top}\\phi(q_t)}{z_t^{\\top}\\phi(q_t)},\\qquad \\phi(x)=\\operatorname{elu}(x)+1"],
        mem: "a d_k × d_v matrix per head, the same size at token 10 and token 10 million", work: "fixed per token",
        good: "constant memory, yet it trains in parallel like attention; RetNet adds a decay that slowly forgets old entries", weak: "the packed state blurs: recall falls as the list grows. Delta-rule versions (DeltaNet) overwrite old entries to help",
        where: "RetNet, Based, DeltaNet and newer hybrids", first: "Katharopoulos et al. (2020), Transformers are RNNs",
        measured: () => race("linear") },
      { k: "ssm", seal: "ssm", name: "Selective state space (Mamba)", latin: "Serpens selectivus, the river",
        eq: ["h_t=e^{\\Delta_t A}\\,h_{t-1}+\\Delta_t B_t\\,x_t,\\qquad y_t=C_t\\,h_t", "\\Delta_t,\\ B_t,\\ C_t\\ \\text{computed from the input: it chooses what to keep}"],
        mem: "d·N numbers per layer (N = 16 in Mamba), fixed", work: "fixed per token; a parallel scan in training",
        good: "very long inputs at constant memory and speed; strong language modelling for its size", weak: "exact recall of many details: a fixed state cannot hold them all; pure Mamba trails transformers on such tasks, hybrids close the gap (Waleffe et al., 2024)",
        where: "Mamba, Mamba-2, Codestral Mamba, Falcon Mamba", first: "Gu and Dao (2023), Mamba: Linear-Time Sequence Modeling with Selective State Spaces",
        measured: () => `Our gated recurrence on the novels: ${avg(fam("gated linear recurrence (2 blocks, width 64)"))}, the best small model, with 256 bytes of memory. Copying 32 random tokens: ${copy("gated linear recurrence (2 blocks, width 64)", 32)}. ${race("ssm")} The race's version keeps Mamba's selective scan but drops its short convolution.` },
      { k: "linear", seal: "ssm", name: "RWKV", latin: "Corvus recurrens, the raven",
        eq: ["wkv_t=\\dfrac{\\sum_{i<t}e^{-(t-1-i)w+k_i}v_i+e^{u+k_t}v_t}{\\sum_{i<t}e^{-(t-1-i)w+k_i}+e^{u+k_t}}"],
        mem: "a running numerator and denominator per channel, fixed", work: "fixed per token",
        good: "runs like a recurrent network, trains like a transformer; open models up to 14 billion parameters", weak: "the same recall limit as every fixed-state design",
        where: "the RWKV open models (early chat versions were called Raven)", first: "Peng et al. (2023), RWKV: Reinventing RNNs for the Transformer Era" },
      { k: "ssm", seal: "linear", name: "xLSTM", latin: "Longa memoria renata, the long memory reborn",
        eq: ["C_t=f_t\\,C_{t-1}+i_t\\,v_t k_t^{\\top},\\qquad n_t=f_t\\,n_{t-1}+i_t\\,k_t", "h_t=o_t\\odot\\dfrac{C_t\\,q_t}{\\max\\{|n_t^{\\top}q_t|,\\,1\\}}"],
        mem: "a matrix memory per head, fixed", work: "fixed per token",
        good: "the LSTM's gates with a matrix memory and exponential gating; competitive with transformers at 1.3 billion parameters in its paper", weak: "young: few large open models so far",
        where: "xLSTM models from NXAI", first: "Beck et al. (2024), xLSTM: Extended Long Short-Term Memory",
        measured: () => `Its ancestor, the LSTM, on the novels: ${avg(fam("LSTM (1 layer, width 96)"))}; copying 8 random tokens ${copy("LSTM (1 layer, width 96)", 8)}, 32 tokens ${copy("LSTM (1 layer, width 96)", 32)}.` },
      { k: "hybrid", seal: "hybrid", name: "Hybrids", latin: "Chimaera, the best of both",
        eq: ["x\\leftarrow x+\\operatorname{Mixer}_\\ell(\\operatorname{Norm}(x)),\\qquad \\operatorname{Mixer}_\\ell\\in\\{\\text{attention},\\ \\text{state space}\\}"],
        mem: "a small fixed state in most layers, a KV cache in the few attention layers", work: "mostly fixed per token",
        good: "long inputs cheaply while keeping exact recall: Jamba uses one attention layer for every seven Mamba layers", weak: "more design choices: how many attention layers, and where",
        where: "Jamba, Griffin and RecurrentGemma, Nemotron-H, the course's flagship", first: "Lieber et al. (2024), Jamba; De et al. (2024), Griffin",
        measured: () => `The flagship's study (recurrence, then attention): novels ${hyb}, copying 32 random tokens ${hybCopy}. ${race("hybrid")}` },
    ] },
    { fam: "More knowledge for the same work", cards: [
      { k: "moe", seal: "moe", name: "Mixture of experts", latin: "Hydra consultans, the committee",
        eq: ["y=\\sum_{i\\in\\operatorname{TopK}(r(x))}g_i(x)\\,E_i(x),\\qquad g=\\operatorname{softmax}\\ \\text{over the chosen}"],
        mem: "all experts stored; only k of them run for each token", work: "that of the k chosen experts",
        good: "more parameters, so more knowledge, for the same work per token", weak: "memory for all the experts; keeping the router balanced",
        where: "Switch Transformer, Mixtral 8x7B (47 billion parameters, 13 billion active per token), DeepSeek-V3 (671 billion, 37 billion active)", first: "Shazeer et al. (2017), Outrageously Large Neural Networks",
        measured: () => `Measured here: 4 experts, top 2: ${moe("4 experts, top-2")} against ${moe("dense, same work per token")} for a dense model doing the same work, and ${moe("dense, same total size")} for a dense model of the same total size.` },
    ] },
    { fam: "Other ways to write", cards: [
      { k: "diffusion", seal: "diffusion", name: "Diffusion language models", latin: "Nebula condensans, the fog that clears",
        eq: ["\\mathcal L(\\theta)=-\\mathbb E_{t,x_0,x_t}\\Big[\\tfrac1t\\sum_i\\mathbf 1[x_t^i=\\mathrm M]\\,\\log p_\\theta(x_0^i\\mid x_t)\\Big]"],
        mem: "the whole answer at once, refined over a few rounds", work: "a full pass per round, but many tokens per round",
        good: "fast writing, revising and filling in the middle; every token sees both sides", weak: "young: variable-length answers and tool-call loops need extra machinery",
        where: "LLaDA 8B, Mercury, Gemini Diffusion", first: "Austin et al. (2021), D3PM; Sahoo et al. (2024), MDLM; Nie et al. (2025), LLaDA" },
      { k: "diffusion", seal: "linear", name: "Byte Latent Transformer", latin: "Sine tokenis, without a tokenizer",
        eq: ["H(x_i)=-\\sum_v p(v\\mid x_{<i})\\log p(v\\mid x_{<i}),\\qquad \\text{new patch when } H(x_i)>\\theta"],
        mem: "attention over patches of bytes instead of tokens", work: "more where the next byte is hard to guess",
        good: "no fixed vocabulary; robust to typos and rare words; spends compute where the text is surprising", weak: "few released models yet",
        where: "Meta's BLT research models", first: "Pagnoni et al. (2024), Byte Latent Transformer" },
    ] },
    { fam: "Memory beyond the window", cards: [
      { k: "memory", seal: "memory", name: "Retrieval", latin: "Bibliothecarius, the librarian",
        eq: ["p(y\\mid x)\\approx\\sum_{z\\in\\operatorname{top-}k}p_\\eta(z\\mid x)\\,p_\\theta(y\\mid x,z)"],
        mem: "a searchable library outside the model", work: "a search, then reading what it found",
        good: "fresh, checkable facts without retraining; RETRO matched GPT-3 on the Pile with 25 times fewer parameters", weak: "only as good as the search; what it reads takes up context",
        where: "nearly every assistant with web search or file search", first: "Lewis et al. (2020), Retrieval-Augmented Generation; Borgeaud et al. (2022), RETRO" },
      { k: "memory", seal: "ssm", name: "Memory that learns while reading (Titans)", latin: "Discens in itinere, learning on the road",
        eq: ["M_t=(1-\\alpha_t)\\,M_{t-1}+S_t,\\qquad S_t=\\eta_t S_{t-1}-\\theta_t\\nabla\\ell(M_{t-1};x_t)", "\\ell(M;x_t)=\\lVert M(k_t)-v_t\\rVert^2"],
        mem: "a small neural network updated at every token", work: "one gradient step per token",
        good: "stores what surprises it most, forgets on purpose; aims at millions of tokens", weak: "research stage",
        where: "research models", first: "Behrouz et al. (2024), Titans: Learning to Memorize at Test Time" },
    ] },
    { fam: "Beyond language models", cards: [
      { k: "beyond", seal: "beyond", name: "Planners and search", latin: "Cartographus, the mapmaker",
        eq: ["f(n)=g(n)+h(n)\\qquad\\text{(A*: cost so far plus an estimate of the cost to go)}"],
        mem: "the frontier of states still to explore", work: "grows with the size of the search",
        good: "plans that are guaranteed correct, and optimal when the estimate never overshoots", weak: "someone must describe the world's actions and rules; a language model can translate a request into that description (LLM+P, Liu et al., 2023)",
        where: "route finders, schedulers, robots, game AI", first: "Hart, Nilsson and Raphael (1968), A*; Fikes and Nilsson (1971), STRIPS" },
      { k: "beyond", seal: "plan", name: "Reinforcement learning agents", latin: "Explorator, the one who tries",
        eq: ["Q(s,a)\\leftarrow Q(s,a)+\\alpha\\big[r+\\gamma\\max_{a'}Q(s',a')-Q(s,a)\\big]"],
        mem: "a value or policy network (MuZero adds a learned model and tree search)", work: "a network pass per decision, plus search",
        good: "learns from reward by trying; MuZero mastered Go, chess, shogi and Atari without being told the rules", weak: "needs very many trials or a simulator, and a reward someone has to define",
        where: "game agents, robot control, and the reinforcement-learning stage of reasoning models such as DeepSeek-R1", first: "Watkins and Dayan (1992), Q-learning; Mnih et al. (2015), DQN; Schrittwieser et al. (2020), MuZero" },
      { k: "beyond", seal: "attention", name: "World models and JEPA", latin: "Somnians, the dreamer",
        eq: ["\\min\\ D\\big(s_y,\\ \\operatorname{Pred}(s_x,z)\\big),\\qquad s=\\operatorname{Enc}(\\cdot)\\quad\\text{predict the representation, not the pixels}"],
        mem: "a learned model of how the world changes", work: "imagining several futures before acting",
        good: "plans by predicting consequences; learns physics from video; V-JEPA 2 planned robot-arm actions zero-shot", weak: "early for language and tool use",
        where: "DreamerV3, V-JEPA 2, robotics labs", first: "LeCun (2022), A Path Towards Autonomous Machine Intelligence; Hafner et al. (2023), DreamerV3; Assran et al. (2025), V-JEPA 2" },
      { k: "beyond", seal: "act", name: "Neurosymbolic systems", latin: "Logicus hybridus, the prover",
        eq: ["A,\\ A\\Rightarrow B\\ \\vdash\\ B\\qquad\\text{a symbolic engine checks every step the network proposes}"],
        mem: "a language model plus a formal reasoner", work: "propose, verify, repeat",
        good: "answers that are proved, not just likely: AlphaGeometry solved 25 of 30 olympiad geometry problems", weak: "needs a formal language for the domain",
        where: "AlphaGeometry, AlphaProof, theorem provers such as Lean with a model attached", first: "Trinh et al. (2024), Solving olympiad geometry without human demonstrations" },
      { k: "beyond", seal: "act", name: "A small model with tools", latin: "Faber minimus, the small maker",
        eq: ["\\texttt{<tool>weather Oslo</tool>}\\ \\to\\ \\texttt{result: 41 degrees, snowy}\\ \\to\\ \\text{answer}"],
        mem: "the model's own, tiny; the tools hold the knowledge", work: "a few short passes per question",
        good: "reliable structure from a tiny model: arithmetic, lookups and live data come from tools", weak: "only as broad as its tools; copying new names is hard for small models",
        where: "the Agent Workshop and lesson 12 of this course", first: "Schick et al. (2023), Toolformer",
        measured: () => `In lesson 12, a 153,344-parameter model writes well-formed tool calls 97% of the time after tool-use fine-tuning, up from 0%. <a href="workshop.html">Build one in the Agent Workshop</a>.` },
    ] },
  ];
  $("#guide").innerHTML = GUIDE.map(g => `<div class="family"><h3>${esc(g.fam)}</h3><div class="cards">${g.cards.map(c => `
    <article class="card" style="--c: var(--sp-${c.k})">
      <header><span class="seal">${svg(c.seal)}</span><h4>${esc(c.name)}</h4><span class="latin">${esc(c.latin)}</span></header>
      <div class="eq" tabindex="0" role="group" aria-label="${esc(c.name)}: equation">${c.eq.flatMap(t => t.split("\\qquad")).map(t => `<div class="ln k" data-tex="${esc("\\displaystyle " + t.replace(/,\s*$/, ""))}"></div>`).join("")}</div>
      <dl><dt>Memory</dt><dd>${esc(c.mem)}</dd><dt>Work per token</dt><dd>${esc(c.work)}</dd><dt>Good at</dt><dd>${esc(c.good)}</dd><dt>Weak at</dt><dd>${esc(c.weak)}</dd><dt>Where you meet it</dt><dd>${esc(c.where)}</dd></dl>
      ${c.measured ? `<p class="measured"><b>Measured here.</b> ${c.measured()}</p>` : ""}
      <p class="cite">First described: ${esc(c.first)}</p>
    </article>`).join("")}</div></div>`).join("");

  // ---------------------------------------------------------------------------------------------- which would you reach for
  const PICK = [
    ["Answer questions about documents and quote them exactly", "Attention, or a hybrid with a few attention layers; add retrieval for big libraries", "Exact recall needs to look back (the race above, and the copying test)"],
    ["Read hours of logs, transcripts or sensor data on a small device", "A state space model or a hybrid", "Fixed memory and work per token, whatever the length"],
    ["Know today's facts and cite them", "Any language model plus retrieval or web search", "The facts live outside the weights, so they can change and be checked"],
    ["Serve many people with a large model", "A mixture of experts", "Knowledge of a big model, work per token of a small one"],
    ["Plan a route, a timetable or a robot's moves under hard rules", "A planner or search, with a language model translating the request", "Search can guarantee the plan is valid; the language model handles the wording"],
    ["Master a game or a control task from reward", "Reinforcement learning, often with search (MuZero)", "It learns from trying when no one can write down the right moves"],
    ["Calculate or prove something with certainty", "A neurosymbolic system, or a model calling a calculator or solver", "A checker makes the answer right, not just likely"],
    ["Act in the physical world from camera images", "A world model (V-JEPA 2, DreamerV3) with a planner", "It imagines what each action will do before doing it"],
    ["Write long text fast, or edit in the middle", "A diffusion language model", "Many tokens per pass, and it sees both sides of a gap"],
  ];
  $("#pick").innerHTML = PICK.map(r => `<tr><td>${esc(r[0])}</td><td>${esc(r[1])}</td><td>${esc(r[2])}</td></tr>`).join("");

  // ---------------------------------------------------------------------------------------------- references
  const REFS = [
    ["Arora et al. (2023), Zoology: Measuring and Improving Recall in Efficient Language Models", "https://arxiv.org/abs/2312.04927"],
    ["Vaswani et al. (2017), Attention Is All You Need", "https://arxiv.org/abs/1706.03762"],
    ["Katharopoulos et al. (2020), Transformers are RNNs", "https://arxiv.org/abs/2006.16236"],
    ["Sun et al. (2023), Retentive Network", "https://arxiv.org/abs/2307.08621"],
    ["Yang et al. (2024), Parallelizing Linear Transformers with the Delta Rule", "https://arxiv.org/abs/2406.06484"],
    ["Gu and Dao (2023), Mamba", "https://arxiv.org/abs/2312.00752"],
    ["Dao and Gu (2024), Transformers are SSMs (Mamba-2)", "https://arxiv.org/abs/2405.21060"],
    ["Waleffe et al. (2024), An Empirical Study of Mamba-based Language Models", "https://arxiv.org/abs/2406.07887"],
    ["Peng et al. (2023), RWKV", "https://arxiv.org/abs/2305.13048"],
    ["Beck et al. (2024), xLSTM", "https://arxiv.org/abs/2405.04517"],
    ["Lieber et al. (2024), Jamba", "https://arxiv.org/abs/2403.19887"],
    ["De et al. (2024), Griffin", "https://arxiv.org/abs/2402.19427"],
    ["Shazeer et al. (2017), Outrageously Large Neural Networks", "https://arxiv.org/abs/1701.06538"],
    ["Fedus et al. (2021), Switch Transformers", "https://arxiv.org/abs/2101.03961"],
    ["Jiang et al. (2024), Mixtral of Experts", "https://arxiv.org/abs/2401.04088"],
    ["Jiang et al. (2023), Mistral 7B (sliding-window attention)", "https://arxiv.org/abs/2310.06825"],
    ["DeepSeek-AI (2024), DeepSeek-V3 Technical Report", "https://arxiv.org/abs/2412.19437"],
    ["Austin et al. (2021), Structured Denoising Diffusion Models in Discrete State-Spaces", "https://arxiv.org/abs/2107.03006"],
    ["Sahoo et al. (2024), Simple and Effective Masked Diffusion Language Models", "https://arxiv.org/abs/2406.07524"],
    ["Nie et al. (2025), Large Language Diffusion Models (LLaDA)", "https://arxiv.org/abs/2502.09992"],
    ["Pagnoni et al. (2024), Byte Latent Transformer", "https://arxiv.org/abs/2412.09871"],
    ["Lewis et al. (2020), Retrieval-Augmented Generation", "https://arxiv.org/abs/2005.11401"],
    ["Borgeaud et al. (2022), Improving Language Models by Retrieving from Trillions of Tokens (RETRO)", "https://arxiv.org/abs/2112.04426"],
    ["Behrouz et al. (2024), Titans", "https://arxiv.org/abs/2501.00663"],
    ["Hart, Nilsson and Raphael (1968), A Formal Basis for the Heuristic Determination of Minimum Cost Paths", "https://doi.org/10.1109/TSSC.1968.300136"],
    ["Liu et al. (2023), LLM+P", "https://arxiv.org/abs/2304.11477"],
    ["Mnih et al. (2015), Human-level control through deep reinforcement learning", "https://doi.org/10.1038/nature14236"],
    ["Schrittwieser et al. (2020), MuZero", "https://arxiv.org/abs/1911.08265"],
    ["Guo et al. (2025), DeepSeek-R1", "https://arxiv.org/abs/2501.12948"],
    ["LeCun (2022), A Path Towards Autonomous Machine Intelligence", "https://openreview.net/forum?id=BZ5a1r-kVsf"],
    ["Hafner et al. (2023), Mastering Diverse Domains through World Models (DreamerV3)", "https://arxiv.org/abs/2301.04104"],
    ["Assran et al. (2025), V-JEPA 2", "https://arxiv.org/abs/2506.09985"],
    ["Trinh et al. (2024), Solving olympiad geometry without human demonstrations", "https://doi.org/10.1038/s41586-023-06747-5"],
    ["Schick et al. (2023), Toolformer", "https://arxiv.org/abs/2302.04761"],
  ];
  $("#refs").innerHTML = "Sources: " + REFS.map(([t, u]) => `${esc(t)}, <a href="${u}">${esc(u.replace(/^https:\/\/(arxiv\.org\/abs\/|doi\.org\/|openreview\.net\/forum\?id=)/, (m, p) => p.startsWith("arxiv") ? "arXiv:" : p.startsWith("doi") ? "doi:" : "OpenReview "))}</a>`).join("; ") + ".";

  $$(".k[data-tex]").forEach(el => K(el.dataset.tex, el));
  window.__species = { live, probe };
})();
