/* Scale page: the size ladder, where parameters live, what changes from the lesson model to a 1-2B assistant,
   how to run one, and any traces recorded with `open_model.py trace`. All numbers come from models.js
   (generated from published config.json files by tools/make_models.py) or from recorded traces. */
(function () {
  "use strict";
  const $ = s => document.querySelector(s), M = window.MODELS || [];
  const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const K = (t, el) => window.katex ? katex.render(t, el, { throwOnError: false, strict: "ignore", displayMode: false }) : (el.textContent = t);
  const big = n => n >= 1e9 ? `${(n / 1e9).toFixed(n >= 1e11 ? 0 : 2)} billion` : n >= 1e6 ? `${(n / 1e6).toFixed(n >= 1e8 ? 0 : 1)} million` : n >= 1e3 ? `${(n / 1e3).toFixed(0)} thousand` : String(n);
  const short = n => n >= 1e9 ? `${+(n / 1e9).toFixed(2)}B` : n >= 1e6 ? `${+(n / 1e6).toFixed(1)}M` : n >= 1e3 ? `${+(n / 1e3).toFixed(1)}K` : String(n);
  const bytes = b => b >= 1e9 ? `${(b / 1e9).toFixed(1)} GB` : b >= 1e6 ? `${(b / 1e6).toFixed(1)} MB` : `${(b / 1e3).toFixed(0)} KB`;

  // ---------------------------------------------------------------- the size ladder (log scale, 10^5 to 10^12)
  const REFS = [  // published sizes, shown for scale only; neither runs here
    { name: "GPT-2 (small)", by: "OpenAI, 2019", params: 124439808, note: "counted from the released weights; the paper rounds it to 117 million" },
    { name: "GPT-3", by: "OpenAI, 2020", params: 175e9, note: "Brown et al. (2020), arXiv:2005.14165" },
  ];
  const LO = 5, HI = 12, x = n => (Math.log10(n) - LO) / (HI - LO) * 100;
  function ladder() {
    const rows = [...M.map(m => ({ ...m, kind: m.trained_here ? "here" : "open" })), ...REFS.map(r => ({ ...r, kind: "ref" }))].sort((a, b) => a.params - b.params);
    const grid = Array.from({ length: HI - LO + 1 }, (_, k) => `<i style="left:${k / (HI - LO) * 100}%"></i>`).join("");
    const ticks = ["100K", "1M", "10M", "100M", "1B", "10B", "100B", "1T"];
    $("#ladder").classList.add("card");
    $("#ladder").setAttribute("aria-label", "Parameters per model on a log scale: " + rows.map(r => `${r.name} ${big(r.params)}`).join("; "));
    $("#ladder").innerHTML = rows.map((r, i) => `<div class="lad-row" data-kind="${r.kind}" style="--i:${i};--c:var(--${r.kind})">
        <div class="lad-name">${esc(r.name)}<small>${esc(r.kind === "ref" ? r.by + " · for scale, not runnable here" : r.by)}</small></div>
        <div class="lad-track"><div class="lad-grid">${grid}</div><div class="lad-bar" style="width:${x(r.params)}%"></div><span class="lad-num" style="left:${x(r.params)}%">${short(r.params)}</span></div></div>`).join("")
      + `<div class="lad-axis" aria-hidden="true"><div></div><div class="lad-ticks">${ticks.map((t, k) => `<span style="left:${k / (HI - LO) * 100}%">${t}</span>`).join("")}</div></div>`;
    const kv = m => m.layers && m.kv_heads ? 2 * m.layers * m.kv_heads * m.head_dim : null;
    const flops = m => m.parts ? 2 * (m.parts.attention + m.parts.mlp + m.vocab * m.d) : null;  // 2 x weights used per token
    $("#ladder-table").innerHTML = `<div class="tbl-wrap"><table><thead><tr><th scope="col">Model</th><th scope="col">Parameters</th><th scope="col">Width d</th><th scope="col">Blocks</th><th scope="col">Query heads</th><th scope="col">Key/value heads</th><th scope="col">Head width</th><th scope="col">MLP width</th><th scope="col">Vocabulary</th><th scope="col">Context</th><th scope="col">Arithmetic per token</th><th scope="col">Key/value cache per token</th><th scope="col">Memory (float32 / bfloat16)</th><th scope="col">Licence</th></tr></thead><tbody>`
      + M.map(m => `<tr><th scope="row">${esc(m.name)}</th><td class="n">${m.params.toLocaleString("en")}</td><td class="n">${m.d}</td><td class="n">${m.layers}</td><td class="n">${m.heads}</td><td class="n">${m.kv_heads}</td><td class="n">${m.head_dim}</td><td class="n">${m.d_ff}</td><td class="n">${m.vocab.toLocaleString("en")}</td><td class="n">${m.context.toLocaleString("en")}</td>`
        + `<td class="n">${flops(m) ? short(flops(m)).replace(/[KMB]$/, s => ({ K: " thousand", M: " million", B: " billion" }[s])) : "n/a"}</td><td class="n">${kv(m) ? `${kv(m).toLocaleString("en")} numbers` : "n/a"}</td>`
        + `<td class="n">${m.memory_f32_gb ? `${m.memory_f32_gb} / ${m.memory_bf16_gb} GB` : bytes(m.params * 4)}</td><td>${esc(m.licence)}</td></tr>`).join("")
      + `</tbody></table></div><p class="sub">Arithmetic per token counts multiplications and additions in the weight matrices: about 2 for every weight used, the rule of thumb in Kaplan et al. (2020), <a href="https://arxiv.org/abs/2001.08361">arXiv:2001.08361</a> (attention over the context adds a little more). The key/value cache holds <span class="k" data-tex="2 \\cdot L \\cdot H_{kv} \\cdot d_h"></span> numbers per token so earlier tokens are not recomputed. The flagship mixes recurrent and attention blocks, so its split is not shown.</p>`;
  }

  // ---------------------------------------------------------------- where the parameters live
  const PARTS = [["embedding", "Vocabulary table (and positions)"], ["attention", "Attention"], ["mlp", "Multi-layer perceptron (MLP)"], ["norms", "Norms"], ["output", "Separate output layer"]];
  function parts() {
    const ms = M.filter(m => m.parts);
    $("#parts").innerHTML = ms.map(m => {
      const tot = m.params, segs = PARTS.filter(([k]) => m.parts[k] > 0);
      const label = segs.map(([k, n]) => `${n} ${(m.parts[k] / tot * 100).toFixed(1)}%`).join(", ");
      return `<div class="pt-row"><div class="lad-name">${esc(m.name)}<small>${big(tot)}</small></div>
        <div class="pt-bar" role="img" aria-label="${esc(m.name)}: ${label}">${segs.map(([k]) => { const s = m.parts[k] / tot * 100; return `<span style="flex:${s} 0 0;--c:var(--p-${k})" title="${PARTS.find(p => p[0] === k)[1]}: ${m.parts[k].toLocaleString("en")} (${s.toFixed(1)}%)"><b>${s >= 9 ? s.toFixed(0) + "%" : ""}</b></span>`; }).join("")}</div></div>`;
    }).join("");
    const used = new Set(ms.flatMap(m => PARTS.filter(([k]) => m.parts[k] > 0).map(([k]) => k)));
    $("#legend").innerHTML = PARTS.filter(([k]) => used.has(k)).map(([k, n]) => `<li style="--c:var(--p-${k})">${n}</li>`).join("");
    const share = key => { const m = M.find(q => q.key === key); return m && m.parts ? (m.parts.embedding / m.params * 100).toFixed(0) + "%" : "?"; };
    $("#parts-h").nextElementSibling.textContent = `Share of each model's parameters by part. The multi-layer perceptron (MLP) blocks hold the largest share in every model here. `
      + `The vocabulary table's share depends on vocabulary size against width: ${share("lesson")} in the lesson model, ${share("smollm2-1.7b")} in SmolLM2-1.7B (49,152 pieces), ${share("llama-3.2-1b")} in Llama 3.2 1B (128,256 pieces). Every model here ties its output layer to the vocabulary table, so that layer adds no parameters.`;
  }

  // ---------------------------------------------------------------- what changes, as equations side by side
  const DIFF = [
    { t: "Normalisation", why: "Skips the mean and the shift: one fewer pass over the numbers, works as well in practice (Zhang and Sennrich, 2019).",
      old: ["LayerNorm", "\\operatorname{LN}(x)=\\gamma\\odot\\dfrac{x-\\mu}{\\sqrt{\\sigma^2+\\epsilon}}+\\beta", "Centre on the mean μ, divide by the spread σ, then scale and shift."],
      neu: ["RMSNorm", "\\operatorname{RMSNorm}(x)=\\gamma\\odot\\dfrac{x}{\\sqrt{\\tfrac1d\\sum_i x_i^2+\\epsilon}}", "Divide by the root mean square only, then scale."] },
    { t: "Word order", why: "A rotation by an angle proportional to the position means the score between two tokens depends on how far apart they are, at any length (Su et al., 2021).",
      old: ["Learned positions", "x^{(0)}_i = W_E[t_i] + W_P[i]", "A learned vector per slot, added once at the start; nothing beyond the last slot (64 here)."],
      neu: ["RoPE (rotary position embedding)", "q'_c = q_c\\cos(i\\theta_c) - q_{c+d_h/2}\\sin(i\\theta_c),\\qquad \\theta_c = b^{-2c/d_h}", "Inside every attention layer, rotate each pair of query and key numbers by position i times its own frequency."] },
    { t: "MLP", why: "A gate decides how much of each feature passes; at the same parameter count it trains to a lower loss (Shazeer, 2020).",
      old: ["GELU", "m = W_2\\,\\operatorname{GELU}(W_1 h + b_1) + b_2", "Two matrices with biases, a smooth ramp in between."],
      neu: ["SwiGLU", "m = W_{\\text{down}}\\big(\\operatorname{SiLU}(W_{\\text{gate}} h)\\odot W_{\\text{up}} h\\big),\\qquad \\operatorname{SiLU}(z)=\\dfrac{z}{1+e^{-z}}", "Three matrices, no biases: one row of numbers gates another."] },
    { t: "Attention heads", why: "Fewer key/value heads shrink the cache that generation keeps for every past token, with little loss in quality (Ainslie et al., 2023).",
      old: ["Multi-head attention", "A^{(h)} = \\operatorname{softmax}\\!\\big(Q^{(h)}K^{(h)\\top}/\\sqrt{d_h}+M\\big)", "Every head has its own queries, keys and values."],
      neu: ["GQA (grouped-query attention)", "A^{(h)} = \\operatorname{softmax}\\!\\big(Q^{(h)}K^{(g)\\top}/\\sqrt{d_h}+M\\big),\\qquad g=\\lfloor h/r\\rfloor,\\ r = H/H_{kv}", "Groups of r query heads share one key/value head."] },
    { t: "Vocabulary and context", why: "More pieces means common words are one token, numbers and code split sensibly, and many languages fit.",
      old: ["768 pieces, 64 tokens", "\\lvert\\mathcal V\\rvert = 768,\\ T_{\\max} = 64", "Byte-pair encoding (BPE) learned on the course's own text."],
      neu: ["49,152 to 151,936 pieces, 8K to 131K tokens", "\\lvert\\mathcal V\\rvert \\approx 10^5,\\ T_{\\max} \\approx 10^4\\text{–}10^5", "Byte-level BPE with a chat template marking who is speaking."] },
    { t: "What does not change", same: true, why: "The parts you learn on the lesson model are the parts of a 1–2B assistant.",
      old: ["The block", "x \\leftarrow x + \\operatorname{Attn}(\\operatorname{Norm}(x)),\\quad x \\leftarrow x + \\operatorname{MLP}(\\operatorname{Norm}(x))", "A residual stream that every block reads from and adds to."],
      neu: ["The output", "p = \\operatorname{softmax}(z/\\tau),\\quad z = h\\,W_E^{\\top}", "Scores for every piece, softmax, pick one, append it, repeat."] },
  ];
  function diff() {
    $("#diff").innerHTML = DIFF.map(r => `<article class="df card${r.same ? " same" : ""}"><div><h3>${r.t}<small>${r.why}</small></h3></div>`
      + [["old", r.old, r.same ? "Same in both" : "Lesson model"], ["new", r.neu, r.same ? "Same in both" : "1–2B assistant"]].map(([c, v, lab]) =>
        `<div class="${c}"><span class="lab">${lab}: ${esc(v[0])}</span>${v[1].split("\\qquad").map(t => `<div class="tex k" data-tex="${esc("\\displaystyle " + t.replace(/,\s*$/, ""))}"></div>`).join("")}<p>${v[2]}</p></div>`).join("") + `</article>`).join("");
  }

  // ---------------------------------------------------------------- how to run one
  const CMDS = [
    ["Install the two small extras. NumPy is already there.", "pip install numpy regex jinja2"],
    ["Download SmolLM2-1.7B-Instruct (Apache-2.0, 3.4 GB, resumes if interrupted). Qwen/Qwen2.5-1.5B-Instruct and Qwen/Qwen3-1.7B work the same way; Llama 3.2 needs its licence accepted and HF_TOKEN set.", "python -m transparent_transformer.open_model fetch HuggingFaceTB/SmolLM2-1.7B-Instruct"],
    ["Ask it a question. The answer streams token by token from the course's NumPy forward pass.", "python -m transparent_transformer.open_model ask SmolLM2-1.7B-Instruct \"Why is the sky blue?\""],
    ["Record a trace: every step, with its real numbers, for the first and last block (add --all-layers for all 24).", "python -m transparent_transformer.open_model trace SmolLM2-1.7B-Instruct \"If Ann is taller than Bo and Bo is taller than Cy, who is shortest?\""],
    ["Open it in the pages. Serve docs/ so the browser may read the trace files, then choose the trace below or on Every step.", "cd docs && python -m http.server 8000"],
  ];
  function cmds() {
    $("#cmds").innerHTML = CMDS.map(([p, c], i) => `<li class="card"><p>${p}</p><div class="cmd"><pre id="cmd-${i}" tabindex="0">${esc(c)}</pre><button type="button" class="copy press" data-copy="${i}" aria-describedby="cmd-${i}">Copy</button></div></li>`).join("");
    document.querySelectorAll("[data-copy]").forEach(b => b.addEventListener("click", async () => {
      const t = CMDS[+b.dataset.copy][1];
      try { await navigator.clipboard.writeText(t); b.textContent = "Copied"; }
      catch (e) { const r = document.createRange(); r.selectNodeContents($("#cmd-" + b.dataset.copy)); getSelection().removeAllRanges(); getSelection().addRange(r); b.textContent = "Selected"; }
      setTimeout(() => (b.textContent = "Copy"), 1600);
    }));
    const s = M.find(m => m.key === "smollm2-1.7b");
    $("#speed").innerHTML = `<b>How fast?</b> Measured in this project's test container (2 processor cores, float32): 12 tokens per second for a model shaped like SmolLM2-360M. `
      + `Speed falls roughly with the parameter count, so expect about 2–3 tokens per second for ${s ? s.name : "a 1.7B model"} on a similar machine, more with more cores. `
      + `It needs ${s ? s.memory_f32_gb : "about 7"} GB of memory in float32, or ${s ? s.memory_bf16_gb : "about 3.4"} GB with <code>--lowmem</code> (weights stay in bfloat16 and each matrix is converted when used, which is slower). `
      + `This is a teaching engine: every number is readable NumPy, not an optimised runtime.`;
  }

  // ---------------------------------------------------------------- recorded traces
  const ramp = (() => { // surface-2 -> mint -> gold -> cream, each step checked to read on the forest background
    const stops = [[20, 92, 70], [71, 230, 168], [255, 194, 61], [253, 246, 227]];
    return t => { t = Math.max(0, Math.min(1, t)) * (stops.length - 1); const k = Math.min(stops.length - 2, Math.floor(t)), f = t - k;
      return stops[k].map((v, j) => Math.round(v + (stops[k + 1][j] - v) * f)); };
  })();
  function paint(canvas, rows, cols, at, scale) {
    canvas.width = cols; canvas.height = rows;
    const ctx = canvas.getContext("2d"), img = ctx.createImageData(cols, rows);
    for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) {
      const v = at(r, c), o = (r * cols + c) * 4;
      if (v === null) { img.data.set([11, 61, 46, 255], o); continue; }
      img.data.set([...ramp(scale(v)), 255], o);
    }
    ctx.putImageData(img, 0, 0);
  }
  let cur = null;
  async function show(entry) {
    document.querySelectorAll("[data-trace]").forEach(b => b.setAttribute("aria-pressed", String(b.dataset.trace === entry.folder)));
    const view = $("#tr-view");
    view.innerHTML = `<p class="tr-q">Loading ${esc(entry.model)}…</p>`;
    try { cur = await Recorded.load("../traces/" + entry.folder + "/"); }
    catch (e) { view.innerHTML = `<p class="tr-q">Could not read the trace files (${esc(e.message)}). Browsers only let a page read files it was served with, so open this page through <code>python -m http.server</code> in <code>docs/</code>.</p>`; return; }
    const m = cur.meta, T = cur.T, L = m.model.layers;
    view.innerHTML = `<div><h3>${esc(m.model.name)} · ${big(m.model.params)} parameters · recorded ${esc(m.recorded)}</h3><p class="tr-q">Question: ${esc(m.prompt)}</p></div>
      <div><h3>The answer, one token at a time</h3><p class="tr-q">Greedy decoding: each piece is the most likely next token. The mint line under each piece is its probability: full width means certain (hover for the top five).</p><div class="ans" id="ans"></div></div>
      <div class="tr-cols">
        <figure><figcaption>Size of the residual stream after every block (rows, block 0 at the top) at every prompt token (columns). The length of each vector, <span class="k" data-tex="\\lVert x^{(l)}_i\\rVert"></span>, on a log scale.</figcaption><canvas id="norms" style="aspect-ratio:${T} / ${Math.max(L, T / 6)}"></canvas></figure>
        <figure><figcaption id="att-cap"></figcaption><div class="att-ctl"><label>Block <input type="range" id="att-l" min="0" max="${L - 1}" value="${L - 1}"></label><label>Head <input type="range" id="att-h" min="0" max="${m.model.heads - 1}" value="0"></label><span id="att-v"></span></div><canvas id="att" style="aspect-ratio:1"></canvas></figure>
      </div>
      <div class="tr-links"><a href="steps.html?trace=${encodeURIComponent(entry.folder)}">See every step with these numbers</a></div>`;
    view.querySelectorAll(".k[data-tex]").forEach(el => K(el.dataset.tex, el));
    $("#ans").innerHTML = m.answer.map(a => { const tip = a.top.map(t => `${JSON.stringify(t.piece)} ${(t.p * 100).toFixed(1)}%`).join(", ");
      return `<span style="--p:${a.p.toFixed(3)}" title="${esc(tip)}">${esc(a.piece)}<span class="sr-only"> (${(a.p * 100).toFixed(0)}%)</span></span>`; }).join("");
    const N = m.stream_norms, lg = N.flat().map(v => Math.log(v + 1e-6)), lo = Math.min(...lg), hi = Math.max(...lg);
    paint($("#norms"), L, T, (r, c) => N[r][c], v => (Math.log(v + 1e-6) - lo) / (hi - lo || 1));
    const att = () => {
      const l = +$("#att-l").value, h = +$("#att-h").value, op = cur.byId[`L${l}.A${h}`];
      $("#att-v").textContent = `block ${l}, head ${h}`;
      $("#att-cap").textContent = `Attention weights: row i shows how much token i reads from each earlier token (the upper triangle is masked). ${T} by ${T} tokens.`;
      paint($("#att"), T, T, (r, c) => (c > r ? null : op.data[r * T + c]), v => Math.sqrt(v));
    };
    $("#att-l").addEventListener("input", att); $("#att-h").addEventListener("input", att); att();
  }
  function recorded() {
    const list = window.TRACE_INDEX || [], box = $("#recorded");
    if (!list.length) {
      box.innerHTML = `<div class="empty card"><p>No traces recorded yet. A browser cannot hold a 1–2 billion parameter model, so this page never pretends to run one: it shows numbers that the Python engine wrote down on your computer.</p><p>Run the commands above; the trace appears here and on the Every step page, labelled with the model, the date and how long it took.</p></div>`;
      return;
    }
    box.innerHTML = `<p class="sub">Each trace was written by <code>open_model.py trace</code>: the real tensors of one question, stored as float16.</p><div class="tr-pick">${list.map(t => `<button type="button" class="press" data-trace="${esc(t.folder)}" aria-pressed="false">${esc(t.model)}: ${esc(t.prompt.slice(0, 48))}${t.prompt.length > 48 ? "…" : ""}</button>`).join("")}</div><div class="tr-view card" id="tr-view" aria-live="polite"></div>`;
    box.querySelectorAll("[data-trace]").forEach(b => b.addEventListener("click", () => show(list.find(t => t.folder === b.dataset.trace))));
    show(list[list.length - 1]);
  }

  ladder(); parts(); diff(); cmds(); recorded();
  document.querySelectorAll(".k[data-tex]").forEach(el => K(el.dataset.tex, el));
  window.__scale = { get trace() { return cur; } };
})();
