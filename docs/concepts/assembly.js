/* Concept A - the assembly line. Builds the line from a real trace, wires every crate to the Tensor Inspector,
   and plays the run: stations light in order, each crate is "printed", then the answer comes off one token at a time. */
(function () {
  "use strict";
  const $ = s => document.querySelector(s), E = window.Engine, I = window.Inspector;
  const still = matchMedia("(prefers-reduced-motion: reduce)");
  const wait = ms => new Promise(r => setTimeout(r, still.matches ? 0 : ms));
  const tex = (s, el) => window.katex ? katex.render(s, el, { throwOnError: false, strict: "ignore" }) : (el.textContent = s);
  const ARROW = '<svg class="arrow" viewBox="0 0 22 12" aria-hidden="true"><path d="M1 6h18M15 2l4 4-4 4" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg>';

  const STATIONS = [
    { name: "Text in", what: "The sentence you typed", glyph: "\\text{abc}", out: "bytes", c: "--st-text" },
    { name: "Tokenizer", what: "Bytes merged into token ids", glyph: "\\mathrm{BPE}", out: "tokens", c: "--st-tokenizer" },
    { name: "Embedding", what: "A vector per token, plus its position", glyph: "W_E[t] + W_P[i]", out: "x0", c: "--st-embedding" },
    { name: "Block 0", what: "Attention, then MLP", glyph: "\\mathrm{Attn} \\to \\mathrm{MLP}", out: "L0.x_out", block: 0, c: "--st-block0" },
    { name: "Block 1", what: "The same recipe, its own weights", glyph: "\\mathrm{Attn} \\to \\mathrm{MLP}", out: "L1.x_out", block: 1, c: "--st-block1" },
    { name: "Output head", what: "Last position scored against every token", glyph: "h\\,W_E^{\\top}", out: "logits", c: "--st-head" },
    { name: "Softmax", what: "Scores turned into probabilities", glyph: "\\mathrm{softmax}(z)", out: "probs", c: "--st-softmax" },
    { name: "Sampler", what: "The next token is chosen", glyph: "\\arg\\max_v\\, p_v", out: "next", c: "--st-sampler" },
  ];

  let tr, check, ins, steps = [], block = 0, busy = false;

  function crate(op, size) {
    const b = document.createElement("button");
    b.type = "button"; b.className = "crate press"; b.dataset.op = op.id; b.setAttribute("aria-expanded", "false");
    b.setAttribute("aria-label", `Open ${op.label}, shape ${op.shape.join(" by ")}`);
    const cv = document.createElement("canvas"); I.heat(cv, op);
    if (size) { const g = I.grid(op); cv.style.width = Math.round(g.cols * size[0]) + "px"; cv.style.height = Math.round(g.rows * size[1]) + "px"; }
    b.append(cv);
    b.insertAdjacentHTML("beforeend", `<span class="nm">${I.esc(op.short || op.label.replace(/ \(block \d\)/, ""))}</span><span class="shp">${op.shape.join("×")}</span>`);
    b.addEventListener("click", () => { mark(op.id); ins.open(op.id, b); });
    return b;
  }
  function mark(id) { document.querySelectorAll(".crate").forEach(c => c.setAttribute("aria-expanded", String(c.dataset.op === id))); }

  function buildLine() {
    const ol = $("#line"); ol.innerHTML = '<li class="track" aria-hidden="true"></li>';
    STATIONS.forEach((s, k) => {
      const li = document.createElement("li"); li.className = "st"; li.dataset.k = k; li.style.setProperty("--c", `var(${s.c})`);
      li.innerHTML = `<div class="machine"><span class="lamp" aria-hidden="true"></span><div class="glyph"></div></div><div class="slot"></div><h3>${s.name}</h3><p>${s.what}</p>`;
      tex(s.glyph, li.querySelector(".glyph"));
      const slot = li.querySelector(".slot");
      if (s.out === "next") {
        const n = document.createElement("button"); n.type = "button"; n.className = "crate press next";
        n.innerHTML = `<span class="big"></span><span class="nm">Next token</span><span class="shp"></span>`;
        n.addEventListener("click", () => { const t = document.querySelector(".tok"); t && t.click(); t && t.focus(); });
        slot.append(n);
      } else slot.append(crate(tr.byId[s.out]));
      if (s.block !== undefined) {
        const o = document.createElement("button"); o.type = "button"; o.className = "open press"; o.textContent = "Open the machine";
        o.setAttribute("aria-pressed", String(s.block === block));
        o.addEventListener("click", () => { setBlock(s.block); document.getElementById("close-h").scrollIntoView({ behavior: still.matches ? "auto" : "smooth", block: "start" }); });
        li.append(o);
      }
      ol.append(li);
    });
  }
  function setNext(k) {
    const n = document.querySelector(".crate.next"); if (!n || !steps[k]) return;
    n.querySelector(".big").textContent = I.show(steps[k].piece).replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/&amp;/g, "&");
    n.querySelector(".shp").textContent = (steps[k].p * 100).toFixed(1) + "%";
    n.setAttribute("aria-label", `Next token ${steps[k].piece}, probability ${(steps[k].p * 100).toFixed(1)} percent. Show the answer.`);
  }

  function buildCell() {
    const L = `L${block}.`, prev = block === 0 ? "x0" : `L${block - 1}.x_out`, S = [1, 4], A = [4, 4];
    const ol = $("#cell"); ol.innerHTML = "";
    $("#close-name").textContent = `block ${block}`;
    const lane = (title, sub, parts, colour) => {
      const li = document.createElement("li"); li.className = "lane"; li.style.setProperty("--c", `var(${colour})`);
      li.innerHTML = `<h3>${title}<small>${sub}</small></h3><div class="ops"></div>`;
      const ops = li.querySelector(".ops");
      parts.forEach((p, k) => {
        if (k) ops.insertAdjacentHTML("beforeend", p === "+" ? "" : ARROW);
        if (p === "+") { ops.insertAdjacentHTML("beforeend", `<span class="plus" title="residual add" aria-label="plus, the residual connection">+</span>`); return; }
        if (Array.isArray(p)) {
          const box = document.createElement("div"); box.className = p.heads ? "heads" : "stack";
          p.forEach(id => box.append(crate(tr.byId[id], p.heads ? A : S))); ops.append(box); return;
        }
        ops.append(crate(tr.byId[p], tr.byId[p].shape[1] === tr.T ? A : S));
      });
      ol.append(li);
    };
    const heads = [0, 1, 2, 3].map(h => `${L}A${h}`); heads.heads = true;
    lane("Attention", "Tokens look back at earlier tokens. Four heads look for different things.", [prev, L + "ln1", [L + "Q", L + "K", L + "V"], heads, L + "heads", L + "attn_out", "+", L + "x_mid"], "--st-head");
    lane("MLP", "Each token on its own: widened to 256 features, bent by GELU, narrowed back to 64.", [L + "x_mid", L + "ln2", L + "mlp_pre", L + "mlp_act", L + "mlp_out", "+", L + "x_out"], block ? "--st-block1" : "--st-block0");
    document.querySelector(".seg").style.setProperty("--c", `var(${block ? "--st-block1" : "--st-block0"})`);
    document.querySelectorAll(".seg button").forEach(b => b.setAttribute("aria-pressed", String(+b.dataset.block === block)));
    document.querySelectorAll(".st .open").forEach((b, k) => b.setAttribute("aria-pressed", String(k === block)));
    if (ins && ins.current) mark(ins.current);
  }
  function setBlock(b) { block = b; buildCell(); }

  function answer(animate) {
    const box = $("#answer"); box.innerHTML = "";
    steps.forEach((s, k) => box.append(tok(s, k, animate)));
  }
  function tok(s, k, animate) {
    const b = document.createElement("button"); b.type = "button"; b.className = "tok press" + (animate ? " is-new" : "");
    const end = s.piece === "<|end|>";
    b.textContent = end ? "⏎ end" : s.piece; if (end) { b.style.fontFamily = "var(--mono)"; b.style.fontSize = "0.55em"; b.style.color = "var(--ink-2)"; b.style.alignSelf = "center"; }
    b.setAttribute("aria-pressed", "false"); b.setAttribute("aria-label", `${end ? "end of answer" : JSON.stringify(s.piece)}, token ${k + 1}, probability ${(s.p * 100).toFixed(1)} percent`);
    b.addEventListener("click", () => { document.querySelectorAll(".tok").forEach(t => t.setAttribute("aria-pressed", String(t === b))); cands(k); dialStep = k; dials(); });
    return b;
  }
  function cands(k) {
    const s = steps[k];
    $("#cands").innerHTML = `<h3>Token ${k + 1}: what the model weighed</h3><ol>${s.top.map(c => `<li><span style="white-space:pre">${I.show(c.piece)}</span><span class="bar" style="transform:scaleX(${c.p.toFixed(4)})"></span><span class="p">${(c.p * 100).toFixed(1)}%</span></li>`).join("")}</ol>`;
  }

  // ---------------------------------------------------------------- hero: the sentence as the model sees it
  const HUES = ["--st-text", "--st-tokenizer", "--st-embedding", "--st-block0", "--st-block1", "--st-head", "--st-softmax", "--st-sampler"];
  function tape() {
    const box = $("#tape"), x0 = tr.byId.x0, D = tr.D;
    box.innerHTML = `<p class="tape-cap">${tr.T} tokens × ${D} numbers: the residual stream as it enters block 0. Each strip is one token's real row; click one to inspect it.</p><ol></ol>`;
    const ol = box.querySelector("ol");
    tr.pieces.forEach((p, t) => {
      const li = document.createElement("li"); li.style.setProperty("--c", `var(${HUES[t % HUES.length]})`);
      li.innerHTML = `<button type="button" class="tape-row press" aria-label="Token ${t}: ${I.esc(p)}, id ${tr.ids[t]}. Open the stream in the Tensor Inspector"><span class="chip">${I.show(p)}</span><span class="id">${tr.ids[t]}</span><canvas aria-hidden="true"></canvas></button>`;
      const row = { id: "x0row", shape: [D], data: x0.data.slice(t * D, t * D + D), stage: "embedding", _scale: I.scaleOf(x0) };
      I.heat(li.querySelector("canvas"), row);
      li.querySelector("button").addEventListener("click", e => { mark("x0"); ins.open("x0", e.currentTarget); });
      li.style.animationDelay = `${t * 50}ms`;
      ol.append(li);
    });
  }

  // ---------------------------------------------------------------- the sampler's dials
  let dialStep = 0;
  const mulberry = seed => { let a = seed >>> 0; return () => { a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; };
  const opts = () => ({ temperature: +$("#temp").value, topK: +$("#topk").value || 0, topP: +$("#topp").value });
  function dials() {
    const o = opts(), s = steps[dialStep]; if (!s) return;
    $("#t-v").textContent = o.temperature.toFixed(2); $("#k-v").textContent = o.topK ? o.topK : "off"; $("#p-v").textContent = o.topP.toFixed(2);
    const r = E.sampleNext(s.z, o, () => 0.5), raw = r.raw, fin = r.final;
    const ord = raw.map((_, i) => i).sort((a, b) => raw[b] - raw[a]).slice(0, 12);
    let alive = 0, H = 0; fin.forEach(p => { if (p > 0) { alive++; H -= p * Math.log2(p); } });
    const top = ord[0];
    const note = o.temperature === 0
      ? `τ = 0 is greedy decoding: the top token gets 100% and the answer is the same every time.`
      : `Top token ${I.show(E.piece(top))}: ${(raw[top] * 100).toFixed(1)}% before the dials, ${(fin[top] * 100).toFixed(1)}% after. ${alive.toLocaleString()} of ${raw.length} tokens can still be drawn; the uncertainty (entropy) is ${H.toFixed(2)} bits.`;
    const before = E.decode(s.ctx.slice(tr.T)).trim();
    $("#dist").innerHTML = `<h3>Choosing token ${dialStep + 1} of the answer${before ? `, after <q>${I.esc(before)}</q>` : ""}</h3>
      <div class="drow head"><span>Token</span><span>Before the dials (outline), after (filled)</span><span>after</span><span>before</span></div>
      ${ord.map(i => { const cut = fin[i] === 0; return `<div class="drow${cut ? " cut" : ""}"><span class="tk">${I.show(E.piece(i))}</span><span class="dbar"><i class="raw" style="transform:scaleX(${raw[i].toFixed(4)})"></i><i class="fin" style="transform:scaleX(${fin[i].toFixed(4)})"></i></span><span class="p">${cut ? "cut" : (fin[i] * 100).toFixed(1) + "%"}</span><span class="p dim">${(raw[i] * 100).toFixed(1)}%</span></div>`; }).join("")}
      <p class="dnote" aria-live="polite">${note}</p>`;
  }
  function sampleAnswer() {
    const o = opts(), seed = +$("#seed").value || 0, rand = mulberry(seed), ids = tr.ids.slice(), out = [];
    for (let n = 0; n < 32; n++) {
      const z = E.logitsFor("aligned", ids.slice(-E.config.context_length)), r = E.sampleNext(z, o, rand);
      const best = r.raw.indexOf(Math.max(...r.raw));
      out.push({ id: r.id, piece: E.piece(r.id), p: r.final[r.id], top: r.id === best });
      if (out[out.length - 1].piece === "<|end|>") break;
      ids.push(r.id);
    }
    const off = out.filter(t => !t.top && t.piece !== "<|end|>").length;
    $("#sampled").innerHTML = `<p class="scap">Seed ${seed}, τ = ${o.temperature.toFixed(2)}, top-k ${o.topK || "off"}, top-p ${o.topP.toFixed(2)}: ${off} of ${out.length} tokens were not the most likely one. <span class="key"><i class="k1"></i>most likely</span><span class="key"><i class="k2"></i>picked by the dice</span></p>
      <div class="stoks">${out.map((t, k) => t.piece === "<|end|>" ? `<span class="st-end">⏎ end</span>` : `<span class="stok${t.top ? "" : " off"}" style="animation-delay:${still.matches ? 0 : k * 40}ms" title="p = ${(t.p * 100).toFixed(1)}%">${I.esc(t.piece)}</span>`).join("")}</div>`;
  }

  function compute(prompt) {
    tr = Trace.run(prompt); check = Trace.verify(tr);
    // short names for the crates
    tr.ops.forEach(o => { o.short = { bytes: "Bytes", tokens: "Token ids", x0: "Stream", logits: "Scores", probs: "Probabilities", h_final: "Final norm", tok_emb: "Token emb.", pos_emb: "Position emb." }[o.id]
      || o.label.replace(/ \(block \d\)/, "").replace(/^Residual stream after block \d$/, "Stream out").replace("Residual stream after attention", "Stream").replace("Residual stream, start", "Stream in").replace(/^Attention weights, head (\d)/, "Head $1").replace("Attention output", "Mixed back").replace("Heads, joined", "Heads joined").replace("Layer norm", "Norm").replace("Queries Q", "Q").replace("Keys K", "K").replace("Values V", "V"); });
    // the answer, greedily, one forward pass per token so every token has its real probability list
    const ids = tr.ids.slice(); steps = [];
    for (let n = 0; n < 28; n++) {
      const z = E.logitsFor("aligned", ids.slice(-E.config.context_length)), p = E.softmax(z);
      const ord = p.map((_, i) => i).sort((a, b) => p[b] - p[a]).slice(0, 5);
      steps.push({ id: ord[0], piece: E.piece(ord[0]), p: p[ord[0]], z, ctx: ids.slice(), top: ord.map(i => ({ piece: E.piece(i), p: p[i] })) });
      if (E.piece(ord[0]) === "<|end|>") break;
      ids.push(ord[0]);
    }
    if (ins) ins.el.remove();
    ins = I.create(tr, { verify: check, onClose: () => mark(null), onNavigate: id => mark(id) });
  }

  async function run(e) {
    e && e.preventDefault();
    if (busy) return;
    const prompt = $("#prompt").value.trim();
    if (!prompt) { $("#status").textContent = "Type a sentence first, then run the line."; $("#prompt").focus(); return; }
    busy = true; $(".run").disabled = true;
    compute(prompt); tape(); buildLine(); buildCell(); $("#answer").innerHTML = ""; $("#cands").innerHTML = ""; dialStep = 0; dials(); $("#sampled").innerHTML = "";
    const cut = E.encode(E.formatPrompt(prompt)).length > E.config.context_length ? " Only the last 64 tokens fit the context window." : "";
    $("#status").textContent = `${tr.T} tokens in. Largest gap between the two implementations: ${check.worst.toExponential(1)}.${cut}`;
    const sts = document.querySelectorAll(".st"), belts = document.querySelectorAll(".st .crate");
    for (let k = 0; k < sts.length; k++) {
      sts[k].classList.add("is-on"); await wait(260);
      if (k === sts.length - 1) setNext(0);
      belts[k].classList.remove("is-new"); void belts[k].offsetWidth; belts[k].classList.add("is-new");
      await wait(140); sts[k].classList.remove("is-on");
    }
    const ret = document.querySelector(".return"), box = $("#answer");
    ret.classList.add("is-on");
    for (let k = 0; k < steps.length; k++) { setNext(k); box.append(tok(steps[k], k, true)); await wait(110); }
    ret.classList.remove("is-on");
    box.querySelector(".tok").click();
    busy = false; $(".run").disabled = false;
  }

  function init() {
    compute($("#prompt").value.trim()); tape(); buildLine(); buildCell(); setNext(0); answer(false);
    ["#temp", "#topk", "#topp"].forEach(id => $(id).addEventListener("input", dials));
    $("#sample").addEventListener("click", () => { sampleAnswer(); $("#seed").value = +$("#seed").value + 1; });
    document.querySelectorAll("[data-preset]").forEach(b => b.addEventListener("click", () => { const [t, k, q] = b.dataset.preset.split(","); $("#temp").value = t; $("#topk").value = k; $("#topp").value = q; dials(); }));
    document.querySelectorAll(".dials .k").forEach(el => tex(el.dataset.t, el));
    document.querySelector(".tok") && document.querySelector(".tok").click();
    $("#status").textContent = `${tr.T} tokens in, ${steps.length} out. Every crate re-derived independently: largest gap ${check.worst.toExponential(1)}.`;
    $("#ask").addEventListener("submit", run);
    document.querySelectorAll(".seg button").forEach(b => b.addEventListener("click", () => setBlock(+b.dataset.block)));
    if (new URLSearchParams(location.search).has("inspect")) { const id = new URLSearchParams(location.search).get("inspect"); const c = document.querySelector(`.crate[data-op="${CSS.escape(id)}"]`); c ? c.click() : ins.open(id); }
  }
  init();
})();
