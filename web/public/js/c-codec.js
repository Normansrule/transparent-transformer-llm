/* Track C: encode and decode, every decision measured (docs/learn/codec.html). The build computed and checked the
   measured tables (#cd-data); the beams step by step, "Try it" and "Ask the lesson model" run docs/engine.js here.
   Every number is a button (why.js): press it to see its recipe and what it was made from. */
(function () {
  "use strict";
  const $ = s => document.querySelector(s), $$ = s => Array.from(document.querySelectorAll(s));
  const X = JSON.parse($("#cd-data").textContent), E = window.Engine, C = window.CODEC, WHY = window.WHY, MO = window.MO;
  const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
  const K = n => Math.round(n).toLocaleString("en"), hex = C.hex;
  const vis = s => String(s).replace(/ /g, "␣").replace(/\n/g, "↵");
  const S = { base: "hex", k: X.sweep.length - 1, dec: "greedy" };
  let uid = 0;
  const num = (shown, spec) => { const k = "cd" + (uid++); WHY.add(k, spec); return `<button type="button" class="why-n" data-why="${k}">${esc(shown)}</button>`; };
  const fmtB = b => (S.base === "hex" ? hex(b) : S.base === "dec" ? String(b) : b.toString(2).padStart(8, "0"));

  // ------------------------------------------------------------------ 1. the raw input
  const RAW = X.raw, BYTE = [];                   // BYTE[i] = { b, ch index }
  RAW.forEach((r, ci) => r.bytes.forEach(b => BYTE.push({ b, ci })));
  function byteSpec(i) {
    const { b, ci } = BYTE[i], r = RAW[ci];
    return { title: `byte ${i}`, value: `${hex(b)} (hex) = ${b} = ${b.toString(2).padStart(8, "0")}`,
      eq: String.raw`${r.ch === " " ? "\\text{(space)}" : "\\texttt{" + r.ch.replace(/[\\{}$&#^_%~]/g, m => "\\" + m) + "}"} \to \text{${r.u}} = ${r.cp} < 128 \Rightarrow \text{one byte } 0\,${b.toString(2).padStart(8, "0").slice(1)}_2 = ${b}`,
      shape: `1 of the question's ${BYTE.length} bytes`, note: `Character ${ci + 1} of ${RAW.length}, “${esc(vis(r.ch))}”. Code points below U+0080 take one UTF-8 byte whose first bit is 0; the other seven bits are the code point itself.`,
      root: "the raw text: the bytes the keyboard and the file hold, before any model or any choice", src: "codec.js raw() = TextEncoder (UTF-8)" };
  }
  function drawRaw() {
    let bi = 0;
    $("#cd-raw").innerHTML = RAW.map(r => {
      const cells = r.bytes.map(() => { const i = bi++; return num(fmtB(BYTE[i].b), byteSpec(i)); }).join("");
      return `<div class="cd-ch"><b>${esc(vis(r.ch))}</b><small>${r.u}</small>${cells}</div>`;
    }).join("");
    $("#cd-raw-cap").textContent = `${RAW.length} characters, ${BYTE.length} bytes. The top line is the character, then its Unicode code point, then the UTF-8 byte that stores it. This row of bytes is all the model will ever be given.`;
  }
  $$("[data-base]").forEach(b => b.addEventListener("click", () => { S.base = b.dataset.base; $$("[data-base]").forEach(x => x.setAttribute("aria-pressed", x === b)); drawRaw(); }));
  drawRaw();
  if (MO) MO.reveal($$("#cd-raw .cd-ch"), { y: 10, gap: 18 });

  // ------------------------------------------------------------------ 2. carried into tokens; the sweep
  const SW = X.sweep;
  const swSpec = (r, key) => {
    const at = `${r.merges} merges`;
    switch (key) {
      case "vocab": return { title: `vocabulary, ${at}`, value: K(r.vocab), eq: String.raw`V = 256 + k + 3 = 256 + ${r.merges} + 3 = ${r.vocab}`, note: "256 byte values, one new token per merge, and the 3 special tokens.", root: "a count of the tokenizer's own table", src: "codec.py merge_sweep" };
      case "q": return { title: `tokens in the question, ${at}`, value: String(r.q_tokens), eq: String.raw`T = |\mathrm{encode}_k(\text{question})| = ${r.q_tokens}`, shape: `ids ${r.q_ids.join(", ")}`, note: `The ${BYTE.length} raw bytes, cut by the first ${r.merges} merges.`, from: [{ label: `the ${BYTE.length} raw bytes`, spec: byteSpec(0) }], src: "engine.js encodeUpTo(question, k)" };
      case "corpus": return { title: `tokens in the corpus, ${at}`, value: K(r.corpus_tokens), eq: String.raw`\text{tokens} = \sum_{\text{words}} |\mathrm{encode}_k(w)| = ${K(r.corpus_tokens)}`, note: `The lesson model's whole training text, data/pretrain.txt (${K(X.corpusBytes)} bytes), cut word by word.`, root: "a count over the training text", src: "codec.js sweep()" };
      case "bpt": return { title: `bytes per token, ${at}`, value: r.bytes_per_token.toFixed(2), eq: String.raw`\bar b = \frac{${K(X.corpusBytes)}}{${K(r.corpus_tokens)}} = ${r.bytes_per_token.toFixed(3)}`, from: [{ label: "tokens in the corpus", spec: swSpec(r, "corpus") }], src: "codec.js sweep()" };
      case "scores": return { title: `attention scores per head, ${at}`, value: String(r.q_scores), eq: String.raw`\tfrac{T(T+1)}{2} = \tfrac{${r.q_tokens} \times ${r.q_tokens + 1}}{2} = ${r.q_scores}`, note: "Each token compares itself with itself and every earlier token: a triangle. Per head, per block; the lesson model has 4 heads × 2 blocks.", from: [{ label: "tokens in the question", spec: swSpec(r, "q") }], src: "codec.js sweep()" };
      case "embed": return { title: `embedding numbers, ${at}`, value: K(r.embed_numbers), eq: String.raw`V \times d = ${r.vocab} \times ${X.d} = ${K(r.embed_numbers)}`, note: "One row of d numbers per token. The lesson model ties input and output, so the table is counted once.", from: [{ label: "the vocabulary", spec: swSpec(r, "vocab") }], src: "codec.js sweep()" };
      case "window": return { title: `the window's reach, ${at}`, value: `${Math.round(r.window_bytes)} bytes`, eq: String.raw`${X.ctx} \text{ tokens} \times ${r.bytes_per_token.toFixed(3)} = ${r.window_bytes.toFixed(1)} \text{ bytes}`, note: `The model sees at most ${X.ctx} tokens. Bigger tokens let it see more text at once.`, from: [{ label: "bytes per token", spec: swSpec(r, "bpt") }], src: "codec.js sweep()" };
    }
  };
  function drawSweep() {
    $("#cd-sweep").innerHTML = `<thead><tr><th>merges k</th><th>vocabulary</th><th>question tokens</th><th>corpus tokens</th><th>bytes per token</th><th>scores per head</th><th>embedding numbers</th><th>window reach</th></tr></thead>
      <tbody>${SW.map((r, i) => `<tr${i === S.k ? ' class="on"' : ""}><td>${r.merges}</td><td>${num(K(r.vocab), swSpec(r, "vocab"))}</td><td>${num(r.q_tokens, swSpec(r, "q"))}</td><td>${num(K(r.corpus_tokens), swSpec(r, "corpus"))}</td><td>${num(r.bytes_per_token.toFixed(2), swSpec(r, "bpt"))}</td><td>${num(r.q_scores, swSpec(r, "scores"))}</td><td>${num(K(r.embed_numbers), swSpec(r, "embed"))}</td><td>${num(Math.round(r.window_bytes) + " B", swSpec(r, "window"))}</td></tr>`).join("")}</tbody>`;
  }
  function drawCarry(anim) {
    const r = SW[S.k];
    $("#cd-k-v").textContent = `${r.merges} (vocabulary ${r.vocab})`;
    let at = 0;
    const toks = r.q_ids.map((id, i) => {
      const bs = r.q_bytes[i], from = at; at += bs.length;
      const spec = { title: `token ${i}: id ${id}`, value: `“${vis(r.q_pieces[i])}”`, eq: String.raw`\text{bytes } ${bs.map(hex).join("\\ ")} \to \text{id } ${id}`,
        note: id < 256 ? "A single byte: no merge covers it at this level, so its id is the byte's value." : `A merged token: merge ${id - 256 + 1} of the lesson tokenizer. It covers bytes ${from} to ${at - 1} of the raw input.`,
        from: bs.map((b, j) => ({ label: `byte ${from + j} = ${hex(b)} “${vis(String.fromCharCode(b))}”`, spec: byteSpec(from + j) })), src: "engine.js encodeUpTo / mergeSteps" };
      return `<span class="cd-tok${id >= 256 ? " m" : ""}" style="--n:${bs.length}">${num(vis(r.q_pieces[i]), spec)}<small>${id}</small><i>${bs.map(hex).join(" ")}</i></span>`;
    });
    const sp = (s, id) => `<span class="cd-tok sp"><b>${esc(s)}</b><small>${id}</small><i>no bytes</i></span>`;
    $("#cd-carry").innerHTML = `<p class="small">The same ${BYTE.length} bytes, now ${r.q_tokens} tokens. The chat template adds two special tokens around them; they are not made of bytes, so no text can fake them.</p>
      <div class="cd-toks">${sp("<|user|>", X.special[0].id)}${toks.join("")}${sp("<|assistant|>", X.special[1].id)}</div>`;
    drawSweep();
    if (anim && MO) MO.reveal($$("#cd-carry .cd-tok"), { y: 12, gap: Math.max(12, 260 / r.q_tokens), scale: 0.92 });
  }
  $("#cd-k").addEventListener("input", e => { S.k = +e.target.value; drawCarry(true); });
  drawCarry(false);

  // the curve: question tokens (line) and window reach (bars)
  function drawCurve() {
    const sv = $("#cd-curve"), W = Math.max(280, sv.clientWidth || 600), H = 180, L = 40, Bm = 28, n = SW.length, TOP = 24;
    const xs = i => L + (W - L - 16) * (i + 0.5) / n, maxT = SW[0].q_tokens, maxW = Math.max(...SW.map(r => r.window_bytes));
    const yT = v => TOP + (H - TOP - Bm) * (1 - v / maxT), yW = v => TOP + (H - TOP - Bm) * (1 - v / maxW);
    sv.setAttribute("viewBox", `0 0 ${W} ${H}`); sv.style.height = H + "px";
    const bw = (W - L - 16) / n * 0.42;
    sv.innerHTML = `${SW.map((r, i) => `<rect class="cd-bar" x="${xs(i) - bw / 2}" y="${yW(r.window_bytes)}" width="${bw}" height="${H - Bm - yW(r.window_bytes)}" rx="3"></rect>`).join("")}
      <polyline class="cd-line" points="${SW.map((r, i) => `${xs(i)},${yT(r.q_tokens)}`).join(" ")}"></polyline>
      ${SW.map((r, i) => `<circle class="cd-dot" cx="${xs(i)}" cy="${yT(r.q_tokens)}" r="4"></circle><text class="cd-tx" x="${xs(i)}" y="${yT(r.q_tokens) - 9}">${r.q_tokens}</text><text class="cd-ax" x="${xs(i)}" y="${H - 9}">${r.merges}</text>`).join("")}
      <text class="cd-ax" x="4" y="${H - 9}" text-anchor="start">k</text>`;
    if (MO) { MO.draw(sv.querySelector(".cd-line"), { duration: 900 }); MO.pop(Array.from(sv.querySelectorAll(".cd-dot")), { gap: 90, from: 0 }); }
  }
  drawCurve();

  // ------------------------------------------------------------------ 3. characters, bytes or BPE
  const NAME = { char: "characters", byte: "bytes", bpe: "BPE (40 merges)" };
  $("#cd-bits").innerHTML = `<thead><tr><th>encoding</th><th>vocabulary</th><th>weights</th><th>steps to write the 8 lines</th><th>loss per token</th><th>total surprise</th><th>bits per byte</th></tr></thead><tbody>${["char", "byte", "bpe"].map(k => {
    const b = X.bits[k];
    const tot = { title: `total surprise, ${NAME[k]}`, value: `${b.nats.toFixed(3)} nats`, eq: String.raw`-\sum_{\text{lines}} \sum_t \ln p(\text{token}_{t+1}) = ${b.nats.toFixed(4)} \text{ nats} = ${(b.nats / Math.LN2).toFixed(3)} \text{ bits}`, note: "Every prediction on all eight lines, added up. The models were trained on these lines, so this is how well each one learned them, not how it does on new text.", root: "the trained model run on its eight lines", src: "slm.js forward + loss" };
    return `<tr><td>${NAME[k]}</td><td>${b.vocab}</td><td>${K(b.params)}</td><td>${num(b.tokens, { title: `steps, ${NAME[k]}`, value: String(b.tokens), eq: String.raw`\sum_{\text{lines}} (T - 1) = ${b.tokens}`, note: "One forward pass per predicted token.", root: "a count", src: "slm.js tok.encode" })}</td>
      <td>${num(b.perTok.toFixed(4), { title: `loss per token, ${NAME[k]}`, value: b.perTok.toFixed(4), eq: String.raw`\frac{${b.nats.toFixed(4)}}{${b.tokens}} = ${b.perTok.toFixed(4)}`, from: [{ label: "total surprise", spec: tot }], src: "slm.js loss" })}</td>
      <td>${num(b.nats.toFixed(3), tot)}</td><td>${num(b.bpb.toFixed(4), { title: `bits per byte, ${NAME[k]}`, value: b.bpb.toFixed(4), eq: String.raw`\frac{${b.nats.toFixed(4)} / \ln 2}{${b.bytes} \text{ bytes}} = ${b.bpb.toFixed(4)}`, note: "The same 8 lines are the same bytes whatever the encoding, so this compares fairly. (The first token of each line is given, not predicted: a little more text under BPE.)", from: [{ label: "total surprise", spec: tot }], src: "codec.py bits_per_byte" })}</td></tr>`;
  }).join("")}</tbody>`;

  // ------------------------------------------------------------------ 4. the template
  const ansCard = (title, pieces, text, note) => `<section class="ns-card"><h4>${title}</h4><p class="cd-prompt">${pieces}</p><p class="cd-ans">${esc(text)}</p><p class="small">${note}</p></section>`;
  const qP = `<span class="cd-mk">&lt;|user|&gt;</span>${esc(X.q)}<span class="cd-mk">&lt;|assistant|&gt;</span>`;
  $("#cd-tmpl").innerHTML = ansCard("With the chat template", qP, X.greedy, `Greedy decoding. It answers, then writes &lt;|end|&gt; (id ${X.end}) and stops.`) +
    ansCard("Without it: the bare question", esc(X.q), X.bare, X.bareStopped ? "It stopped by itself." : "It never writes &lt;|end|&gt;: without the markers it does not know an answer was asked for, so it keeps going like pretraining text until the 40-token limit.");

  // ------------------------------------------------------------------ 5. the way out
  const dSpec = (d, key) => ({
    distinct: { title: `different answers, ${d.label}`, value: `${d.distinct} of 20`, eq: String.raw`|\{\text{answer}(s) : s = 1, \dots, 20\}| = ${d.distinct}`, note: `20 draws with seeds 1 to 20 (Engine.sampleNext, the browser's seeded generator), each up to 40 tokens.${d.top.length ? " Most common: “" + esc(d.top[0][0]) + "” (" + d.top[0][1] + "×)." : ""}`, root: "counted over the 20 draws", src: "codec.js sample()" },
    greedy: { title: `draws equal to the greedy answer, ${d.label}`, value: `${d.greedy} of 20`, eq: String.raw`\#\{s : \text{answer}(s) = \text{greedy}\} = ${d.greedy}`, root: "counted over the 20 draws", src: "codec.js sample()" },
    lp: { title: `the model's own log-probability per token, ${d.label}`, value: d.perToken.toFixed(3), eq: String.raw`\frac{1}{20}\sum_s \frac{1}{n_s}\sum_t \log p_{\tau=1}(y_t) = ${d.perToken.toFixed(3)} \quad \Rightarrow \ e^{${d.perToken.toFixed(3)}} = ${(100 * Math.exp(d.perToken)).toFixed(1)}\%`, note: "Scored by the plain model (temperature 1, nothing cut), so all settings are judged the same way. Closer to 0 = answers the model itself finds likelier.", root: "the model's log-softmax at every drawn token", src: "codec.js sample()" },
    kept: { title: `tokens still allowed per step, ${d.label}`, value: d.kept.toFixed(1), eq: String.raw`\frac{1}{20}\sum_s \frac{1}{n_s}\sum_t |\{v : p'_t(v) > 0\}| = ${d.kept.toFixed(1)}`, note: "How many of the 768 tokens could still be drawn. Temperature alone never removes any; top-k and top-p cut the tail.", root: "counted at every step", src: "codec.js sample()" },
  })[key];
  $("#cd-draws").innerHTML = `<thead><tr><th>choice</th><th>most common answer</th><th>different answers</th><th>same as greedy</th><th>log p per token</th><th>tokens allowed</th></tr></thead><tbody>${X.draws.map(d => `<tr><td>${esc(d.label)}</td><td class="cd-a">${esc(d.top[0][0])}</td><td>${num(d.distinct + "/20", dSpec(d, "distinct"))}</td><td>${num(d.greedy + "/20", dSpec(d, "greedy"))}</td><td>${num(d.perToken.toFixed(3), dSpec(d, "lp"))}</td><td>${num(d.kept.toFixed(1), dSpec(d, "kept"))}</td></tr>`).join("")}
    ${[2, 4, 8].map(Wd => { const b = X.beams[Wd][0]; return `<tr><td>Beam ${Wd}</td><td class="cd-a">${esc(b.text)}</td><td>1/1</td><td>${b.text === X.greedy ? "yes" : "no"}</td><td>${num((b.score / b.n).toFixed(3), { title: `beam ${Wd}: best answer's log-probability per token`, value: (b.score / b.n).toFixed(3), eq: String.raw`\frac{${b.score.toFixed(4)}}{${b.n}} = ${(b.score / b.n).toFixed(4)}`, note: "Beam search has no randomness: one answer. Its total is checked against Python's beam_search to 0.0001.", root: "the model's log-probabilities, summed", src: "codec.js beam() = sampling.py beam_search" })}</td><td>${Wd}</td></tr>`; }).join("")}</tbody>`;
  $("#cd-beams").innerHTML = `<thead><tr><th>beam</th><th>total log p</th><th>tokens</th><th>finished</th><th>answer</th></tr></thead><tbody>${X.beams[8].map((b, i) => `<tr${i === 0 ? ' class="on"' : ""}><td>${i + 1}</td><td>${num(b.score.toFixed(3), { title: `beam ${i + 1} of 8: total log-probability`, value: b.score.toFixed(3), eq: String.raw`\sum_t \log p(y_t \mid y_{<t}) = ${b.score.toFixed(4)} \Rightarrow p = ${b.score > -50 ? Math.exp(b.score).toExponential(2).replace("e", "\\times 10^{") + "}" : "\\approx 0"}`, root: "the sum of the model's log-probabilities along the answer", src: "codec.js beam(width 8)" })}</td><td>${b.n}</td><td>${b.done ? "yes" : "no, 40-token limit"}</td><td class="cd-a">${esc(b.text)}</td></tr>`).join("")}</tbody>`;

  // the beams, step by step (computed here, in the browser)
  const w = E.weights("aligned");
  let TR = null;
  const piece = id => (id === X.end ? "<|end|>" : vis(E.piece(id)));
  function beamTrace() { if (!TR) TR = C.beam(E, w, X.prompt, 4, 7, X.end, { trace: true }).trace; return TR; }
  function drawBeam(n) {
    const tr = beamTrace().slice(0, n);
    $("#cd-beam").innerHTML = tr.map((st, s) => `<div class="cd-col"><p class="cd-st">step ${s + 1}</p>${st.cand.slice().sort((a, b) => b.score - a.score).map(c => `<div class="cd-cand${c.kept ? " kept" : ""}"><span class="cd-pc">${esc(piece(c.tok))}</span><span class="cd-sc">${num(c.score.toFixed(2), { title: `candidate “${piece(c.tok)}” at step ${s + 1}`, value: c.score.toFixed(3),
      eq: String.raw`\underbrace{${(c.score - c.lp).toFixed(3)}}_{\text{beam so far}} + \underbrace{${c.lp.toFixed(3)}}_{\log p(\text{“${piece(c.tok).replace(/[\\{}$&#^_%~]/g, "")}”})} = ${c.score.toFixed(3)}`, note: `${c.kept ? "Kept: among the 4 best totals." : "Dropped: 4 other totals are higher."} The beam it extends: “${esc(E.decode(c.parent).trim() || "(the start of the answer)")}”.`, root: "the model's log-probabilities", src: "codec.js beam()" })}</span></div>`).join("")}</div>`).join("");
  }
  drawBeam(beamTrace().length);
  $("#cd-beam-play").addEventListener("click", () => {
    const n = beamTrace().length;
    if (!MO || !MO.on()) { drawBeam(n); return; }
    let i = 0; const go = () => { drawBeam(++i); const cols = $$("#cd-beam .cd-col"); MO.reveal(Array.from(cols[cols.length - 1].children), { y: 10, gap: 40, scale: 0.94 }); if (i < n) setTimeout(go, 700); };
    go();
  });

  // ------------------------------------------------------------------ 6. back to text
  const backBytes = X.ans.filter(a => a.bytes.length);
  $("#cd-back").innerHTML = `<p class="small">The greedy answer's ${X.ans.length} ids, each turned back into its bytes; UTF-8 turns the bytes into text. The last id is &lt;|end|&gt;: it has no bytes, it only says stop.</p>
    <div class="cd-toks">${X.ans.map((a, i) => `<span class="cd-tok${a.id >= 256 && a.id !== X.end ? " m" : ""}${a.id === X.end ? " sp" : ""}">${num(vis(a.piece), { title: `answer token ${i + 1}: id ${a.id}`, value: `“${vis(a.piece)}”`, eq: a.bytes.length ? String.raw`\text{id } ${a.id} \to \text{bytes } ${a.bytes.map(hex).join("\\ ")}` : String.raw`\text{id } ${a.id} = \langle|\text{end}|\rangle`, note: "The id the greedy choice picked at this step: the largest of the 768 log-probabilities.", root: "the model's choice at this step", src: "engine.js generate(temperature 0)" })}<small>${a.id}</small><i>${a.bytes.map(hex).join(" ") || "stop"}</i></span>`).join("")}</div>
    <p class="cd-ans">${esc(X.greedy)}</p>
    <section class="ns-card"><h4>When a token is only part of a character</h4><p>“🙂” is code point U+1F642, four UTF-8 bytes. The lesson tokenizer never merged them, so it is four tokens: ${X.emo.map(i => `<code>${i}</code>`).join(" ")} (F0 9F 99 82). A decoder that has seen only the first two cannot show a character yet: decoding <code>${X.emo[0]} ${X.emo[1]}</code> gives the replacement character “\uFFFD”. Streaming decoders hold back incomplete bytes for exactly this reason.</p></section>`;

  // ------------------------------------------------------------------ by hand: step 1 of the beam
  (function hand() {
    const st = beamTrace(), s1 = st[0].cand, s2 = st[1].cand.slice().sort((a, b) => b.score - a.score);
    const top = s2.slice(0, 4);
    $("#cd-hand").innerHTML = `<ol class="cd-hand">
      <li><p>Start: one empty beam, score 0. The model reads the prompt (${X.prompt.length} ids) and gives 768 log-probabilities for the first answer token. Keep the 4 largest:</p><p class="cd-row">${s1.map(c => `<span class="tile"><b>${esc(piece(c.tok))}</b><span>${c.lp.toFixed(3)}</span></span>`).join("")}</p></li>
      <li><p>Step 2: each of those 4 beams asks the model again and proposes its own 4 best next tokens: 16 candidates. Each candidate's score is its beam's score plus the new log-probability. The 4 best of the 16:</p><p class="cd-row">${top.map(c => `<span class="tile"><b>${esc(vis(E.decode(c.parent.concat([c.tok]))))}</b><span>${(c.score - c.lp).toFixed(3)} + ${c.lp.toFixed(3)} = ${c.score.toFixed(3)}</span></span>`).join("")}</p></li>
      <li><p>Repeat until every surviving beam has written &lt;|end|&gt;. Greedy is the same rule with width 1. The best of 8 beams for our question has total ${X.beams[8][0].score.toFixed(3)}; the second best, “${esc(X.beams[8][1].text)}”, has ${X.beams[8][1].score.toFixed(3)}: e<sup>${(X.beams[8][1].score - X.beams[8][0].score).toFixed(2)}</sup> ≈ ${Math.exp(X.beams[8][1].score - X.beams[8][0].score).toExponential(1)} times as likely.</p></li></ol>`;
  })();

  // ------------------------------------------------------------------ try it
  function own() {
    const t = $("#cd-own").value, raw = C.raw(t), nb = raw.reduce((s, r) => s + r.bytes.length, 0);
    const lv = [0, 32, 128, E.nMerges];
    $("#cd-own-out").innerHTML = `<p class="small">${raw.length} characters, ${nb} bytes.</p>
      <div class="cd-raw small-raw">${raw.map(r => `<div class="cd-ch${r.bytes.length > 1 ? " multi" : ""}"><b>${esc(vis(r.ch))}</b><small>${r.u}</small>${r.bytes.map(b => `<span class="cd-b">${hex(b)}</span>`).join("")}</div>`).join("")}</div>
      <div class="tbl-wrap" tabindex="0" role="group" aria-label="Your text at each number of merges"><table class="tbl cd-t"><thead><tr><th>merges</th><th>tokens</th><th>bytes per token</th><th>the tokens</th></tr></thead><tbody>${lv.map(k => { const ids = E.encodeUpTo(t, k); return `<tr><td>${k}</td><td>${ids.length}</td><td>${(nb / Math.max(1, ids.length)).toFixed(2)}</td><td class="cd-a">${ids.map(i => `<span class="cd-mini">${esc(vis(E.piece(i)))}</span>`).join("")}</td></tr>`; }).join("")}</tbody></table></div>`;
  }
  $("#cd-own").addEventListener("input", own); own();
  $$("[data-dec]").forEach(b => b.addEventListener("click", () => { S.dec = b.dataset.dec; $$("[data-dec]").forEach(x => x.setAttribute("aria-pressed", x === b)); }));
  $("#cd-ask").addEventListener("click", () => {
    const t = $("#cd-own").value.trim() || X.q, ids = E.encode(E.formatPrompt(t)), out = $("#cd-ask-out");
    let ans, note;
    if (S.dec === "beam4") { const r = C.beam(E, w, ids, 4, 40, X.end).beams[0]; ans = E.decode(r.ids).trim(); note = `Beam 4: total log-probability ${r.score.toFixed(3)}.`; }
    else { const set = X.draws.find(d => d.k === S.dec), seed = 1 + Math.floor(Math.random() * 1000), r = C.sample(E, w, ids, set.o, seed, 40, X.end); ans = E.decode(r.ids.filter(i => i !== X.end)).trim(); note = `${set.label}${set.o.temperature > 0 ? `, seed ${seed}` : ""}: ${r.ids.length} tokens, log-probability per token ${r.perToken.toFixed(3)}.`; }
    out.innerHTML = `<p class="cd-ans">${esc(ans)}</p><p class="small">${esc(note)} The lesson model learned from a small made-up weather corpus; it has no live data.</p>`;
    if (MO) MO.reveal(Array.from(out.children), { y: 8, gap: 60 });
  });
  let rt; addEventListener("resize", () => { clearTimeout(rt); rt = setTimeout(drawCurve, 150); });
})();
