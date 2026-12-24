/* Track D, stage 4: the transformer as a whole. The model's steps as a stack, with one token followed through them
   (tb.js TB.forward, attention captured), the parameter budget counted from the real weights, a recount by formula,
   and the blocks restacked (TB.greedy with a block order) for any question. */
(function () {
  "use strict";
  const $ = s => document.querySelector(s), $$ = s => Array.from(document.querySelectorAll(s));
  const TB = window.TB, E = window.Engine, c = E.config, D = c.d_model, L = c.n_layers, V = c.vocab_size, H = c.n_heads;
  const Q = "What is the weather in Los Angeles?", ids = E.encode(E.formatPrompt(Q)), T = ids.length, pieces = ids.map(i => E.piece(i));
  const w = E.weights("aligned"), size = re => Object.keys(w).filter(k => re.test(k)).reduce((s, k) => s + w[k].length, 0), total = size(/./);
  const n = v => v.toLocaleString("en"), pct = p => (p * 100).toFixed(1) + "%";
  const len = (x, t) => { let s = 0; for (let i = 0; i < D; i++) s += x[t * D + i] ** 2; return Math.sqrt(s); };

  // ------------------------------------------------------------ picture: the stack, one token followed
  const att = [], run = TB.forward(ids, { att, allLogits: false }), S = run.streams;
  const all = TB.forward(ids, { allLogits: true });
  let ti = T - 1;
  function toks() {
    $("#toks").innerHTML = `<span class="seg-l">Token</span>` + pieces.map((p, k) => `<button type="button" class="chip" data-t="${k}" aria-pressed="${k === ti}">${TB.show(p)}</button>`).join("");
    $$("#toks [data-t]").forEach(b => b.addEventListener("click", () => { ti = +b.dataset.t; toks(); stack(); flow(S.length - 1); }));
  }
  function stack() {
    const added = [len(S[0].x, ti)], rows = [];
    for (let k = 1; k < S.length; k++) { let s = 0; for (let i = 0; i < D; i++) s += (S[k].x[ti * D + i] - S[k - 1].x[ti * D + i]) ** 2; added.push(Math.sqrt(s)); }
    const mx = Math.max(...added), bar = v => `<span class="t"><i style="transform:scaleX(${(v / mx).toFixed(4)})"></i></span><span class="v">${v.toFixed(2)}</span>`;
    rows.push(`<li class="io"><span class="nm">${TB.show(pieces[ti])}</span><span class="sh">token ${ids[ti]}, position ${ti}</span></li>`);
    rows.push(`<li data-s="0"><span class="nm">Embedding</span><span class="sh">token row + position row · ${n(size(/^embed\./))} numbers</span>${bar(added[0])}</li>`);
    for (let l = 0; l < L; l++) {
      const A = att[l], row = Array.from({ length: ti + 1 }, (_, j) => A.reduce((s, h) => s + h[ti][j], 0) / H), j = row.indexOf(Math.max(...row));
      rows.push(`<li class="blk-h">Block ${l}</li>`);
      rows.push(`<li data-s="${1 + 2 * l}"><span class="nm">Layer norm → attention → add</span><span class="sh">${n(size(new RegExp(`^block${l}\\.(ln1|attn)\\.`)))} numbers · read most: ${TB.show(pieces[j])} (${pct(row[j])})</span>${bar(added[1 + 2 * l])}</li>`);
      rows.push(`<li data-s="${2 + 2 * l}"><span class="nm">Layer norm → MLP → add</span><span class="sh">${n(size(new RegExp(`^block${l}\\.(ln2|mlp)\\.`)))} numbers · ${D} → ${c.d_ff} → ${D}</span>${bar(added[2 + 2 * l])}</li>`);
    }
    const r = all.all.subarray(ti * V, (ti + 1) * V), p = TB.softmax(r), top = TB.top(p, 3);
    rows.push(`<li><span class="nm">Final norm → token table</span><span class="sh">${n(size(/^ln_f\./))} numbers, plus the token table again</span></li>`);
    rows.push(`<li class="io"><span class="nm">Next token</span><span class="sh">${top.map(t => `${TB.show(t.piece)} ${(t.p * 100).toFixed(2)}%`).join(" · ")}</span></li>`);
    $("#stack").innerHTML = rows.join("");
    const nxt = ti + 1 < T ? `The token that really comes next is ${TB.show(pieces[ti + 1])}. Fine-tuning only ever scored the answer, never guesses inside the question, so these can be far off.` : "This is the last position: its guess starts the answer.";
    $("#stack-cap").innerHTML = TB.esc(`Bars: the length of what each step adds to this token's ${D} numbers. `) + nxt;
  }
  // the followed token's vector after each step (the real streams, no in-between frames)
  const css = k => getComputedStyle(document.documentElement).getPropertyValue(k).trim();
  function flow(upto) {
    const cv = $("#flow"), r = devicePixelRatio || 1, W = cv.clientWidth || 720, lab = W < 520 ? 0 : 150, rh = 26, Hh = S.length * rh + 6;
    cv.width = W * r; cv.height = Hh * r; cv.style.height = Hh + "px";
    const g = cv.getContext("2d"); g.setTransform(r, 0, 0, r, 0, 0); g.clearRect(0, 0, W, Hh);
    let mx = 0; for (const s of S) for (let i = 0; i < D; i++) mx = Math.max(mx, Math.abs(s.x[ti * D + i]));
    const cw = (W - lab - 4) / D;
    g.font = `12px ${css("--mono")}`;
    S.forEach((s, k) => {
      const y = 3 + k * rh;
      if (lab) { g.fillStyle = css(k <= upto ? "--ink" : "--ink-2"); g.fillText(s.name, 2, y + 17); }
      for (let i = 0; i < D; i++) {
        const v = s.x[ti * D + i];
        if (k > upto) { g.fillStyle = css("--surface-2"); g.globalAlpha = 1; }
        else { g.fillStyle = css(v >= 0 ? "--accent" : "--a-hand"); g.globalAlpha = Math.min(1, 0.1 + 0.9 * Math.abs(v) / mx); }
        g.fillRect(lab + i * cw, y, Math.max(1, cw - 0.6), rh - 4);
      }
      g.globalAlpha = 1;
      if (k === upto && upto < S.length - 1) { g.strokeStyle = css("--ink"); g.lineWidth = 2; g.strokeRect(lab - 1, y - 1, W - lab - 2, rh - 2); }
    });
    $$("#stack li[data-s]").forEach(li => li.classList.toggle("lit", +li.dataset.s === upto && (play.on || upto < S.length - 1)));
    let add = 0; if (upto > 0) for (let i = 0; i < D; i++) add += (S[upto].x[ti * D + i] - S[upto - 1].x[ti * D + i]) ** 2;
    $("#flow-cap").innerHTML = upto >= S.length - 1 && !play.on
      ? `${TB.show(pieces[ti])}'s ${D} numbers after each of the ${S.length} steps. Its length grows from ${len(S[0].x, ti).toFixed(2)} to ${len(S[S.length - 1].x, ti).toFixed(2)}: every step adds to the stream, none replaces it.`
      : `After ${S[upto].name}: the stream's length is ${len(S[upto].x, ti).toFixed(2)}.${upto ? ` This step added a vector of length ${Math.sqrt(add).toFixed(2)}, its bar below.` : ""}`;
  }
  const play = PLAY.bind($("#flow-play"), { n: S.length, ms: 900, step: k => flow(k), end: () => flow(S.length - 1) });
  addEventListener("resize", () => flow(S.length - 1)); TB.onTheme(() => flow(S.length - 1));

  const parts = [["token table", /^embed\.tok$/], ["position table", /^embed\.pos$/]];
  for (let l = 0; l < L; l++) parts.push([`block ${l} attention`, new RegExp(`^block${l}\\.attn\\.`)], [`block ${l} MLP`, new RegExp(`^block${l}\\.mlp\\.`)], [`block ${l} norms`, new RegExp(`^block${l}\\.ln`)]);
  parts.push(["final norm", /^ln_f\./]);
  TB.bars($("#budget"), parts.map(([k, re]) => { const v = size(re); return { label: k, v, text: `${n(v)} · ${pct(v / total)}` }; }));

  // ------------------------------------------------------------ by hand: the formula against the real arrays
  const formula = V * D + c.context_length * D + L * (12 * D * D + 13 * D) + 2 * D;
  $("#hand-ok").innerHTML = `${TB.tick}<span>Counted in your browser from the real weight arrays: ${n(total)} numbers in ${Object.keys(w).length} arrays; the formula gives ${n(formula)}${formula === total ? ", the same" : ", which differs"}.</span>`;

  // ------------------------------------------------------------ try: restack the blocks
  let mine = [0, 1];
  function chips() { $("#mine").innerHTML = mine.length ? mine.map(b => `<span class="pc">block ${b}</span>`).join("") : `<span class="pc">no blocks</span>`; }
  function ask() {
    const q = ($("#ask-in").value || Q).trim(), t0 = performance.now(), r = TB.greedy(q, { blocks: mine }), ms = performance.now() - t0;
    $("#said").innerHTML = r.text ? TB.esc(r.text) : "(nothing: it stops at once)";
    $("#said-cap").textContent = `First word: ${r.first.map(t => `"${t.piece}" ${pct(t.p)}`).join(", ")}. Computed in ${ms.toFixed(0)} ms with ${mine.length} block${mine.length === 1 ? "" : "s"}.`;
  }
  const press = b => $$("[data-preset]").forEach(x => x.setAttribute("aria-pressed", x === b));
  $$("[data-preset]").forEach(b => b.addEventListener("click", () => { mine = JSON.parse(b.dataset.preset); press(b); chips(); ask(); }));
  $$("[data-add]").forEach(b => b.addEventListener("click", () => { if (mine.length >= 6) return; mine.push(+b.dataset.add); press(null); chips(); ask(); }));
  $("#pop").addEventListener("click", () => { mine.pop(); press(null); chips(); ask(); });
  $("#ask").addEventListener("submit", e => { e.preventDefault(); ask(); });

  toks(); stack(); flow(S.length - 1); chips(); ask();
})();
