/* Track E: frontier designs. Speculative decoding runs live (advanced.js: the nano draft guesses, the lesson's base
   model checks), stored-against-used bars come from count.js, and the try-it panel draws the recorded expert and
   long-context runs (advanced_data.js). */
(function () {
  "use strict";
  const $ = s => document.querySelector(s), $$ = s => Array.from(document.querySelectorAll(s));
  const TB = window.TB, E = window.Engine, A = window.Advanced, D = window.ADV, C = window.COUNT;
  const css = k => getComputedStyle(document.documentElement).getPropertyValue(k).trim();
  const n = v => Math.round(v).toLocaleString("en");
  const piece = id => TB.show(E.piece(id));
  const EN = createEngine(window.MODEL_NANO);

  // ------------------------------------------------------------ picture: speculative decoding, round by round
  const PROMPT = "The climate of Oslo", ids = E.encode(PROMPT), NEW = 40;
  const ref = E.generate("base", ids, { temperature: 0, maxNew: NEW }).map(s => s.id);
  const runs = {};
  const spec = k => runs[k] || (runs[k] = A.speculative(EN, "nano", E, "base", ids, NEW, k));
  let k = 4;
  function rounds(m) {
    const r = spec(k), shown = r.rounds.slice(0, m);
    let written = 0;
    $("#sp-rounds").innerHTML = shown.map((q, i) => {
      const g = q.guess.map((id, j) => j < q.accepted ? `<span class="ok">${piece(id)}</span>` : j === q.accepted ? `<s class="no">${piece(id)}</s>` : `<span class="rest">${piece(id)}</span>`).join("");
      const room = written + q.accepted < NEW;
      written += q.accepted + (room ? 1 : 0);
      return `<li><span class="sp-n">pass ${i + 1}</span><span class="sp-t">${g}${room ? `<b class="fix">${piece(q.target)}</b>` : ""}</span><span class="sp-c">+${q.accepted + (room ? 1 : 0)}</span></li>`;
    }).join("");
    const same = r.tokens.join() === ref.join();
    if (m >= r.rounds.length) {
      $("#sp-cap").innerHTML = `k = ${k}: ${NEW} tokens in ${r.passes} passes of the big model instead of ${NEW}. The draft guessed ${r.proposed} tokens and ${r.accepted} were kept (${Math.round(100 * r.accepted / r.proposed)}%). ` +
        (same ? "The text is exactly the big model's own greedy text." : "The text differs from greedy decoding: please report this.");
    } else $("#sp-cap").textContent = m ? `Pass ${m} of ${r.passes}: ${written} of ${NEW} tokens written.` : `k = ${k}: press Play to watch the rounds.`;
  }
  PLAY.bind($("#sp-play"), { get n() { return spec(k).rounds.length + 1; }, ms: 520, step: m => rounds(m), end: () => rounds(1e9) });
  $$("#sp-k [data-k]").forEach(b => b.addEventListener("click", () => {
    k = +b.dataset.k; $$("#sp-k [data-k]").forEach(x => x.setAttribute("aria-pressed", String(x === b))); rounds(1e9);
  }));

  // the by-hand check: every k gives the greedy text
  const ks = [1, 2, 3, 4, 6], allSame = ks.every(q => spec(q).tokens.join() === ref.join());
  $("#hand-ok").innerHTML = allSame ? `${TB.tick} Checked in your browser: speculative decoding with k = ${ks.join(", ")} gives the big model's greedy text, in ${ks.map(q => spec(q).passes).join(", ")} passes.`
    : "Speculative decoding differed from greedy decoding in your browser.";

  // ------------------------------------------------------------ picture: stored against used
  const base = { style: "llama", vocab: 768, d: 64, L: 2, H: 4, kv: 2, tie: true };
  const designs = [
    { name: "dense, same work per token", s: { ...base, dff: 206 } },
    { name: "4 experts, top-1", s: { ...base, dff: 206, E: 4, k: 1 } },
    { name: "4 experts, top-2", s: { ...base, dff: 206, E: 4, k: 2 } },
    { name: "dense, same total size", s: { ...base, dff: 824 } },
  ].map(x => { const c = C.count(x.s); return { name: x.name, total: c.total, active: c.active ?? c.total }; });
  const mx = C.PRESETS.find(p => p.key === "mixtral-8x7b"), mc = C.count(mx);
  const row = (name, total, active, max, unit) => `<div class="fx-row"><span class="fx-name">${name}</span><span class="fx-track"><i class="all" style="width:${(100 * total / max).toFixed(2)}%"></i><i class="use" style="width:${(100 * active / max).toFixed(2)}%"></i></span><span class="fx-v">${unit(active)} of ${unit(total)}</span></div>`;
  const maxS = Math.max(...designs.map(x => x.total));
  $("#fr-experts").innerHTML = designs.map(x => row(x.name, x.total, x.active, maxS, n)).join("") +
    row(mx.name, mc.total, mc.active, mc.total, v => (v / 1e9).toFixed(1) + " B");

  const learned = D.moe.runs.find(r => r.name === "4 experts, top-1" && r.seed === 1).experts;
  $("#fr-cards").innerHTML = learned.map((e, i) => `<li><b>expert ${i + 1}</b><span class="fc-share">${Math.round(100 * e.share)}% of tokens</span>` +
    `<span class="fc-toks">${e.tokens.map(t => `<code>${TB.show(t)}</code>`).join(" ")}</span></li>`).join("");

  // ------------------------------------------------------------ try it: recorded results
  const runsBy = name => D.moe.runs.filter(r => r.name === name);
  const NAMES = ["dense, same work per token", "4 experts, top-1", "4 experts, top-1, renormalised weights", "4 experts, top-2", "dense, same total size"];
  const LO = 3.1;
  function moe() {
    const rows = NAMES.map(name => { const rs = runsBy(name), v = rs.reduce((a, r) => a + r.best_val, 0) / rs.length; return { name, v, r: rs[0] }; });
    TB.bars($("#fr-moe-bars"), rows.map(x => ({ label: `${x.name} <small>(${n(x.r.active)} used)</small>`, v: x.v - LO, text: x.v.toFixed(3) })), { max: 0.4 });
    const best = rows.slice().sort((a, b) => a.v - b.v)[0];
    $("#fr-moe-note").innerHTML = `Best validation loss, averaged over ${runsBy(NAMES[0]).length} seeds each (lower is better; bars start at ${LO.toFixed(1)}). Lowest: ${best.name}, ${best.v.toFixed(3)}. ` +
      `Top-2 experts use ${n(rows[3].r.active)} parameters per token and land within ${Math.abs(rows[3].v - rows[4].v).toFixed(3)} of the dense model that uses ${n(rows[4].r.active)}. Renormalising the top-1 weight always gives 1, so the router learns nothing: the worst result.`;
  }
  const LCOL = ["--neg", "--sc-mlp", "--sc-att", "--pos"];
  function long() {
    const cv = $("#fr-long-cv"), r = devicePixelRatio || 1, W = cv.clientWidth || 720, H = 260;
    cv.width = W * r; cv.height = H * r; cv.style.height = H + "px";
    const g = cv.getContext("2d"); g.setTransform(r, 0, 0, r, 0, 0); g.clearRect(0, 0, W, H);
    const L = D.long.length, T = D.long.trained, names = Object.keys(D.long.curves);
    const sm = a => a.map((_, i) => { const s = a.slice(Math.max(0, i - 7), i + 8); return s.reduce((x, y) => x + y, 0) / s.length; });
    const lo = 2.8, hi = 5.2, pl = 40, pr = 10, pt = 10, pb = 26;
    const X = i => pl + i / (L - 1) * (W - pl - pr), Y = v => pt + (hi - Math.min(hi, Math.max(lo, v))) / (hi - lo) * (H - pt - pb);
    g.fillStyle = css("--surface-2"); g.fillRect(X(T), pt, X(L - 1) - X(T), H - pt - pb);
    g.strokeStyle = css("--line"); g.lineWidth = 1; g.font = `11px ${css("--mono")}`; g.fillStyle = css("--ink-2");
    for (let v = 3; v <= 5; v += 0.5) { g.beginPath(); g.moveTo(pl, Y(v)); g.lineTo(W - pr, Y(v)); g.stroke(); g.textAlign = "right"; g.textBaseline = "middle"; g.fillText(v.toFixed(1), pl - 6, Y(v)); }
    g.textAlign = "center"; g.textBaseline = "top";
    [0, 64, 128, 192, 255].forEach(i => g.fillText(String(i), X(i), H - pb + 6));
    g.textAlign = "left"; g.fillText("beyond training", X(T) + 6, pt + 4);
    names.forEach((nm, j) => {
      const y = sm(D.long.curves[nm]); g.strokeStyle = css(LCOL[j]); g.lineWidth = 2; g.setLineDash(j % 2 ? [6, 4] : []);
      g.beginPath(); y.forEach((v, i) => (i ? g.lineTo(X(i), Y(v)) : g.moveTo(X(i), Y(v)))); g.stroke();
    });
    g.setLineDash([]);
    $("#fr-long-key").innerHTML = names.map((nm, j) => `<li><i style="background:var(${LCOL[j]})"></i>${nm}</li>`).join("");
    const B = D.long.bands, f = v => v.toFixed(3);
    $("#fr-long-note").innerHTML = `Loss at each position of a ${L}-token text, smoothed over 15 positions (recorded). The model was trained on ${T} tokens; the shaded part is new to it. ` +
      `As trained, loss is ${f(B["RoPE, as trained"][0])} on the first 64 positions and ${f(B["RoPE, as trained"][2])} on positions 128 to 255. Interpolation alone flattens it but costs everywhere (${f(B["position interpolation"][0])} on the first 64); with 200 steps of fine-tuning at ${L} it reaches ${f(B["interpolation + 200 steps at 256"][2])}.`;
  }
  let view = "moe";
  $$("#fr-pick [data-v]").forEach(b => b.addEventListener("click", () => {
    view = b.dataset.v; $$("#fr-pick [data-v]").forEach(x => x.setAttribute("aria-pressed", String(x === b)));
    $("#fr-moe").hidden = view !== "moe"; $("#fr-long").hidden = view !== "long"; if (view === "long") long(); else moe();
  }));

  if (TB.onTheme) TB.onTheme(() => { if (view === "long") long(); });
  addEventListener("resize", () => { if (view === "long") long(); });
  rounds(1e9); moe();
})();
