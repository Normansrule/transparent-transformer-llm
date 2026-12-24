/* Track E: count any transformer. The bar fills part by part as the counter adds up (count.js), and the fit check
   adds the weights at 16, 8 or 4 bits to the key/value cache for a chosen text length. */
(function () {
  "use strict";
  const $ = s => document.querySelector(s), $$ = s => Array.from(document.querySelectorAll(s));
  const C = window.COUNT, P = C.PRESETS, by = k => P.find(p => p.key === k);
  const css = k => getComputedStyle(document.documentElement).getPropertyValue(k).trim();
  const n = v => Math.round(v).toLocaleString("en");
  const human = v => v >= 1e9 ? (v / 1e9).toFixed(v >= 1e10 ? 1 : 2) + " B" : v >= 1e6 ? (v / 1e6).toFixed(1) + " M" : n(v);
  const gb = b => (b / 1e9).toFixed(b < 0.1e9 ? 2 : 1) + " GB";
  const pc = v => (v < 0.01 ? "under 1%" : Math.round(100 * v) + "%");
  const COL = { embedding: "--sc-emb", positions: "--sc-norm", attention: "--sc-att", mlp: "--sc-mlp", norms: "--sc-norm", output: "--sc-bar" };
  const NAME = { embedding: "token table", positions: "position table", attention: "attention", mlp: "MLP", norms: "norms", output: "output layer" };

  // ------------------------------------------------------------ picture: the pieces, in the order the model uses them
  let key = "gpt2";
  function pieces(p) {
    const c = C.count(p), b = c.block, out = [{ k: "embedding", v: c.embedding, at: "the token table" }];
    if (c.positions) out.push({ k: "positions", v: c.positions, at: "the position table" });
    for (let l = 0; l < p.L; l++) out.push({ k: "attention", v: b.attention, l }, { k: "mlp", v: b.mlp, l }, { k: "norms", v: b.norms, l });
    out.push({ k: "norms", v: c.norms - p.L * b.norms, at: "the final norm" });
    if (c.output) out.push({ k: "output", v: c.output, at: "the output layer" });
    return { c, out };
  }
  const STEPS = p => 2 + (C.count(p).positions ? 1 : 0) + p.L + (C.count(p).output ? 1 : 0);   // table(s), each block, final norm, output
  function shown(p, k) {                                   // how many pieces are in after step k
    const { out } = pieces(p); let i = 0, s = 0;
    while (i < out.length && s < k) { if (out[i].l !== undefined) { const l = out[i].l; while (i < out.length && out[i].l === l) i++; } else i++; s++; }
    return i;
  }
  function draw(k) {
    const p = by(key), { c, out } = pieces(p), m = shown(p, k);
    const cv = $("#ct-bar"), r = devicePixelRatio || 1, W = cv.clientWidth || 720, Hh = 84;
    cv.width = W * r; cv.height = Hh * r; cv.style.height = Hh + "px";
    const g = cv.getContext("2d"); g.setTransform(r, 0, 0, r, 0, 0); g.clearRect(0, 0, W, Hh);
    const y0 = 8, bh = 44, blank = css("--surface-2"), ink = css("--ink"), ink2 = css("--ink-2"), mono = css("--mono");
    g.fillStyle = blank; g.fillRect(0, y0, W, bh);
    let x = 0, sum = 0;
    out.forEach((q, i) => {
      const wd = q.v / c.total * W;
      if (i < m) { g.fillStyle = css(COL[q.k]); g.fillRect(x, y0, Math.max(wd, 0.6), bh); sum += q.v; }
      if (i < m && q.k === "attention" && wd * 3 > 2.5) { g.fillStyle = css("--surface"); g.fillRect(x, y0, 1, bh); }   // a seam at each block
      x += wd;
    });
    g.font = `11px ${mono}`; g.fillStyle = ink2; g.textBaseline = "top";
    g.fillText("0", 0, y0 + bh + 6); g.textAlign = "right"; g.fillText(human(c.total), W, y0 + bh + 6); g.textAlign = "left";
    const last = out[m - 1];
    $("#ct-total").textContent = n(sum);
    if (m >= out.length) {
      const parts = ["embedding", "attention", "mlp", "output"].filter(q => c[q]).map(q => `${NAME[q]} ${pc(c[q] / c.total)}`).join(", ");
      $("#ct-cap").innerHTML = `${p.name}: ${n(c.total)} parameters${p.published ? ", its published size to the digit" : ""}. ${parts}.` +
        (c.active !== undefined && c.active < c.total ? ` Each token uses ${human(c.active)} of them: ${p.k} of ${p.E} experts per block.` : "");
    } else if (last) {
      const where = last.l !== undefined ? `block ${last.l + 1} of ${p.L}` : last.at;
      $("#ct-cap").innerHTML = `${p.name}, ${where}: ${n(sum)} so far${last.l !== undefined ? ` (each block adds ${n(c.block.attention + c.block.mlp + c.block.norms)})` : ` (+${n(last.v)})`}.`;
    } else $("#ct-cap").textContent = `${p.name}: press Play to count.`;
  }
  function key_() {
    const used = new Set(pieces(by(key)).out.map(q => q.k));
    $("#ct-key").innerHTML = Object.keys(NAME).filter(k => used.has(k)).map(k => `<li><i style="background:var(${COL[k]})"></i>${NAME[k]}</li>`).join("");
  }
  PLAY.bind($("#ct-play"), { get n() { return STEPS(by(key)) + 1; }, get ms() { return Math.max(60, Math.min(450, 5200 / STEPS(by(key)))); }, step: k => draw(k), end: () => draw(1e9) });
  $$("#ct-pick [data-k]").forEach(b => b.addEventListener("click", () => {
    key = b.dataset.k; $$("#ct-pick [data-k]").forEach(x => x.setAttribute("aria-pressed", String(x === b))); key_(); draw(1e9);
  }));

  // ------------------------------------------------------------ try it: does it fit?
  let mem = 16, bits = 16;
  const ctxOf = v => Math.round(256 * Math.pow(131072 / 256, v / 1000));
  function fit() {
    const T = ctxOf(+$("#ft-ctx").value), cap = mem * 1e9;
    $("#ft-ctx-v").textContent = n(T);
    const rows = P.filter(p => p.key !== "gpt3").map(p => { const c = C.count(p), wB = c.total * bits / 8, kv = C.kvPerToken(p) * Math.min(T, p.ctx); return { p, wB, kv, all: wB + kv, cut: T > p.ctx }; });
    const max = Math.max(cap * 1.15, ...rows.map(r => Math.min(r.all, cap * 4)));
    const X = v => Math.min(100, v / max * 100);
    $("#ft-rows").innerHTML = rows.map(r => `<div class="ct-row${r.all <= cap ? "" : " no"}"><span class="ct-name">${r.p.name}</span>` +
      `<span class="ct-track"><i class="w" style="width:${X(r.wB).toFixed(2)}%"></i><i class="c" style="left:${X(r.wB).toFixed(2)}%;width:${Math.max(0, X(r.all) - X(r.wB)).toFixed(2)}%"></i><b class="cap" style="left:${X(cap).toFixed(2)}%"></b></span>` +
      `<span class="ct-v">${gb(r.all)} ${r.all <= cap ? "fits" : "too big"}</span></div>`).join("");
    const ok = rows.filter(r => r.all <= cap).length, l3 = rows.find(r => r.p.key === "llama-3-8b");
    $("#ft-note").innerHTML = `${ok} of ${rows.length} fit in ${mem} GB with ${bits}-bit weights and ${n(T)} tokens of text. Llama 3 8B: ${gb(l3.wB)} of weights and ${gb(l3.kv)} of cache${l3.cut ? ` (its window is ${n(l3.p.ctx)} tokens)` : ""}. Solid bar: weights; light bar: the key/value cache; the line: your memory. Real programs also need some room of their own.`;
  }
  $$("#ft-mem [data-g]").forEach(b => b.addEventListener("click", () => { mem = +b.dataset.g; $$("#ft-mem [data-g]").forEach(x => x.setAttribute("aria-pressed", String(x === b))); fit(); }));
  $$("#ft-bits [data-b]").forEach(b => b.addEventListener("click", () => { bits = +b.dataset.b; $$("#ft-bits [data-b]").forEach(x => x.setAttribute("aria-pressed", String(x === b))); fit(); }));
  $("#ft-ctx").addEventListener("input", fit);

  if (window.TB && TB.onTheme) TB.onTheme(() => draw(1e9));
  addEventListener("resize", () => draw(1e9));
  key_(); draw(1e9); fit();
})();
