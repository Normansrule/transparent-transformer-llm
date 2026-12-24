/* Track D, stage 7: the MLP block. One token's 256 hidden neurons before and after GELU (trace ops L{l}.mlp_pre and
   L{l}.mlp_act), the same values on the GELU curve, worked steps, and ablations with TB.forward. */
(function () {
  "use strict";
  const $ = s => document.querySelector(s), $$ = s => Array.from(document.querySelectorAll(s)), TB = window.TB, E = window.Engine;
  const css = k => getComputedStyle(document.documentElement).getPropertyValue(k).trim();
  const gelu = v => 0.5 * v * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (v + 0.044715 * v ** 3)));
  TB.load();
  let l = 0, ti = TB.tr.T - 1;

  function fit(cv, ratio) {
    const r = devicePixelRatio || 1, W = cv.clientWidth || cv.width, H = Math.round(W * ratio);
    cv.width = W * r; cv.height = H * r; cv.style.height = H + "px";
    const g = cv.getContext("2d"); g.setTransform(r, 0, 0, r, 0, 0); g.clearRect(0, 0, W, H);
    return { g, W, H };
  }
  function row(id) { const FF = TB.tr.FF; return Array.from(TB.tr.byId[id].data.slice(ti * FF, ti * FF + FF)); }

  function toks() {
    $("#toks").innerHTML = `<span class="seg-l">Token</span>` + TB.tr.pieces.map((p, k) => `<button type="button" class="chip" data-t="${k}" aria-pressed="${k === ti}">${TB.show(p)}</button>`).join("");
    $("#toks").querySelectorAll("[data-t]").forEach(b => b.addEventListener("click", () => { ti = +b.dataset.t; toks(); picture(); }));
  }
  function picture() {
    const u = row(`L${l}.mlp_pre`), g = row(`L${l}.mlp_act`), n = u.length;
    // 1. the 256 neurons as bars: outline = before GELU, fill = after
    { const { g: c, W, H } = fit($("#neurons"), 0.26), mx = Math.max(...u.map(Math.abs)), mid = H / 2, bw = W / n;
      c.strokeStyle = css("--line"); c.beginPath(); c.moveTo(0, mid); c.lineTo(W, mid); c.stroke();
      for (let k = 0; k < n; k++) {
        const x = k * bw, hu = (u[k] / mx) * (mid - 4), hg = (g[k] / mx) * (mid - 4);
        c.fillStyle = g[k] >= 0 ? css("--pos") : css("--neg"); c.fillRect(x + 0.5, mid - Math.max(hg, 0), Math.max(1, bw - 1), Math.abs(hg));
        c.strokeStyle = css("--ink-2"); c.globalAlpha = 0.45; c.strokeRect(x + 0.5, mid - Math.max(hu, 0), Math.max(1, bw - 1), Math.abs(hu)); c.globalAlpha = 1;
      } }
    const pos = u.filter(v => v > 0).length, small = g.filter(v => Math.abs(v) < 0.05).length;
    $("#n-cap").textContent = `Block ${l}, ${JSON.stringify(TB.tr.pieces[ti])}: ${pos} of ${n} sums are positive; after GELU, ${small} neurons are within 0.05 of zero. Outline = before GELU, filled = after.`;
    // 2. the GELU curve with the 256 real values on it
    { const { g: c, W, H } = fit($("#curve"), 0.7), lo = -4, hi = 4, ylo = -0.5, yhi = 4, pad = 18;
      const X = v => pad + (v - lo) / (hi - lo) * (W - 2 * pad), Y = v => H - pad - (v - ylo) / (yhi - ylo) * (H - 2 * pad);
      c.strokeStyle = css("--line-strong"); c.lineWidth = 1; c.beginPath(); c.moveTo(X(lo), Y(0)); c.lineTo(X(hi), Y(0)); c.moveTo(X(0), Y(ylo)); c.lineTo(X(0), Y(yhi)); c.stroke();
      c.strokeStyle = css("--a-code"); c.lineWidth = 2.5; c.beginPath();
      for (let k = 0; k <= 200; k++) { const v = lo + (hi - lo) * k / 200; k ? c.lineTo(X(v), Y(gelu(v))) : c.moveTo(X(v), Y(gelu(v))); } c.stroke();
      c.fillStyle = css("--accent"); c.globalAlpha = 0.7;
      u.forEach((v, k) => { const vv = Math.max(lo, Math.min(hi, v)); c.beginPath(); c.arc(X(vv), Y(g[k]), 3, 0, 7); c.fill(); }); c.globalAlpha = 1;
      c.fillStyle = css("--ink-2"); c.font = `11px ${css("--mono")}`; c.fillText("u", W - pad - 8, Y(0) - 6); c.fillText("GELU(u)", X(0) + 6, pad + 4); }
    // 3. strongest neurons after GELU
    const order = g.map((_, k) => k).sort((a, b) => g[b] - g[a]).slice(0, 8);
    TB.bars($("#topn"), order.map(k => ({ label: `neuron ${k}`, v: g[k], text: TB.fmt(g[k]) })));
  }
  $$("[data-l]").forEach(b => b.addEventListener("click", () => { l = +b.dataset.l; $$("[data-l]").forEach(x => x.setAttribute("aria-pressed", String(x === b))); picture(); hand(); }));

  function hand() {
    const r = TB.hand($("#hand"), ["up", "gelu", "down", "res2"], { layer: l });
    $("#hand-ok").innerHTML = `${TB.tick}<span>Block ${l}, last token. Every worked value matches the model's own tensor (largest gap ${r.worst.toExponential(1)}).</span>`;
  }

  // ------------------------------------------------------------ try: bends and switches
  function ablate() {
    const ids = TB.tr.ids, FF = TB.tr.FF, all = new Set(Array.from({ length: FF }, (_, k) => k)), k = +$("#kill").value;
    $("#kill-v").textContent = k;
    const T = TB.tr.T, g1 = Array.from(TB.tr.byId["L1.mlp_act"].data.slice((T - 1) * FF, T * FF)), order = g1.map((_, j) => j).sort((a, b) => g1[b] - g1[a]);
    const off = {};
    if ($("#off0").checked) off[0] = all;
    if ($("#off1").checked) off[1] = all; else if (k) off[1] = new Set(order.slice(0, k));
    const act = $("#act").value, changed = act !== "gelu" || Object.keys(off).length;
    const real = TB.forward(ids), now = changed ? TB.forward(ids, { act, offNeurons: off }) : real;
    const show = Array.from(new Set([...real.top.slice(0, 4), ...now.top.slice(0, 4)].map(t => t.id))).sort((a, b) => now.probs[b] - now.probs[a]).slice(0, 6);
    TB.bars($("#abl"), show.map(id => ({ label: TB.show(E.piece(id)), v: now.probs[id], ghost: real.probs[id], text: TB.pct(now.probs[id]) })), { max: 1 });
    const t0 = real.top[0];
    $("#abl-note").textContent = !changed ? `The real model: ${JSON.stringify(t0.piece)} with ${TB.pct(t0.p)}.`
      : `${JSON.stringify(t0.piece)}: ${TB.pct(t0.p)} → ${TB.pct(now.probs[t0.id])}. Top choice now ${JSON.stringify(now.top[0].piece)} (${TB.pct(now.top[0].p)}).`;
  }
  ["#act", "#off0", "#off1"].forEach(s => $(s).addEventListener("change", ablate));
  $("#kill").addEventListener("input", ablate);

  // ------------------------------------------------------------ the neurons firing as the answer is written
  // Greedy answer, then one forward pass over question + answer: each position's neurons depend only on the tokens up
  // to it, so row t is exactly what fired when token t was read.
  let F = null;
  function answer() {
    const ids = TB.tr.ids.slice(), n0 = ids.length, stop = E.encode("<|end|>")[0];
    while (ids.length < E.config.context_length) { const id = TB.forward(ids).top[0].id; if (id === stop) break; ids.push(id); }
    const acts = []; TB.forward(ids, { acts });
    let mx = 0; for (const a of acts) for (const v of a) mx = Math.max(mx, v);
    F = { ids, n0, acts, mx, pieces: ids.map(i => E.piece(i)) };
  }
  function fire(k) {
    if (!F) answer();
    const cv = $("#fire"), r = devicePixelRatio || 1, W = cv.clientWidth || 720, N = F.ids.length, FF = TB.tr.FF, A = F.acts[l];
    const lab = W < 520 ? 0 : 108, rh = Math.max(6, Math.min(14, Math.floor(420 / N))), Hh = N * rh + 2, cw = (W - lab) / FF;
    cv.width = W * r; cv.height = Hh * r; cv.style.height = Hh + "px";
    const g = cv.getContext("2d"); g.setTransform(r, 0, 0, r, 0, 0); g.clearRect(0, 0, W, Hh);
    const pos = css("--pos"), neg = css("--neg"), ink = css("--ink"), blank = css("--surface-2");
    g.font = `${Math.min(12, rh)}px ${css("--mono")}`; g.textBaseline = "middle";
    for (let t = 0; t < N; t++) {
      const y = 1 + t * rh;
      if (lab) { g.fillStyle = t <= k ? ink : css("--ink-2"); g.fillText(TB.show(F.pieces[t]).replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/&amp;/g, "&").slice(0, 13), 2, y + rh / 2); }
      if (t > k) { g.fillStyle = blank; g.fillRect(lab, y, W - lab, rh - 1); continue; }
      for (let j = 0; j < FF; j++) {
        const v = A[t * FF + j];
        g.globalAlpha = v >= 0 ? Math.min(1, v / (0.5 * F.mx)) : 0.45 * Math.min(1, -v / 0.17);   // GELU dips at most to about -0.17
        g.fillStyle = v >= 0 ? pos : neg; g.fillRect(lab + j * cw, y, Math.max(1, cw), rh - 1);
      }
      g.globalAlpha = 1;
    }
    g.strokeStyle = css("--line-strong"); g.lineWidth = 1; g.beginPath(); g.moveTo(lab, 1 + F.n0 * rh - 0.5); g.lineTo(W, 1 + F.n0 * rh - 0.5); g.stroke();
    if (k >= F.n0) { g.strokeStyle = ink; g.lineWidth = 2; g.strokeRect(lab, 1 + k * rh, W - lab - 1, rh - 1); }
    const row = Array.from(A.slice(k * FF, (k + 1) * FF)), on = row.filter(v => v > 0.05).length;
    const best = row.map((_, j) => j).sort((a, b) => row[b] - row[a]).slice(0, 3);
    $("#fire-cap").innerHTML = k < F.n0
      ? `Block ${l}: the ${F.n0} question tokens. Press Play and the answer's rows appear below the line, one per token.`
      : `Block ${l}, answer token ${k - F.n0 + 1} of ${N - F.n0}, ${TB.show(F.pieces[k])}: ${on} of ${FF} neurons give more than 0.05; strongest ${best.map(j => `neuron ${j} (${TB.fmt(row[j])})`).join(", ")}.`;
  }
  PLAY.bind($("#fire-play"), { get n() { return F.ids.length - F.n0 + 1; }, ms: 480, step: k => fire(F.n0 - 1 + k), end: () => fire(F.ids.length - 1) });
  const refire = () => fire(F ? F.ids.length - 1 : 0);
  $$("[data-l]").forEach(b => b.addEventListener("click", refire));

  TB.own(() => { ti = TB.tr.T - 1; F = null; toks(); picture(); hand(); ablate(); refire(); });
  TB.onTheme(() => { picture(); hand(); refire(); });
  addEventListener("resize", () => { picture(); refire(); });
  toks(); picture(); hand(); ablate(); answer(); fire(F.ids.length - 1);
})();
