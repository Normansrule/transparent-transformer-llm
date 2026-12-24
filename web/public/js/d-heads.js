/* Track D, stage 6: multi-head attention. The four heads' maps of a block (trace ops L{l}.A{h}), the joined heads
   and their projection, worked steps for one head, and switching heads off with TB.forward. */
(function () {
  "use strict";
  const $ = s => document.querySelector(s), $$ = s => Array.from(document.querySelectorAll(s)), TB = window.TB, I = window.Inspector;
  TB.load();
  let l = 0, h = 0;

  function heat(id, label, cls) {
    const op = TB.tr.byId[id], b = document.createElement("button");
    b.type = "button"; b.className = cls;
    b.setAttribute("aria-label", `${op.label}: open in the Tensor Inspector`);
    const cv = document.createElement("canvas"); I.heat(cv, op); b.append(cv);
    b.addEventListener("click", () => TB.inspect(id, b));
    return b;
  }
  function picture() {
    const T = TB.tr.T, box = $("#heads"); box.innerHTML = "";
    for (let k = 0; k < TB.tr.H; k++) {
      const A = TB.tr.byId[`L${l}.A${k}`].data, row = Array.from(A.slice((T - 1) * T, T * T)), j = row.indexOf(Math.max(...row));
      const fig = document.createElement("figure"); fig.className = "head" + (k === h ? " on" : "");
      fig.innerHTML = `<figcaption><span>Head ${k}</span><button type="button" class="chip" data-h="${k}" aria-pressed="${k === h}">Follow</button></figcaption>`;
      fig.append(heat(`L${l}.A${k}`, "", "head-b"));
      fig.insertAdjacentHTML("beforeend", `<p class="head-top"><b>${TB.show(TB.tr.pieces[T - 1])}</b> → <b>${TB.show(TB.tr.pieces[j])}</b> ${TB.pct(row[j])}</p>`);
      box.append(fig);
    }
    box.querySelectorAll("[data-h]").forEach(b => b.addEventListener("click", () => { h = +b.dataset.h; picture(); hand(); }));
    const c = $("#concat"); c.innerHTML = "";
    const left = document.createElement("div"); left.className = "cc";
    left.innerHTML = `<span class="cc-t">Z: four heads side by side</span><span class="cc-bands" aria-hidden="true">${[0, 1, 2, 3].map(k => `<i>head ${k}</i>`).join("")}</span>`;
    left.append(heat(`L${l}.heads`, "", "cc-b"));
    const right = document.createElement("div"); right.className = "cc";
    right.innerHTML = `<span class="cc-t">O = Z W<sub>O</sub> + b<sub>O</sub></span><span class="cc-bands blank" aria-hidden="true"><i>64 mixed features</i></span>`;
    right.append(heat(`L${l}.attn_out`, "", "cc-b"));
    c.append(left, Object.assign(document.createElement("span"), { className: "emb-op", textContent: "→" }), right);
  }
  $$("[data-l]").forEach(b => b.addEventListener("click", () => { l = +b.dataset.l; $$("[data-l]").forEach(x => x.setAttribute("aria-pressed", String(x === b))); picture(); hand(); }));

  function hand() {
    const r = TB.hand($("#hand"), ["mix", "proj", "res1"], { layer: l, head: h });
    $("#hand-ok").innerHTML = `${TB.tick}<span>Block ${l}, head ${h}, last token. Every worked value matches the model's own tensor (largest gap ${r.worst.toExponential(1)}).</span>`;
  }

  // ------------------------------------------------------------ try: switch heads off
  const toggles = $("#toggles");
  toggles.innerHTML = [0, 1].map(b => `<fieldset><legend>Block ${b}</legend>${[0, 1, 2, 3].map(k => `<label class="toggle"><input type="checkbox" data-off="${b}.${k}"><span>head ${k}</span></label>`).join("")}</fieldset>`).join("");
  function ablate() {
    const off = $$("[data-off]").filter(x => x.checked).map(x => x.dataset.off), ids = TB.tr.ids;
    const real = TB.forward(ids), now = off.length ? TB.forward(ids, { offHeads: off }) : real;
    const show = Array.from(new Set([...real.top.slice(0, 4), ...now.top.slice(0, 4)].map(t => t.id))).sort((a, b) => now.probs[b] - now.probs[a]).slice(0, 6);
    TB.bars($("#abl"), show.map(id => ({ label: TB.show(window.Engine.piece(id)), v: now.probs[id], ghost: real.probs[id], text: TB.pct(now.probs[id]) })), { max: 1 });
    const t0 = real.top[0];
    $("#abl-note").textContent = !off.length ? `The real model: ${JSON.stringify(t0.piece)} with ${TB.pct(t0.p)}. Tick a head to switch it off.`
      : `With ${off.length} head${off.length > 1 ? "s" : ""} off, ${JSON.stringify(t0.piece)} goes from ${TB.pct(t0.p)} to ${TB.pct(now.probs[t0.id])}; the top choice is now ${JSON.stringify(now.top[0].piece)} (${TB.pct(now.top[0].p)}).`;
  }
  toggles.addEventListener("change", ablate);

  // ------------------------------------------------------------ the maps growing as the answer is written
  // Greedy answer, then one forward pass over question + answer: attention is causal, so row t of that pass is exactly
  // what token t saw when it was written.
  const css = k => getComputedStyle(document.documentElement).getPropertyValue(k).trim();
  let G = null;
  function answer() {
    const E = window.Engine, ids = TB.tr.ids.slice(), n0 = ids.length, stop = E.encode("<|end|>")[0];
    while (ids.length < E.config.context_length) { const id = TB.forward(ids).top[0].id; if (id === stop) break; ids.push(id); }
    const att = []; TB.forward(ids, { att });
    G = { ids, n0, att, pieces: ids.map(i => E.piece(i)) };
  }
  function grow(k) {
    if (!G) answer();
    const cv = $("#grow"), r = devicePixelRatio || 1, W = cv.clientWidth || 720, N = G.ids.length, A = G.att[l];
    const cols = W < 520 ? 2 : 4, gap = 14, side = Math.floor((W - gap * (cols - 1)) / cols), top = 18, Hh = Math.ceil(4 / cols) * (side + top + gap);
    cv.width = W * r; cv.height = Hh * r; cv.style.height = Hh + "px";
    const g = cv.getContext("2d"); g.setTransform(r, 0, 0, r, 0, 0); g.clearRect(0, 0, W, Hh);
    const c = side / N, ink = css("--ink"), hot = css("--a-picture"), blank = css("--surface-2");
    g.font = `600 12px ${css("--sans")}`;
    for (let hh = 0; hh < 4; hh++) {
      const x0 = (hh % cols) * (side + gap), y0 = Math.floor(hh / cols) * (side + top + gap) + top;
      g.fillStyle = ink; g.fillText(`Head ${hh}`, x0, y0 - 5);
      g.fillStyle = blank; g.fillRect(x0, y0, side, side);
      for (let i = 0; i <= Math.min(k, N - 1); i++) for (let j = 0; j <= i; j++) {
        g.globalAlpha = Math.min(1, A[hh][i][j] * 1.6); g.fillStyle = hot;
        g.fillRect(x0 + j * c, y0 + i * c, Math.max(1, c - 0.4), Math.max(1, c - 0.4));
      }
      g.globalAlpha = 1;
      g.strokeStyle = css("--line-strong"); g.lineWidth = 1; g.beginPath(); g.moveTo(x0, y0 + G.n0 * c); g.lineTo(x0 + side, y0 + G.n0 * c); g.stroke();
      g.strokeStyle = ink; g.strokeRect(x0 + 0.5, y0 + 0.5, side - 1, side - 1);
      if (k >= G.n0) { g.lineWidth = 2; g.strokeRect(x0, y0 + k * c, (k + 1) * c, c); }
    }
    const best = hh => { const row = A[hh][k]; let j = 0; for (let m = 1; m <= k; m++) if (row[m] > row[j]) j = m; return `head ${hh} → ${TB.show(G.pieces[j])} ${TB.pct(row[j])}`; };
    $("#grow-cap").innerHTML = k < G.n0
      ? `Block ${l}: the ${G.n0} question tokens' rows. Press Play and the answer's rows grow below the line, one per token.`
      : `Block ${l}, answer token ${k - G.n0 + 1} of ${N - G.n0}, ${TB.show(G.pieces[k])}, looks most at: ${[0, 1, 2, 3].map(best).join("; ")}.`;
  }
  const play = PLAY.bind($("#grow-play"), { get n() { return G.ids.length - G.n0 + 1; }, ms: 520, step: k => grow(G.n0 - 1 + k), end: () => grow(G.ids.length - 1) });
  const regrow = () => grow(G ? G.ids.length - 1 : 0);
  $$("[data-l]").forEach(b => b.addEventListener("click", regrow));
  addEventListener("resize", regrow);

  TB.own(() => { G = null; picture(); hand(); ablate(); regrow(); });
  TB.onTheme(() => { picture(); hand(); regrow(); });
  picture(); hand(); ablate(); answer(); grow(G.ids.length - 1);
})();
