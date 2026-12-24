/* Track D, stage 8: residuals and layer norm. Stream lengths after every addition (TB.forward streams), the logit
   lens (final norm + W_E applied early), one row before and after layer norm (trace ops x0 and L0.ln1), worked
   steps, and switching residuals or norms off. */
(function () {
  "use strict";
  const $ = s => document.querySelector(s), TB = window.TB, E = window.Engine;
  const css = k => getComputedStyle(document.documentElement).getPropertyValue(k).trim();
  TB.load();
  let ti = TB.tr.T - 1;
  const STAGES = ["embedding", "+ attention 0", "+ MLP 0", "+ attention 1", "+ MLP 1"];

  function fit(cv, ratio) {
    const r = devicePixelRatio || 1, W = cv.clientWidth || cv.width, H = Math.round(W * ratio);
    cv.width = W * r; cv.height = H * r; cv.style.height = H + "px";
    const g = cv.getContext("2d"); g.setTransform(r, 0, 0, r, 0, 0); g.clearRect(0, 0, W, H); return { g, W, H };
  }
  function lensOf(x) {                                                  // final layer norm + W_E on one stream row
    const w = E.weights("aligned"), D = x.length, mu = x.reduce((a, b) => a + b, 0) / D;
    const sd = Math.sqrt(x.reduce((a, b) => a + (b - mu) ** 2, 0) / D + 1e-5), h = x.map((v, i) => (v - mu) / sd * w["ln_f.g"][i] + w["ln_f.b"][i]);
    const z = new Float64Array(E.V); for (let v = 0; v < E.V; v++) { let s = 0; for (let i = 0; i < D; i++) s += h[i] * w["embed.tok"][v * D + i]; z[v] = s; }
    return TB.top(TB.softmax(z), 1)[0];
  }
  function picture() {
    const f = TB.forward(TB.tr.ids), T = f.T, D = f.D;
    const norms = f.streams.map(s => Array.from({ length: T }, (_, t) => Math.hypot(...s.x.subarray(t * D, t * D + D))));
    { const { g, W, H } = fit($("#growth"), 0.72), pad = 30, mx = Math.max(...norms.flat()) * 1.05, n = norms.length;
      const X = k => pad + k * (W - pad - 12) / (n - 1), Y = v => H - 26 - v / mx * (H - 46);
      g.strokeStyle = css("--line"); g.fillStyle = css("--ink-2"); g.font = `10.5px ${css("--mono")}`;
      for (let v = 0; v <= mx; v += 5) { g.beginPath(); g.moveTo(pad, Y(v)); g.lineTo(W - 8, Y(v)); g.stroke(); g.fillText(String(v), 4, Y(v) + 3); }
      STAGES.forEach((s, k) => { g.save(); g.translate(X(k), H - 6); g.textAlign = k === 0 ? "left" : k === n - 1 ? "right" : "center"; g.fillText(["emb", "att0", "mlp0", "att1", "mlp1"][k], 0, 0); g.restore(); });
      for (let t = 0; t < T; t++) {
        const last = t === T - 1; g.strokeStyle = last ? css("--accent") : css("--line-strong"); g.lineWidth = last ? 3 : 1.2; g.globalAlpha = last ? 1 : 0.7;
        g.beginPath(); norms.forEach((r, k) => (k ? g.lineTo(X(k), Y(r[t])) : g.moveTo(X(k), Y(r[t])))); g.stroke();
      }
      g.globalAlpha = 1; }
    const lastN = norms.map(r => r[T - 1]);
    $("#growth-cap").textContent = `Last token: ${lastN.map(v => v.toFixed(2)).join(" → ")}. Every addition makes the stream longer.`;
    $("#lens").innerHTML = `<thead><tr><th>After</th><th>Best guess</th><th>Chance</th></tr></thead><tbody>${f.streams.map((s, k) => { const t = lensOf(Array.from(s.x.subarray((T - 1) * D, T * D))); return `<tr><td>${STAGES[k]}</td><td>${TB.show(t.piece)}</td><td>${TB.pct(t.p)}</td></tr>`; }).join("")}</tbody>`;
    norm();
  }
  function toks() {
    $("#toks").innerHTML = `<span class="seg-l">Token</span>` + TB.tr.pieces.map((p, k) => `<button type="button" class="chip" data-t="${k}" aria-pressed="${k === ti}">${TB.show(p)}</button>`).join("");
    $("#toks").querySelectorAll("[data-t]").forEach(b => b.addEventListener("click", () => { ti = +b.dataset.t; toks(); norm(); }));
  }
  function norm() {
    const D = TB.tr.D, x = Array.from(TB.tr.byId.x0.data.slice(ti * D, ti * D + D)), y = Array.from(TB.tr.byId["L0.ln1"].data.slice(ti * D, ti * D + D));
    const mu = x.reduce((a, b) => a + b, 0) / D, va = x.reduce((a, b) => a + (b - mu) ** 2, 0) / D;
    const { g, W, H } = fit($("#norm"), 0.25), half = (W - 24) / 2, mid = H / 2, bw = half / D;
    [[x, 0, "before: x"], [y, half + 24, "after: LN(x)"]].forEach(([v, x0, label]) => {
      const mx = Math.max(...v.map(Math.abs));
      g.strokeStyle = css("--line"); g.beginPath(); g.moveTo(x0, mid); g.lineTo(x0 + half, mid); g.stroke();
      v.forEach((a, k) => { g.fillStyle = a >= 0 ? css("--pos") : css("--neg"); const h = a / mx * (mid - 16); g.fillRect(x0 + k * bw + 0.5, mid - Math.max(h, 0), Math.max(1, bw - 1), Math.abs(h)); });
      g.fillStyle = css("--ink-2"); g.font = `11px ${css("--mono")}`; g.fillText(`${label}  (largest ${mx.toFixed(2)})`, x0, 11);
    });
    $("#norm-cap").textContent = `${JSON.stringify(TB.tr.pieces[ti])}: before, mean ${TB.fmt(mu, 4)} and variance ${TB.fmt(va, 4)}; after centring and scaling the row has mean 0 and variance 1, then γ and β reshape it. Each half is drawn to its own scale.`;
  }

  function hand() {
    const r = TB.hand($("#hand"), ["L0.ln1.mean", "L0.ln1.var", "L0.ln1.norm", "res1"], { layer: 0 });
    $("#hand-ok").innerHTML = `${TB.tick}<span>Block 0, last token. Every worked value matches the model's own tensor (largest gap ${r.worst.toExponential(1)}).</span>`;
  }

  function ablate() {
    const ids = TB.tr.ids, o = { noResidual: $("#nores").checked, noNorm: $("#nonorm").checked }, changed = o.noResidual || o.noNorm;
    const real = TB.forward(ids), now = changed ? TB.forward(ids, o) : real;
    const show = Array.from(new Set([...real.top.slice(0, 4), ...now.top.slice(0, 4)].map(t => t.id))).sort((a, b) => now.probs[b] - now.probs[a]).slice(0, 6);
    TB.bars($("#abl"), show.map(id => ({ label: TB.show(E.piece(id)), v: now.probs[id], ghost: real.probs[id], text: TB.pct(now.probs[id]) })), { max: 1 });
    const t0 = real.top[0];
    $("#abl-note").textContent = !changed ? `The real model: ${JSON.stringify(t0.piece)} with ${TB.pct(t0.p)}.`
      : `${JSON.stringify(t0.piece)}: ${TB.pct(t0.p)} → ${TB.pct(now.probs[t0.id])}. Top choice now ${JSON.stringify(now.top[0].piece)} (${TB.pct(now.top[0].p)}). The weights were trained with both parts in place, so the rest of the model no longer fits.`;
  }
  ["#nores", "#nonorm"].forEach(s => $(s).addEventListener("change", ablate));

  // ------------------------------------------------------------ the stream as the answer is written
  // Greedy answer, then one forward pass over question + answer. Position t-1's stream decides token t, and it depends
  // only on the tokens up to t-1, so each row is exactly what the stream held when that token was chosen. Each cell is
  // the logit lens after one addition: the best guess, and the stream's length as a bar.
  let R = null;
  function rise() {
    const ids = TB.tr.ids.slice(), n0 = ids.length, stop = E.encode("<|end|>")[0];
    let ended = false;
    while (ids.length < E.config.context_length) { const id = TB.forward(ids).top[0].id; if (id === stop) { ended = true; break; } ids.push(id); }
    const f = TB.forward(ids), D = f.D, tgt = ended ? [...ids.slice(n0), stop] : ids.slice(n0);
    const rows = tgt.map((id, k) => {
      const t = n0 - 1 + k, cells = f.streams.map(s => { const x = Array.from(s.x.subarray(t * D, t * D + D)); return { len: Math.hypot(...x), g: lensOf(x) }; });
      if (cells[4].g.id !== id) throw new Error("logit lens after the last block must equal the model's own choice");
      let first = 4; while (first > 0 && cells[first - 1].g.id === id) first--;
      return { id, piece: E.piece(id), cells, first };
    });
    R = { rows, mx: Math.max(...rows.flatMap(r => r.cells.map(c => c.len))) };
  }
  const plain = s => TB.show(s).replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/&amp;/g, "&").replace(/&quot;/g, '"');
  function riseDraw(k) {                                                   // k = number of cells shown so far
    if (!R) rise();
    const cv = $("#rise"), r = devicePixelRatio || 1, W = cv.clientWidth || 720, N = R.rows.length;
    const lab = W < 520 ? 62 : 100, top = 20, rh = 24, Hh = top + N * rh + 4, cw = (W - lab) / 5;
    cv.width = W * r; cv.height = Hh * r; cv.style.height = Hh + "px";
    const g = cv.getContext("2d"); g.setTransform(r, 0, 0, r, 0, 0); g.clearRect(0, 0, W, Hh);
    const pos = css("--pos"), ink = css("--ink"), ink2 = css("--ink-2"), quiet = css("--line-strong"), blank = css("--surface-2"), mono = css("--mono");
    g.textBaseline = "middle"; g.font = `11px ${mono}`; g.fillStyle = ink2;
    ["emb", "+att0", "+mlp0", "+att1", "+mlp1"].forEach((s, c) => g.fillText(s, lab + c * cw + 4, 9));
    const fit = (s, px) => { let t = plain(s); while (t.length > 1 && g.measureText(t).width > px) t = t.slice(0, -1); return t; };
    R.rows.forEach((row, i) => {
      const y = top + i * rh, seen = Math.max(0, Math.min(5, k - i * 5));
      g.font = `${seen ? 600 : 400} 11.5px ${mono}`; g.fillStyle = seen ? ink : ink2; g.fillText(fit(row.piece, lab - 8), 2, y + rh / 2 - 2);
      for (let c = 0; c < 5; c++) {
        const x = lab + c * cw + 2, cell = row.cells[c];
        if (c >= seen) { g.fillStyle = blank; g.fillRect(x, y + 2, cw - 4, rh - 5); continue; }
        const hit = cell.g.id === row.id;
        g.fillStyle = hit ? pos : quiet; g.fillRect(x, y + rh - 6, Math.max(2, (cw - 4) * cell.len / R.mx), 3);
        g.font = `${hit ? 650 : 400} 11px ${mono}`; g.fillStyle = hit ? ink : ink2; g.fillText(fit(cell.g.piece, cw - 8), x + 2, y + rh / 2 - 3);
      }
    });
    const i = Math.min(N - 1, Math.floor(Math.max(0, k - 1) / 5)), row = R.rows[i], at = ["the embedding", "block 0's attention", "block 0's MLP", "block 1's attention", "block 1's MLP"];
    if (k >= N * 5) {
      const by = [0, 0, 0, 0, 0]; R.rows.forEach(r => by[r.first]++);
      $("#rise-cap").innerHTML = `All ${N} answer tokens, the end mark included. The written token was already the best guess after block 0's MLP for ${by[0] + by[1] + by[2]} of them; block 1 settled the other ${by[3] + by[4]}. Pink marks a guess that matches the token the model wrote, and each bar is the stream's length (longest ${R.mx.toFixed(1)}).`;
    } else {
      const c = (k - 1) % 5, cell = row.cells[c];
      $("#rise-cap").innerHTML = k <= 0 ? `Press Play: one row per answer token. Each cell reads the stream after one more addition.`
        : `Token ${i + 1} of ${N}, ${TB.show(row.piece)}. After ${at[c]} the stream has length ${cell.len.toFixed(2)} and its best guess is ${TB.show(cell.g.piece)} (${TB.pct(cell.g.p)})${cell.g.id === row.id ? ", the token the model writes" : ""}.`;
    }
  }
  PLAY.bind($("#rise-play"), { get n() { return R.rows.length * 5 + 1; }, ms: 130, step: k => riseDraw(k), end: () => riseDraw(R.rows.length * 5) });
  const rerise = () => riseDraw(R ? R.rows.length * 5 : 0);

  TB.own(() => { ti = TB.tr.T - 1; R = null; toks(); picture(); hand(); ablate(); rise(); rerise(); });
  TB.onTheme(() => { picture(); hand(); rerise(); });
  addEventListener("resize", () => { picture(); rerise(); });
  toks(); picture(); hand(); ablate(); rise(); rerise();
})();
