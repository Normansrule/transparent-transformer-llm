/* Track D, stage 10: backpropagation. The real lesson model loaded into the browser trainer (docs/trainer.js), the
   loss on the answer tokens only (TB.ce), the gradient at every position and stream point (Model.keepStreamGrads),
   the size of every weight matrix's gradient, a finite-difference recheck in float64 (TB.forward), and plain
   gradient descent teaching the model an answer of your own. */
(function () {
  "use strict";
  const $ = s => document.querySelector(s), $$ = s => Array.from(document.querySelectorAll(s));
  const TB = window.TB, E = window.Engine, Tr = window.Trainer, cfg = Object.assign({}, E.config), V = cfg.vocab_size, D = cfg.d_model;
  const css = k => getComputedStyle(document.documentElement).getPropertyValue(k).trim();
  const Q = "What is the weather in Los Angeles?", prompt = E.formatPrompt(Q), P = E.encode(prompt).length, END = E.encode("<|end|>")[0];
  const own = E.textOf(E.generate("aligned", E.encode(prompt), { temperature: 0 }));
  const ROWS = ["embedding", "after attention 0", "after MLP 0", "after attention 1", "after MLP 1"];
  const norm = a => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * a[i]; return Math.sqrt(s); };
  const seqFor = ans => E.encode(prompt + " " + ans.trim() + "<|end|>");

  function pass(m, ids) {
    const T = ids.length - 1; m.keepStreamGrads = true;
    const lg = m.forward(Int32Array.from(ids.slice(0, T)), 1, T), c = TB.ce(lg, ids.slice(1), P - 1, V);
    return { c, G: m.backward(c.d), T };
  }
  const say = (m, q = Q) => E.decode(m.generate(E.encode(E.formatPrompt(q)), 24, { temperature: 0, stop: END })).trim();

  // ------------------------------------------------------------ picture: where the gradient is
  let target = "new";
  function fit(cv, ratio) {
    const r = devicePixelRatio || 1, W = cv.clientWidth || cv.width, H = Math.round(W * ratio);
    cv.width = W * r; cv.height = H * r; cv.style.height = H + "px";
    const g = cv.getContext("2d"); g.setTransform(r, 0, 0, r, 0, 0); g.clearRect(0, 0, W, H); return { g, W, H };
  }
  function picture() {
    const ans = target === "new" ? $("#teach-in").defaultValue : own, ids = seqFor(ans), m = new Tr.Model(cfg, E.weights("aligned")), r = pass(m, ids), T = r.T;
    const rows = m.streamGrads.map(g => Array.from({ length: T }, (_, t) => norm(g.subarray(t * D, (t + 1) * D))));
    const mx = Math.max(...rows.flat());
    const { g, W, H } = fit($("#flow"), 0.3); g.font = `11.5px ${css("--mono")}`; const left = Math.ceil(Math.max(...ROWS.map(r => g.measureText(r).width))) + 14, top = 6, bottom = 30, cw = (W - left - 6) / T, ch = (H - top - bottom) / rows.length;
    const ink = css("--accent"), paper = css("--zero");
    g.font = `11.5px ${css("--mono")}`; g.textBaseline = "middle";
    rows.slice().reverse().forEach((row, k) => {
      const y = top + k * ch; g.fillStyle = css("--ink-2"); g.textAlign = "right"; g.fillText(ROWS[rows.length - 1 - k], left - 8, y + ch / 2);
      row.forEach((v, t) => { g.fillStyle = paper; g.fillRect(left + t * cw, y, cw - 1, ch - 2); g.globalAlpha = Math.sqrt(v / mx); g.fillStyle = ink; g.fillRect(left + t * cw, y, cw - 1, ch - 2); g.globalAlpha = 1; });
    });
    g.strokeStyle = css("--ink"); g.lineWidth = 2; const xa = left + (P - 1) * cw - 0.5; g.beginPath(); g.moveTo(xa, top); g.lineTo(xa, H - bottom + 4); g.stroke();
    g.fillStyle = css("--ink-2"); g.textAlign = "left"; g.fillText("question", left, H - 10); g.fillText("answer: counted in the loss →", xa + 6, H - 10);
    const emb = rows[0], share = Math.sqrt(emb.slice(0, P - 1).reduce((s, v) => s + v * v, 0)) / norm(emb);
    $("#flow-cap").textContent = `Target "${ans.trim()}": loss ${r.c.loss.toFixed(3)} over ${T - P + 1} answer tokens. Top row is the end of the model; reading down is going backwards. ${(share * 100).toFixed(1)}% of the gradient at the embedding sits on the question, carried back by attention.`;
    const groups = Object.keys(r.G).filter(k => k.split(".").pop() !== "b").map(k => ({ k, n: norm(r.G[k]) })).sort((a, b) => b.n - a.n);
    TB.bars($("#groups"), groups.map(x => ({ label: `<code>${x.k.replace(/\.W$/, "")}</code>`, v: x.n, text: x.n.toFixed(3) })));
  }
  $$("[data-tg]").forEach(b => b.addEventListener("click", () => { target = b.dataset.tg; $$("[data-tg]").forEach(x => x.setAttribute("aria-pressed", x === b)); picture(); }));

  // ------------------------------------------------------------ by hand: recheck a random weight by nudging, in float64
  function hand() {
    const ids = seqFor($("#teach-in").defaultValue), T = ids.length - 1, m = new Tr.Model(cfg, E.weights("aligned")), r = pass(m, ids);
    const n = T - P + 1, base = E.weights("aligned");
    const lossF64 = W => { const o = TB.forward(ids.slice(0, T), { weights: W, allLogits: true }); let L = 0;
      for (let t = P - 1; t < T; t++) { const row = o.all.subarray(t * V, (t + 1) * V); let mx = -Infinity; for (const v of row) mx = Math.max(mx, v); let z = 0; for (const v of row) z += Math.exp(v - mx); L -= row[ids[t + 1]] - mx - Math.log(z); }
      return L / n; };
    const keys = ["block0.attn.qkv.W", "block1.mlp.up.W", "embed.pos", "ln_f.g"], out = [];
    let worst = 0;
    for (const k of keys) {
      const g = r.G[k]; let i = 0; for (let q = 0; q < g.length; q++) if (Math.abs(g[q]) > Math.abs(g[i])) i = q;
      const W = Object.assign({}, base), a = Float32Array.from(base[k]); W[k] = a; const w0 = a[i];
      a[i] = w0 + 1e-3; const hp = a[i] - w0, Lp = lossF64(W); a[i] = w0 - 1e-3; const hm = w0 - a[i], Lm = lossF64(W);
      const fd = (Lp - Lm) / (hp + hm), rel = Math.abs(fd - g[i]) / Math.abs(fd); worst = Math.max(worst, rel); out.push(`${k}[${i}]`);
    }
    $("#hand-ok").innerHTML = `${TB.tick}<span>Rechecked in your browser: the largest-gradient number of ${out.join(", ")}, nudged and rerun in float64, agree with backpropagation to a relative gap of ${worst.toExponential(1)} or better.</span>`;
  }

  // ------------------------------------------------------------ try: teach it an answer
  let model = null, ids = null, step = 0;
  const lr = () => +$("#lr").value;
  function reset() {
    model = new Tr.Model(cfg, E.weights("aligned")); ids = seqFor($("#teach-in").value || $("#teach-in").defaultValue); step = 0;
    const r = pass(model, ids);
    $("#log").innerHTML = `<li><span class="n">step 0</span><span class="l">loss ${r.c.loss.toFixed(3)}</span><span class="a">${TB.esc(say(model))}</span></li>`;
    $("#side").textContent = "";
  }
  function steps(k) {
    if (!model) reset();
    for (let s = 0; s < k; s++) {
      const r = pass(model, ids), h = lr();
      for (const [name, p] of Object.entries(model.p)) { const g = r.G[name]; for (let i = 0; i < p.length; i++) p[i] -= h * g[i]; }
      step++;
    }
    const L = pass(model, ids).c.loss, said = say(model), goal = ($("#teach-in").value || "").trim();
    $("#log").insertAdjacentHTML("beforeend", `<li${said === goal ? ' class="hit"' : ""}><span class="n">step ${step}</span><span class="l">loss ${Number.isFinite(L) ? L.toFixed(3) : "∞"}</span><span class="a">${TB.esc(said)}</span></li>`);
    $("#side").textContent = `Same weights, another question: "What is the climate of San Diego?" now gets "${say(model, "What is the climate of San Diego?")}"`;
  }
  $("#teach").addEventListener("submit", e => { e.preventDefault(); reset(); });
  $("#lr").addEventListener("input", () => { $("#lr-v").textContent = lr(); });
  $("#step1").addEventListener("click", () => steps(1));
  $("#step5").addEventListener("click", () => steps(5));
  $("#undo").addEventListener("click", reset);

  TB.onTheme(picture);
  addEventListener("resize", picture);
  picture(); reset(); setTimeout(hand, 0);
})();
