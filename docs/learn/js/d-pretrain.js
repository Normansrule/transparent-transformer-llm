/* Track D, stage 9: pretraining. The recorded run (artifacts/pretrain_log.json, inlined in the page) with a scrubber,
   the next-token game scored live by the real base model and by an untrained one (docs/trainer.js Model), and a fresh
   model trained in the browser on the same corpus (Trainer.Run), one step per task so the page stays responsive. */
(function () {
  "use strict";
  const $ = s => document.querySelector(s), $$ = s => Array.from(document.querySelectorAll(s));
  const TB = window.TB, E = window.Engine, Tr = window.Trainer, cfg = Object.assign({}, E.config), V = cfg.vocab_size;
  const css = k => getComputedStyle(document.documentElement).getPropertyValue(k).trim();
  const LOG = JSON.parse($("#log-data").textContent), STEPS = LOG.steps[LOG.steps.length - 1] + 1;
  const SENT = "Los Angeles is usually sunny and warm. A normal day in Los Angeles is about 75 degrees.";
  const PROBE = "The weather in Los Angeles is", LIVE = 300;

  function fit(cv, ratio) {
    const r = devicePixelRatio || 1, W = cv.clientWidth || cv.width, H = Math.round(W * ratio);
    cv.width = W * r; cv.height = H * r; cv.style.height = H + "px";
    const g = cv.getContext("2d"); g.setTransform(r, 0, 0, r, 0, 0); g.clearRect(0, 0, W, H); return { g, W, H };
  }
  function axes(g, W, H, total, ymax) {
    const pad = { l: 34, r: 10, t: 8, b: 22 }, X = s => pad.l + s / total * (W - pad.l - pad.r), Y = v => pad.t + (1 - v / ymax) * (H - pad.t - pad.b);
    g.strokeStyle = css("--line"); g.fillStyle = css("--ink-2"); g.font = `11.5px ${css("--mono")}`; g.lineWidth = 1;
    for (let v = 0; v <= ymax; v += 1) { g.beginPath(); g.moveTo(pad.l, Y(v)); g.lineTo(W - pad.r, Y(v)); g.stroke(); g.fillText(String(v), 6, Y(v) + 4); }
    [0, total / 2, total].forEach((s, i) => { g.textAlign = ["left", "center", "right"][i]; g.fillText(String(Math.round(s)), X(s), H - 6); }); g.textAlign = "left";
    return { X, Y };
  }
  const line = (g, xs, ys, X, Y, color, w) => { g.strokeStyle = color; g.lineWidth = w; g.beginPath(); xs.forEach((s, i) => (i ? g.lineTo(X(s), Y(ys[i])) : g.moveTo(X(s), Y(ys[i])))); g.stroke(); };

  // ------------------------------------------------------------ picture: the recorded run
  function curve() {
    const s = +$("#scrub").value, { g, W, H } = fit($("#curve"), 0.32), { X, Y } = axes(g, W, H, STEPS, 7);
    line(g, LOG.steps, LOG.train, X, Y, css("--line-strong"), 1.2);
    g.fillStyle = css("--accent"); LOG.vsteps.forEach((v, i) => { g.beginPath(); g.arc(X(v), Y(LOG.val[i]), 3.5, 0, 7); g.fill(); });
    g.strokeStyle = css("--ink"); g.lineWidth = 1.5; g.beginPath(); g.moveTo(X(s), 6); g.lineTo(X(s), H - 22); g.stroke();
    let k = 0; for (let i = 0; i < LOG.steps.length; i++) if (LOG.steps[i] <= s) k = i;
    const sm = LOG.samples.filter(x => x.step <= s + 1).pop(), vk = LOG.vsteps.filter(v => v <= s).length - 1;
    $("#scrub-v").textContent = s;
    $("#scrub-cap").textContent = `Recorded. Step ${s}: training loss ${LOG.train[k].toFixed(3)} (step ${LOG.steps[k]}), held-out loss ${LOG.val[vk].toFixed(3)} (step ${LOG.vsteps[vk]}). Last sample before this point, at step ${sm.step}: "${sm.text.replace(/[\x00-\x08\x0b-\x1f]/g, c => String.fromCharCode(0x2400 + c.charCodeAt(0)))}"`;
  }
  $("#scrub").addEventListener("input", curve);

  // ------------------------------------------------------------ picture: the game, scored
  const ids = E.encode(SENT), n = ids.length - 1;
  function probs(m) { const lg = m.forward(Int32Array.from(ids.slice(0, n)), 1, n), out = [];
    for (let t = 0; t < n; t++) { const r = lg.subarray(t * V, (t + 1) * V); let mx = -Infinity; for (const v of r) mx = Math.max(mx, v); let z = 0; for (const v of r) z += Math.exp(v - mx); out.push(Math.exp(r[ids[t + 1]] - mx) / z); }
    return out; }
  const P = { base: probs(new Tr.Model(cfg, E.weights("base"))), fresh: probs(new Tr.Model(Object.assign({}, cfg, { seed: 1337 }))) };
  let which = "base";
  function game() {
    const p = P[which], L = -p.reduce((s, v) => s + Math.log(v), 0) / n;
    $("#game").innerHTML = `<span class="g-first">${TB.show(E.piece(ids[0]))}</span>` + p.map((v, t) => `<span class="g" title="${(v * 100).toFixed(1)}%"><i style="height:${Math.max(2, v * 100).toFixed(1)}%"></i><b>${TB.show(E.piece(ids[t + 1]))}</b></span>`).join("");
    $("#game-cap").textContent = `${which === "base" ? "Pretrained" : "Untrained (random weights, same architecture)"}: average loss ${L.toFixed(3)}, perplexity ${Math.exp(L).toFixed(which === "base" ? 2 : 0)}. ${p.filter(v => v > 0.5).length} of ${n} tokens got more than half the chance.`;
  }
  $$("[data-m]").forEach(b => b.addEventListener("click", () => { which = b.dataset.m; $$("[data-m]").forEach(x => x.setAttribute("aria-pressed", x === b)); game(); }));
  $("#hand-ok").innerHTML = `${TB.tick}<span>Recomputed in your browser: average loss ${(-P.base.reduce((s, v) => s + Math.log(v), 0) / n).toFixed(3)} pretrained, ${(-P.fresh.reduce((s, v) => s + Math.log(v), 0) / n).toFixed(3)} untrained.</span>`;

  // ------------------------------------------------------------ try: train from scratch
  const bpe = new Tr.BPE(window.MODEL.merges);
  let run = null, mine = [], timer = 0, seed = 1337;
  function fresh() {
    run = new Tr.Run({ bpe, text: window.CORPUS, cfg: Object.assign({}, cfg, { seed }), batch: 8, steps: LIVE, lr: 3e-3 }); mine = [];
    $("#live-samples").innerHTML = ""; sample(); live();
    $("#live-cap").textContent = `Not started. Step 0 of ${LIVE}. Random start ${seed}.`;
  }
  function sample() {
    const out = run.model.generate(bpe.encode(PROBE), 14, { temperature: 0.7, seed: 1 });
    $("#live-samples").insertAdjacentHTML("beforeend", `<li><span class="n">step ${run.step}</span><span class="a">${TB.esc((PROBE + bpe.decode(out)).replace(/[\x00-\x08\x0b-\x1f]/g, c => String.fromCharCode(0x2400 + c.charCodeAt(0))))}</span></li>`);
  }
  function live() {
    const { g, W, H } = fit($("#live"), 0.26), { X, Y } = axes(g, W, H, LIVE, 7);
    const k = LOG.steps.filter(s => s <= LIVE).length; line(g, LOG.steps.slice(0, k), LOG.train.slice(0, k), X, Y, css("--line-strong"), 1.2);
    if (mine.length) line(g, mine.map((_, i) => i), mine, X, Y, css("--accent"), 2);
  }
  function tick() {
    if (!timer) return;
    const r = run.trainStep(); mine.push(r.loss);
    if (run.step % 25 === 0) sample();
    live();
    $("#live-cap").textContent = `Your run, step ${run.step} of ${LIVE}: loss ${r.loss.toFixed(3)}, learning rate ${r.lr.toExponential(2)}, gradient length ${r.gnorm.toFixed(2)} before clipping.`;
    if (run.step >= LIVE) { stop(); $("#live-cap").textContent += " Done."; return; }
    timer = setTimeout(tick, 0);
  }
  function stop() { clearTimeout(timer); timer = 0; $("#go").disabled = run.step >= LIVE; $("#stop").disabled = true; }
  $("#go").addEventListener("click", () => { if (timer) return; $("#go").disabled = true; $("#stop").disabled = false; timer = setTimeout(tick, 0); });
  $("#stop").addEventListener("click", stop);
  $("#again").addEventListener("click", () => { stop(); seed += 1; fresh(); $("#go").disabled = false; });

  const redraw = () => { curve(); live(); };
  TB.onTheme(redraw); addEventListener("resize", redraw);
  curve(); game(); fresh();
})();
