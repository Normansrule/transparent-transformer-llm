/* Track D, stage 11: alignment. Preference pairs scored token by token by the lesson model and the frozen SFT model
   (tb.js TB.forward with model "aligned" or "sft", float64), the two recorded training runs drawn from the inlined logs,
   the DPO score rechecked in the browser, three saved versions of the model answering a question side by side, and
   a pair of the reader's own scored as DPO scores it. */
(function () {
  "use strict";
  const $ = s => document.querySelector(s), $$ = s => Array.from(document.querySelectorAll(s));
  const TB = window.TB, E = window.Engine, V = E.config.vocab_size, C = E.config.context_length;
  const css = k => getComputedStyle(document.documentElement).getPropertyValue(k).trim();
  const { LOG, PAIRS, BETA, PTS } = JSON.parse($("#log-data").textContent);
  const f = (v, d = 3) => v.toFixed(d), pct = p => (p * 100).toFixed(1) + "%";

  /** per-token log-probabilities of an answer given a question, as alignment.py scores it (answer tokens only) */
  function logp(model, q, a) {
    const P = E.encode(E.formatPrompt(q)).length, ids = E.encode(E.formatPrompt(q) + " " + a + "<|end|>"), T = ids.length - 1;
    if (T > C) return null;
    const { all } = TB.forward(ids.slice(0, T), { model, allLogits: true }), per = [];
    for (let t = P - 1; t < T; t++) { const r = all.subarray(t * V, (t + 1) * V); let mx = -Infinity; for (const v of r) mx = Math.max(mx, v); let z = 0; for (const v of r) z += Math.exp(v - mx); per.push(r[ids[t + 1]] - mx - Math.log(z)); }
    return { per, sum: per.reduce((s, v) => s + v, 0), pieces: ids.slice(P, T + 1).map(i => E.piece(i)) };
  }
  function score(q, a, b) {
    const x = { ac: logp("aligned", q, a), ar: logp("aligned", q, b), sc: logp("sft", q, a), sr: logp("sft", q, b) };
    if (Object.values(x).some(v => !v)) return null;
    const z = BETA * ((x.ac.sum - x.ar.sum) - (x.sc.sum - x.sr.sum));
    return Object.assign(x, { z, loss: -Math.log(1 / (1 + Math.exp(-z))) });
  }

  // ------------------------------------------------------------ picture: one pair, token by token
  function line(label, mine, ref) {
    return `<div class="pr"><span class="pl">${label}</span><span class="pieces">${mine.pieces.map((p, k) => {
      const d = mine.per[k] - ref.per[k], a = Math.min(1, Math.abs(d) / 4);
      return `<span class="pc ${d >= 0 ? "up" : "down"}" style="--a:${a.toFixed(3)}" title="${d >= 0 ? "+" : ""}${f(d, 2)}">${TB.show(p)}</span>`;
    }).join("")}</span><span class="ps">${mine.sum >= ref.sum ? "+" : ""}${f(mine.sum - ref.sum, 2)}</span></div>`;
  }
  function pair(i) {
    const r = PAIRS.find(p => p.i === i), s = score(r.prompt, r.chosen, r.rejected);
    $("#pair-q").innerHTML = `Question: <q>${TB.esc(r.prompt)}</q>`;
    $("#pair").innerHTML = line("chosen", s.ac, s.sc) + line("rejected", s.ar, s.sr);
    $("#pair-cap").textContent = `Right-hand numbers: change in log-probability of the whole answer, lesson model minus SFT model. Computed in your browser: z = ${BETA} × (${f(s.ac.sum - s.ar.sum, 2)} − (${f(s.sc.sum - s.sr.sum, 2)})) = ${f(s.z, 2)}, loss ${s.loss < 1e-3 ? s.loss.toExponential(2) : f(s.loss, 4)}.`;
  }
  $$("[data-pair]").forEach(b => b.addEventListener("click", () => { $$("[data-pair]").forEach(x => x.setAttribute("aria-pressed", x === b)); pair(+b.dataset.pair); }));

  // ------------------------------------------------------------ picture: every pair, before (SFT) and after (lesson model)
  const PER = 12, STEPS = Math.ceil(PTS.length / PER);
  let vk = 1e9;
  function vote(k) {
    vk = k;
    const cv = $("#vote"), r = devicePixelRatio || 1, W = cv.clientWidth || 720, H = Math.round(Math.min(420, Math.max(300, W * 0.55)));
    cv.width = W * r; cv.height = H * r; cv.style.height = H + "px";
    const g = cv.getContext("2d"); g.setTransform(r, 0, 0, r, 0, 0); g.clearRect(0, 0, W, H);
    const sl = v => Math.sign(v) * Math.log10(1 + Math.abs(v));          // a log scale either side of 0
    const top = Math.ceil(Math.log10(1 + Math.max(...PTS.flat().map(Math.abs))));
    const pl = 46, pr = 12, pt = 12, pb = 34, lim = top;
    const X = v => pl + (sl(v) + lim) / (2 * lim) * (W - pl - pr), Y = v => pt + (lim - sl(v)) / (2 * lim) * (H - pt - pb);
    g.strokeStyle = css("--line"); g.lineWidth = 1; g.font = `11px ${css("--mono")}`; g.fillStyle = css("--ink-2");
    const ticks = [0]; for (let e = 0; e < top; e++) ticks.push(10 ** e, -(10 ** e));
    ticks.forEach(v => {
      g.beginPath(); g.moveTo(X(v), pt); g.lineTo(X(v), H - pb); g.moveTo(pl, Y(v)); g.lineTo(W - pr, Y(v)); g.stroke();
      g.textAlign = "center"; g.textBaseline = "top"; g.fillText(String(v), X(v), H - pb + 5);
      g.textAlign = "right"; g.textBaseline = "middle"; g.fillText(String(v), pl - 6, Y(v));
    });
    g.textAlign = "center"; g.textBaseline = "bottom"; g.fillText("SFT model: chosen minus rejected", (pl + W - pr) / 2, H - 1);
    g.save(); g.translate(11, (pt + H - pb) / 2); g.rotate(-Math.PI / 2); g.textBaseline = "middle"; g.fillText("lesson model", 0, 0); g.restore();
    g.strokeStyle = css("--ink-2"); g.setLineDash([5, 4]); g.beginPath(); g.moveTo(pl, H - pb); g.lineTo(W - pr, pt); g.stroke(); g.setLineDash([]);
    const n = Math.min(PTS.length, k * PER); let up = 0, sft = 0, aln = 0;
    for (let i = 0; i < n; i++) {
      const [a, b] = PTS[i], above = b > a; up += above; sft += a > 0; aln += b > 0;
      g.fillStyle = css(above ? "--pos" : "--neg"); g.globalAlpha = i >= n - PER && n < PTS.length ? 1 : 0.7;
      g.beginPath(); g.arc(X(a), Y(b), i >= n - PER && n < PTS.length ? 4 : 2.6, 0, 7); g.fill();
    }
    g.globalAlpha = 1;
    $("#vote-cap").innerHTML = `${n} of ${PTS.length} pairs. The SFT model favoured the chosen answer in ${sft}; the lesson model in ${aln}. ` +
      `Training moved ${up} of them towards the chosen answer (pink, above the diagonal; the DPO score z is positive there). Both axes use a log scale either side of 0.`;
  }
  PLAY.bind($("#vote-play"), { n: STEPS + 1, ms: 70, step: k => vote(k), end: () => vote(1e9) });
  addEventListener("resize", () => vote(vk)); TB.onTheme(() => vote(vk));

  // ------------------------------------------------------------ picture: the recorded runs
  function fit(cv, ratio) {
    const r = devicePixelRatio || 1, W = cv.clientWidth || cv.width, H = Math.round(W * ratio);
    cv.width = W * r; cv.height = H * r; cv.style.height = H + "px";
    const g = cv.getContext("2d"); g.setTransform(r, 0, 0, r, 0, 0); g.clearRect(0, 0, W, H); return { g, W, H };
  }
  function chart(cv, xs, ys, ymax, ticks, dots) {
    const { g, W, H } = fit(cv, 0.56), pad = { l: 34, r: 10, t: 8, b: 22 }, total = xs[xs.length - 1] + 1;
    const X = s => pad.l + s / total * (W - pad.l - pad.r), Y = v => pad.t + (1 - v / ymax) * (H - pad.t - pad.b);
    g.strokeStyle = css("--line"); g.fillStyle = css("--ink-2"); g.font = `11.5px ${css("--mono")}`; g.lineWidth = 1;
    for (const v of ticks) { g.beginPath(); g.moveTo(pad.l, Y(v)); g.lineTo(W - pad.r, Y(v)); g.stroke(); g.fillText(String(v), 4, Y(v) + 4); }
    [0, total].forEach((s, i) => { g.textAlign = i ? "right" : "left"; g.fillText(String(s), X(s), H - 6); }); g.textAlign = "left";
    g.strokeStyle = css("--accent"); g.lineWidth = 1.8; g.beginPath(); xs.forEach((s, i) => (i ? g.lineTo(X(s), Y(ys[i])) : g.moveTo(X(s), Y(ys[i])))); g.stroke();
    if (dots) { g.fillStyle = css("--ink-2"); xs.forEach((s, i) => { g.beginPath(); g.arc(X(s), Y(dots[i] * ymax), 1.8, 0, 7); g.fill(); }); }
  }
  function curves() {
    chart($("#sft-curve"), LOG.sft.steps, LOG.sft.loss, 10, [0, 5, 10]);
    chart($("#dpo-curve"), LOG.dpo.steps, LOG.dpo.loss, 1, [0, 0.5, 1], LOG.dpo.acc);
  }

  // ------------------------------------------------------------ by hand: recheck the lesson's pair in float64
  function hand() {
    const r = PAIRS[0], s = score(r.prompt, r.chosen, r.rejected);
    $("#hand-ok").innerHTML = `${TB.tick}<span>Rechecked in your browser in float64: z = ${f(s.z)}, from log-probabilities ${f(s.ac.sum)}, ${f(s.ar.sum)}, ${f(s.sc.sum)} and ${f(s.sr.sum)}.</span>`;
  }

  // ------------------------------------------------------------ try: three versions, and a pair of your own
  const NAMES = [["base", "Base model"], ["sft", "After SFT"], ["aligned", "Lesson model"]];
  function three() {
    const q = ($("#ask-in").value || "").trim() || "What is the weather in Los Angeles?";
    $("#three").innerHTML = NAMES.map(([m, label]) => {
      const a = E.textOf(E.generate(m, E.encode(E.formatPrompt(q)), { temperature: 0 })).replace(/\s*\n\s*/g, " / ");
      return `<li><span class="seed">${label}</span><span class="ans">${TB.esc(a) || "(nothing)"}</span></li>`;
    }).join("");
  }
  function mine() {
    const q = ($("#ask-in").value || "").trim() || "What is the weather in Los Angeles?", a = $("#mine-a").value.trim(), b = $("#mine-b").value.trim();
    if (!a || !b) { $("#mine-cap").textContent = "Write both answers."; return; }
    const s = score(q, a, b);
    if (!s) { $("#mine-cap").textContent = `Too long: question and answer must fit in ${C} tokens.`; return; }
    const was = s.sc.sum - s.sr.sum, now = s.ac.sum - s.ar.sum;
    $("#mine-cap").textContent = `For "${q}": the SFT model ${was >= 0 ? "preferred the better answer" : "preferred the worse answer"} by ${f(Math.abs(was), 2)} in log-probability; the lesson model ${now >= 0 ? "prefers the better one" : "prefers the worse one"} by ${f(Math.abs(now), 2)}. DPO's score z = ${f(s.z, 2)}: ${s.z > 0 ? "alignment moved the model towards your better answer" : "alignment moved it away from your better answer"}.`;
  }
  $("#ask").addEventListener("submit", e => { e.preventDefault(); three(); mine(); });
  $("#mine").addEventListener("submit", e => { e.preventDefault(); mine(); });

  TB.onTheme(curves); addEventListener("resize", curves);
  pair(PAIRS[0].i); vote(1e9); curves(); three(); mine(); setTimeout(hand, 0);
})();
