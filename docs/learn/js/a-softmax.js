/* Track A, stage 4: softmax. The lesson model's 768 scores after the lesson question (TB.forward, in your browser),
   turned into chances at three temperatures; the try angle does the same for the reader's own question. */
(function () {
  "use strict";
  const $ = s => document.querySelector(s), $$ = s => Array.from(document.querySelectorAll(s));
  const TB = window.TB, E = window.Engine, Q = "What is the weather in Los Angeles?";
  const esc = s => s.replace(/[&<>]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" })[c]);
  const pc = (v, d = 1) => (v < 0.001 && v > 0 ? "<0.1" : (100 * v).toFixed(d)) + "%";
  const score = q => Array.from(TB.forward(E.encode(E.formatPrompt(q)).slice(-(E.config.context_length - 1))).logits);
  const soft = (z, t) => { const m = Math.max(...z) / t, e = z.map(v => Math.exp(v / t - m)), s = e.reduce((a, v) => a + v, 0); return e.map(v => v / s); };
  const H = p => -p.reduce((s, v) => s + (v > 0 ? v * Math.log(v) : 0), 0);
  const rows = (z, p) => z.map((_, k) => k).sort((a, b) => z[b] - z[a]).slice(0, 8)
    .map(k => ({ label: esc(JSON.stringify(E.piece(k))), v: p[k], text: pc(p[k]) }));

  const z0 = score(Q);
  let t0 = 1;
  function picture() {
    const p = soft(z0, t0), top = rows(z0, p);
    TB.bars($("#sm-bars"), top, { max: 1 });
    const s8 = top.reduce((a, r) => a + r.v, 0);
    $("#sm-cap").textContent = `Temperature ${t0}: the top 8 take ${pc(s8, 2)} of the chance; the other ${z0.length - 8} tokens share the rest. Entropy ${H(p).toFixed(3)} nats.`;
  }
  $$("[data-t]").forEach(b => b.addEventListener("click", () => { t0 = +b.dataset.t; $$("[data-t]").forEach(o => o.setAttribute("aria-pressed", o === b)); picture(); }));
  PLAY.bind($("#sm-play"), { n: 56, ms: 90, step: k => { t0 = +(0.2 + 2.8 * k / 55).toFixed(2); $$("[data-t]").forEach(o => o.setAttribute("aria-pressed", +o.dataset.t === t0)); picture(); } });
  const p1 = soft(z0, 1), s = z0.reduce((a, v) => a + Math.exp(v - Math.max(...z0)), 0);
  $("#hand-ok").innerHTML = `${TB.tick}<span>Recomputed in your browser: the sum over all ${z0.length} tokens is ${s.toFixed(9)}; the top chance is ${Math.max(...p1).toFixed(9)}.</span>`;

  let zq = null;
  function mine(e) {
    if (e) e.preventDefault();
    const q = $("#sm-in").value.trim() || Q;
    if (!zq || e) zq = score(q);
    const t = +$("#sm-t").value, p = soft(zq, t), top = rows(zq, p);
    $("#v-t").textContent = t.toFixed(2);
    TB.bars($("#try-bars"), top, { max: 1 });
    $("#try-cap").textContent = `${top[0].label.replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/&amp;/g, "&")} first, with ${top[0].text}. Entropy ${H(p).toFixed(3)} nats, about ${Math.exp(H(p)).toFixed(1)} equally likely tokens' worth of doubt.`;
  }
  $("#sm-form").addEventListener("submit", mine);
  $("#sm-t").addEventListener("input", () => mine());
  picture(); mine();
})();
