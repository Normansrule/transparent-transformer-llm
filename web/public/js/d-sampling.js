/* Track D, stage 12: sampling. The real next-token distribution with temperature, top-k and top-p applied in the
   same order as sampling.sample_next and engine.js, worked steps, and seeded generation of whole answers. */
(function () {
  "use strict";
  const $ = s => document.querySelector(s), TB = window.TB, E = window.Engine;
  const css = k => getComputedStyle(document.documentElement).getPropertyValue(k).trim();
  const plain = s => TB.show(s).replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/&amp;/g, "&").replace(/&quot;/g, '"');
  TB.load();
  let z = null;
  const dials = () => {
    const tau = +$("#tau").value, k = +$("#topk").value, p = +$("#topp").value;
    return { tau, topK: k >= 50 ? null : k, topP: p >= 1 ? null : p };
  };
  function cut(o) {                                                    // returns { p1: tau = 1, final, keep }
    let sc = Array.from(z, v => v / o.tau);
    const keep = new Array(sc.length).fill(true);
    if (o.topK) { const kth = sc.slice().sort((a, b) => b - a)[o.topK - 1]; sc.forEach((v, i) => { if (v < kth) keep[i] = false; }); }
    if (o.topP) {
      const p = TB.softmax(sc.map((v, i) => (keep[i] ? v : -Infinity))), order = p.map((_, i) => i).sort((a, b) => p[b] - p[a]);
      let c = 0, n = 0; while (n < order.length) { c += p[order[n++]]; if (c >= o.topP) break; }
      const nuc = new Set(order.slice(0, n)); keep.forEach((k, i) => { if (!nuc.has(i)) keep[i] = false; });
    }
    const final = TB.softmax(sc.map((v, i) => (keep[i] ? v : -Infinity)));
    return { p1: TB.softmax(z), final, keep };
  }
  function picture() {
    const o = dials();
    $("#tau-v").textContent = o.tau.toFixed(2); $("#topk-v").textContent = o.topK ?? "off"; $("#topp-v").textContent = o.topP ? o.topP.toFixed(2) : "off";
    const { p1, final, keep } = cut(o), order = p1.map((_, i) => i).sort((a, b) => p1[b] - p1[a]).slice(0, 12);
    TB.bars($("#dist"), order.map(id => ({ label: TB.show(E.piece(id)), v: final[id], ghost: p1[id], bar: keep[id] ? "" : "cut", cls: keep[id] ? "" : "dim", text: keep[id] ? TB.pct(final[id], 2) : "cut" })), { max: 1 });
    const kept = keep.filter(Boolean).length, H = -final.reduce((a, p) => a + (p > 0 ? p * Math.log2(p) : 0), 0);
    $("#dist-cap").textContent = `${kept} of ${E.V} tokens can be drawn. Entropy ${H.toFixed(3)} bits (0 = certain, ${Math.log2(E.V).toFixed(2)} = all equal). Top ${order.length} tokens shown.`;
  }
  ["#tau", "#topk", "#topp"].forEach(s => $(s).addEventListener("input", picture));

  function hand() {
    const r = TB.hand($("#hand"), ["logit", "softmax", "sample", "detok"]);
    $("#hand-ok").innerHTML = `${TB.tick}<span>Every worked value matches the model's own tensor (largest gap ${r.worst.toExponential(1)}).</span>`;
  }

  // ------------------------------------------------------------ try: whole answers
  $("#gen").addEventListener("click", () => {
    const o = dials(), s0 = Math.max(0, Math.floor(+$("#seed0").value || 0)), box = $("#answers"), ids = TB.tr.ids;
    box.innerHTML = ""; $("#gen").disabled = true;
    let n = 0;
    (function next() {
      const seed = s0 + n, steps = E.generate("aligned", ids, { temperature: o.tau, topK: o.topK || undefined, topP: o.topP || undefined, seed, maxNew: 48 });
      const li = document.createElement("li");
      li.innerHTML = `<span class="seed">seed ${seed}</span><span class="ans">${TB.esc(E.textOf(steps)) || "(ended at once)"}</span><span class="small">${steps.length} tokens</span>`;
      box.append(li);
      if (++n < 5) setTimeout(next, 0); else $("#gen").disabled = false;
    })();
  });

  // ------------------------------------------------------------ picture: the draw, step by step
  // The same loop as Engine.generate (engine forward, sampleNext, the seeded generator), with each step's random
  // number kept. The answer must equal Engine.generate's for the same seed and dials, or the page says so.
  const mulberry = seed => { let a = seed >>> 0; return () => { a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; };
  let R = null;
  function drawRun() {
    const d = dials(), o = { temperature: d.tau, topK: d.topK || undefined, topP: d.topP || undefined }, seed = Math.max(0, Math.floor(+$("#draw-seed").value || 0));
    const w = E.weights("aligned"), gen = mulberry(seed), CTX = E.config.context_length, stop = E.encode("<|end|>")[0], ids = TB.tr.ids.slice(), steps = [];
    for (let n = 0; n < 48; n++) {
      let r = null; const rand = () => (r = gen());
      const s = E.sampleNext(E.forward(w, ids.slice(-CTX), false).logits, o, rand);
      const kept = []; s.final.forEach((p, i) => { if (p > 0) kept.push({ id: i, p }); });
      steps.push({ id: s.id, p: s.final[s.id], raw: s.raw[s.id], r, kept });
      if (s.id === stop) break;
      ids.push(s.id);
    }
    const ref = E.generate("aligned", TB.tr.ids, Object.assign({ seed, maxNew: 48 }, o)).map(x => x.id);
    R = { steps, seed, d, same: ref.join() === steps.map(x => x.id).join() };
  }
  function drawFrame(k) {                                          // k = steps shown
    if (!R) drawRun();
    const cv = $("#draw"), r = devicePixelRatio || 1, W = cv.clientWidth || 720, Hh = 92;
    cv.width = W * r; cv.height = Hh * r; cv.style.height = Hh + "px";
    const g = cv.getContext("2d"); g.setTransform(r, 0, 0, r, 0, 0); g.clearRect(0, 0, W, Hh);
    const ink = css("--ink"), ink2 = css("--ink-2"), pos = css("--pos"), line = css("--line-strong"), surf = css("--surface"), mono = css("--mono");
    const N = R.steps.length, i = Math.min(N, k) - 1;
    g.font = `11px ${mono}`; g.textBaseline = "middle";
    if (i < 0) { g.fillStyle = ink2; g.fillText("Press Play: each step draws a random number between 0 and 1.", 0, Hh / 2); }
    else {
      const st = R.steps[i], x0 = 0, y0 = 22, sh = 34, sw = W - 1;
      let x = x0;
      st.kept.forEach(t => {                                       // the kept tokens, in token order, as engine.js walks them
        const wd = t.p * sw, on = t.id === st.id;
        g.fillStyle = on ? pos : surf; g.fillRect(x, y0, Math.max(1, wd), sh);
        g.strokeStyle = line; g.lineWidth = 1; g.strokeRect(x + 0.5, y0 + 0.5, Math.max(1, wd) - 1, sh - 1);
        if (wd > 46) { g.fillStyle = on ? surf : ink; g.font = `${on ? 650 : 400} 11px ${mono}`; const lab = plain(E.piece(t.id)); let s = lab; while (s.length > 1 && g.measureText(s).width > wd - 8) s = s.slice(0, -1); g.fillText(s, x + 4, y0 + sh / 2); }
        x += wd;
      });
      g.fillStyle = ink2; g.font = `11px ${mono}`; g.fillText("0", 0, y0 + sh + 12); g.textAlign = "right"; g.fillText("1", W - 1, y0 + sh + 12); g.textAlign = "left";
      if (st.r !== null) {                                         // the random number, as a pointer
        const px = st.r * sw; g.fillStyle = ink; g.beginPath(); g.moveTo(px, y0 - 2); g.lineTo(px - 6, y0 - 12); g.lineTo(px + 6, y0 - 12); g.closePath(); g.fill();
        g.strokeStyle = ink; g.lineWidth = 2; g.beginPath(); g.moveTo(px, y0); g.lineTo(px, y0 + sh); g.stroke();
        g.textAlign = px > W - 80 ? "right" : "left"; g.fillText(`r = ${st.r.toFixed(3)}`, px + (px > W - 80 ? -9 : 9), y0 - 10); g.textAlign = "left";
      } else { g.fillStyle = ink2; g.fillText("greedy: no random number, the top token is taken", 0, 10); }
    }
    $("#draw-text").innerHTML = R.steps.slice(0, Math.max(0, k)).map((s, j) => `<span class="dt${s.p < 0.5 ? " low" : ""}${j === i ? " now" : ""}" title="${TB.pct(s.p)}">${TB.show(E.piece(s.id))}</span>`).join("");
    if (k >= N) {
      const low = R.steps.filter(s => s.p < 0.5).length;
      $("#draw-cap").innerHTML = `Seed ${R.seed}, τ = ${R.d.tau.toFixed(2)}${R.d.topK ? `, top-k ${R.d.topK}` : ""}${R.d.topP ? `, top-p ${R.d.topP.toFixed(2)}` : ""}: ${N} tokens. ${low} of them had less than a 50% chance when drawn (underlined). ${R.same ? `${TB.tick}<span>The same answer as <code>Engine.generate</code> with this seed.</span>` : "This differs from Engine.generate."}`;
    } else if (i >= 0) {
      const st = R.steps[i];
      $("#draw-cap").innerHTML = `Step ${i + 1}: ${st.kept.filter(t => t.p >= 0.001).length} of ${st.kept.length} drawable tokens have at least 0.1%. ${st.r !== null ? `r = ${st.r.toFixed(3)} lands on` : "Greedy takes"} ${TB.show(E.piece(st.id))}, which has ${TB.pct(st.p)} after the dials (${TB.pct(st.raw)} at τ = 1).`;
    } else $("#draw-cap").textContent = "";
  }
  PLAY.bind($("#draw-play"), { get n() { return R.steps.length + 1; }, ms: 520, step: k => { if (k === 0) drawRun(); drawFrame(k); }, end: () => drawFrame(R.steps.length) });
  const redraw = () => { R = null; drawFrame(1e9); };
  ["#tau", "#topk", "#topp"].forEach(s => $(s).addEventListener("change", redraw));
  $("#draw-seed").addEventListener("change", redraw);

  TB.own(() => { z = TB.forward(TB.tr.ids).logits; picture(); hand(); $("#answers").innerHTML = ""; redraw(); });
  TB.onTheme(() => { hand(); drawFrame(R ? R.steps.length : 0); });
  addEventListener("resize", () => drawFrame(R ? R.steps.length : 0));
  z = TB.forward(TB.tr.ids).logits; picture(); hand(); drawFrame(1e9);
})();
