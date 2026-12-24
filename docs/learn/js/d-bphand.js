/* Track C, stage 3: backpropagation by hand on the classic 2-2-1 network. bp221() is the function from docs/math.html,
   inlined into the page at build time. The picture draws the network in four phases; the try angle trains it. */
(function () {
  "use strict";
  const $ = s => document.querySelector(s), $$ = s => Array.from(document.querySelectorAll(s));
  const TB = window.TB, bp = window.bp221;
  const css = k => getComputedStyle(document.documentElement).getPropertyValue(k).trim();
  const S0 = { x1: 0.35, x2: 0.7, t: 0.5, lr: 1, w: { w11: 0.2, w21: 0.2, w12: 0.3, w22: 0.3, w13: 0.3, w23: 0.9 } };
  const f = (v, d = 4) => v.toFixed(d), sgn = v => (v >= 0 ? "+" : "−") + Math.abs(v).toFixed(4);

  // ------------------------------------------------------------ picture: the network in four phases
  const N = { x1: [90, 80], x2: [90, 220], h3: [320, 80], h4: [320, 220], o5: [550, 150] };
  const E = [["x1", "h3", "w11"], ["x2", "h3", "w21"], ["x1", "h4", "w12"], ["x2", "h4", "w22"], ["h3", "o5", "w13"], ["h4", "o5", "w23"]];
  let ph = "fwd";
  function draw() {
    const r = bp(S0), svg = $("#net"), ink = css("--ink"), ink2 = css("--ink-2"), acc = css("--accent"), line = css("--line-strong"), bg = css("--bg");
    const val = { x1: S0.x1, x2: S0.x2, h3: r.y3, h4: r.y4, o5: r.y5 };
    const del = { h3: r.d3, h4: r.d4, o5: r.d5 };
    let s = "";
    for (const [a, b, k] of E) {
      // flat edges are labelled at their middle; the two crossing ones a third of the way along, so they miss each other
      const [x1, y1] = N[a], [x2, y2] = N[b], flat = y1 === y2, tt = a[0] === "x" && !flat ? 0.3 : 0.5, mx = x1 + (x2 - x1) * tt, upd = ph === "upd";
      const my = y1 + (y2 - y1) * tt + (flat && y1 > 150 ? 22 : flat && upd ? -22 : -8);   // the lower flat edge is labelled underneath
      const back = ph === "back" && b !== "x", w = upd ? r.nw[k] : S0.w[k], ch = r.nw[k] - S0.w[k];
      s += `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${back ? acc : line}" stroke-width="${back ? 2.5 : 1.5}"/>`;
      s += `<text x="${mx}" y="${my}" text-anchor="middle" class="wl" fill="${ink}" paint-order="stroke" stroke="${bg}" stroke-width="5">${k} ${upd ? `${f(w)}<tspan x="${mx}" dy="14">(${sgn(ch)})</tspan>` : f(w, 1)}</text>`;
    }
    for (const [k, [x, y]] of Object.entries(N)) {
      const isIn = k[0] === "x";
      s += `<circle cx="${x}" cy="${y}" r="34" fill="${bg}" stroke="${ph === "back" && !isIn ? acc : ink}" stroke-width="2"/>`;
      s += `<text x="${x}" y="${y - 4}" text-anchor="middle" class="nl" fill="${ink2}">${isIn ? k : k === "o5" ? "y5" : "y" + k[1]}</text>`;
      s += `<text x="${x}" y="${y + 14}" text-anchor="middle" class="nv" fill="${ink}">${f(val[k])}</text>`;
      if (ph === "back" && !isIn) s += `<text x="${x}" y="${y + 54}" text-anchor="middle" class="nd" fill="${acc}">δ ${f(del[k], 5)}</text>`;
    }
    if (ph !== "fwd") s += `<text x="${N.o5[0]}" y="${N.o5[1] - 62}" text-anchor="middle" class="nd" fill="${ink}">target ${S0.t} · error ${f(r.err)}</text>`;
    svg.innerHTML = s;
    $("#net-cap").textContent = {
      fwd: `Forward: each neuron adds up its weighted inputs and squashes the sum with the sigmoid. The output is ${f(r.y5)}.`,
      err: `Error: target ${S0.t} minus output ${f(r.y5)} is ${f(r.err)}. The loss ½(error)² is ${f(r.loss, 6)}.`,
      back: `Backward: the output delta δ5 = ${f(r.d5, 5)}, then each hidden delta is its slope times its weight to the output times δ5.`,
      upd: `Update: each weight changes by learning rate × delta × the value it carried. Run forward again and the output is ${f(bp({ ...S0, w: r.nw }).y5)}.`,
    }[ph];
  }
  $$("[data-ph]").forEach(b => b.addEventListener("click", () => { ph = b.dataset.ph; $$("[data-ph]").forEach(x => x.setAttribute("aria-pressed", x === b)); draw(); }));

  // ------------------------------------------------------------ by hand: recomputed here
  const r0 = bp(S0);
  $("#hand-ok").innerHTML = `${TB.tick}<span>Recomputed in your browser: y5 = ${r0.y5.toFixed(12)}, new w13 = ${r0.nw.w13.toFixed(12)}.</span>`;

  // ------------------------------------------------------------ try: train it
  const ids = ["x1", "x2", "t", "lr"], val = k => +$("#s-" + k).value;
  let w = null, hist = [];
  function fit(cv, ratio) {
    const r = devicePixelRatio || 1, W = cv.clientWidth || cv.width, H = Math.round(W * ratio);
    cv.width = W * r; cv.height = H * r; cv.style.height = H + "px";
    const g = cv.getContext("2d"); g.setTransform(r, 0, 0, r, 0, 0); g.clearRect(0, 0, W, H); return { g, W, H };
  }
  function state() { return { x1: val("x1"), x2: val("x2"), t: val("t"), lr: val("lr"), w }; }
  function reset() { w = Object.assign({}, S0.w); hist = [bp(state()).y5]; plot(); }
  function step(k) { for (let i = 0; i < k; i++) { w = bp(state()).nw; hist.push(bp(state()).y5); } plot(); }
  function plot() {
    const { g, W, H } = fit($("#curve"), 0.26), pad = { l: 40, r: 10, t: 10, b: 22 }, n = Math.max(10, hist.length - 1);
    const X = i => pad.l + i / n * (W - pad.l - pad.r), Y = v => pad.t + (1 - v) * (H - pad.t - pad.b), s = state();
    g.font = `11.5px ${css("--mono")}`; g.lineWidth = 1;
    for (const v of [0, 0.5, 1]) { g.strokeStyle = css("--line"); g.beginPath(); g.moveTo(pad.l, Y(v)); g.lineTo(W - pad.r, Y(v)); g.stroke(); g.fillStyle = css("--ink-2"); g.fillText(v.toFixed(1), 6, Y(v) + 4); }
    g.setLineDash([5, 4]); g.strokeStyle = css("--ink-2"); g.beginPath(); g.moveTo(pad.l, Y(s.t)); g.lineTo(W - pad.r, Y(s.t)); g.stroke(); g.setLineDash([]);
    g.strokeStyle = css("--accent"); g.lineWidth = 2; g.beginPath(); hist.forEach((v, i) => (i ? g.lineTo(X(i), Y(v)) : g.moveTo(X(i), Y(v)))); g.stroke();
    g.fillStyle = css("--ink-2"); g.textAlign = "right"; g.fillText(`${n} steps`, W - pad.r, H - 6); g.textAlign = "left";
    const r = bp(s);
    $("#curve-cap").textContent = `After ${hist.length - 1} steps: output ${f(r.y5)}, target ${s.t} (dashed), error ${f(r.err)}. Weights: ${Object.entries(w).map(([k, v]) => `${k} ${f(v, 3)}`).join(", ")}.`;
  }
  ids.forEach(k => $("#s-" + k).addEventListener("input", () => { $("#v-" + k).textContent = val(k); if (k === "lr") return plot(); reset(); }));
  $("#st1").addEventListener("click", () => step(1));
  $("#st10").addEventListener("click", () => step(10));
  $("#st100").addEventListener("click", () => step(100));
  $("#reset").addEventListener("click", reset);

  TB.onTheme(() => { draw(); plot(); }); addEventListener("resize", plot);
  draw(); reset();
})();
