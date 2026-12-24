/* Track B, stage 1: linear regression. The picture draws the least-squares line and its errors; the try angle lets
   the reader fit a line by hand. Play the search tries slope after slope and draws the loss for each. Everything is recomputed here by js/classic.js. */
(function () {
  "use strict";
  const $ = s => document.querySelector(s), $$ = s => Array.from(document.querySelectorAll(s));
  const TB = window.TB, CL = window.CL, PL = window.PL, IRIS = JSON.parse($("#iris").textContent);
  const tr = IRIS.filter(r => !r[5]), te = IRIS.filter(r => r[5]), x = tr.map(r => r[2]), y = tr.map(r => r[3]);
  const L = CL.leastSquares(x, y), best = CL.mse(L.w, L.b, x, y), f = (v, d = 4) => v.toFixed(d);
  const pts = IRIS.map(r => [r[2], r[3], r[4], !!r[5]]), base = { xr: [0.5, 7.5], yr: [-0.2, 2.8], xlab: "petal length (cm)", ylab: "petal width (cm)", pts };
  $("#lr-legend").innerHTML = PL.legend();
  let res = true, k = null;                  // k: frame of Play the search (null: the finished picture)
  // Play the search: try slopes 0, 0.05, ..., 0.8, each with its best intercept b = mean(y) - w mean(x), then the least-squares slope
  const WS = Array.from({ length: 17 }, (_, i) => i * 0.05), lossAt = w => CL.mse(w, L.ym - w * L.xm, x, y), top = lossAt(0) * 1.08;
  function picture() {
    const w = k === null || k >= WS.length ? L.w : WS[k], b = L.ym - w * L.xm, m = lossAt(w);
    const segs = res ? tr.map(r => [r[2], r[3], r[2], w * r[2] + b, "--ink-2"]) : [];
    PL.plot($("#lr-plot"), { ...base, segs, fns: [{ f: v => w * v + b, colour: k === null || k >= WS.length ? "--ink" : "--accent", width: 2.5 }] });
    const seen = k === null ? [] : WS.slice(0, Math.min(k + 1, WS.length)).map(v => [v, lossAt(v)]);
    PL.plot($("#lr-loss"), { ratio: 0.36, xr: [0, 0.8], yr: [0, top], xlab: "slope w (each with its best intercept)", ylab: "MSE", fns: [{ f: lossAt, colour: "--ink-2", width: 1.5 }],
      polys: [...(seen.length ? [{ pts: seen, colour: "--accent", width: 1.5, dots: 3.5 }] : []), { pts: [[w, m]], colour: k === null || k >= WS.length ? "--ink" : "--accent", dots: 6 }],
      segs: [[L.w, 0, L.w, best, "--ink-2"]] });
    if (k === null || k >= WS.length) $("#lr-cap").textContent = `width = ${f(L.w)} × length − ${f(-L.b)}. Mean squared error ${f(best)} on the ${tr.length} training flowers, ${f(CL.mse(L.w, L.b, te.map(r => r[2]), te.map(r => r[3])))} on the ${te.length} test flowers. ${k === null ? "Below: the loss for every slope; the line sits at its bottom." : "The bottom of the curve: no slope does better."}`;
    else {
      const prev = k ? lossAt(WS[k - 1]) : null;
      $("#lr-cap").textContent = `Slope w = ${w.toFixed(2)}, intercept b = ${b.toFixed(3)} (the best for that slope). Mean squared error ${f(m)}${prev === null ? "." : m < prev ? `, down from ${f(prev)}.` : `, up from ${f(prev)}: past the bottom.`}`;
    }
  }
  $$("[data-res]").forEach(b => b.addEventListener("click", () => { res = b.dataset.res === "on"; $$("[data-res]").forEach(o => o.setAttribute("aria-pressed", o === b)); picture(); }));
  PLAY.bind($("#lr-play"), { n: WS.length + 1, ms: 650, step: i => { k = i; picture(); }, end: () => { k = WS.length; picture(); } });
  $("#hand-ok").innerHTML = `${TB.tick}<span>Recomputed in your browser: w = ${L.w.toFixed(12)}, b = ${L.b.toFixed(12)}.</span>`;

  const val = k => +$("#s-" + k).value;
  function mine() {
    const w = val("w"), b = val("b"), m = CL.mse(w, b, x, y);
    $("#v-w").textContent = w; $("#v-b").textContent = b;
    PL.plot($("#my-plot"), { ...base, segs: tr.map(r => [r[2], r[3], r[2], w * r[2] + b, "--ink-2"]), fns: [{ f: v => L.w * v + L.b, colour: "--ink-2", width: 1, dash: [6, 4] }, { f: v => w * v + b, colour: "--accent", width: 2.5 }] });
    $("#my-cap").textContent = `Your line: width = ${w} × length ${b < 0 ? "−" : "+"} ${Math.abs(b)}. Mean squared error ${f(m)}, ${m <= best + 1e-9 ? "as low as it can go" : `${f(m / best, 2)} times the best line's ${f(best)}`} (dashed).`;
  }
  ["w", "b"].forEach(k => $("#s-" + k).addEventListener("input", mine));
  $("#snap").addEventListener("click", () => { $("#s-w").value = L.w.toFixed(3); $("#s-b").value = L.b.toFixed(2); mine(); });
  const all = () => { picture(); mine(); };
  TB.onTheme(all); addEventListener("resize", all); all();
})();
