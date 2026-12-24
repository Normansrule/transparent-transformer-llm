/* Track B, stage 4: overfitting. Polynomials of degree 0..9 through the fitting flowers (js/classic.js, Householder
   QR), the error on fitting and validation flowers, and a try angle that changes how many flowers are used. */
(function () {
  "use strict";
  const $ = s => document.querySelector(s), $$ = s => Array.from(document.querySelectorAll(s));
  const TB = window.TB, CL = window.CL, PL = window.PL, IRIS = JSON.parse($("#iris").textContent), O = JSON.parse($("#of-data").textContent);
  const big = v => (v >= 1e4 ? v.toExponential(1).replace("e+", " × 10^") : v.toFixed(v >= 100 ? 0 : 3));
  function model(n, d) {
    const fit = O.perm.slice(0, n), val = O.perm.slice(n), xs = fit.map(i => IRIS[i][0]), mu = CL.mean(xs), sd = Math.sqrt(CL.mean(xs.map(v => (v - mu) ** 2)));
    const z = v => (v - mu) / sd, c = CL.polyfit(fit.map(i => z(IRIS[i][0])), fit.map(i => IRIS[i][2]), d);
    const err = idx => idx.length ? CL.mean(idx.map(i => (CL.polyval(c, z(IRIS[i][0])) - IRIS[i][2]) ** 2)) : NaN;
    return { fit, val, c, f: v => CL.polyval(c, z(v)), efit: err(fit), eval: err(val), etest: err(O.test) };
  }
  const view = { xr: [4.1, 8.1], yr: [-1, 8], xlab: "sepal length (cm)", ylab: "petal length (cm)", ratio: 0.55 };
  const pts = m => [...m.val.map(i => [IRIS[i][0], IRIS[i][2], 3, true]), ...m.fit.map(i => [IRIS[i][0], IRIS[i][2], IRIS[i][4], false])];
  const M = Array.from({ length: 10 }, (_, d) => model(O.nfit, d));
  let deg = 1, upto = 9;        // upto: while Play runs, the error chart shows degrees 0..upto only
  function picture() {
    const m = M[deg], prev = upto < 9 && deg > 0 ? [{ f: M[deg - 1].f, colour: "--ink-2", width: 1.5, dash: [5, 4] }] : [];
    PL.plot($("#of-plot"), { ...view, pts: pts(m), fns: [...prev, { f: m.f, colour: "--ink", width: 2.5 }] });
    $("#of-cap").textContent = `Degree ${deg}: error ${m.efit.toFixed(3)} on the ${m.fit.length} fitting flowers, ${big(m.eval)} on the ${m.val.length} validation flowers.`;
    const r = PL.plot($("#of-err"), { xr: [-0.3, 9.3], yr: [0.1, 1e9], ylog: true, xlab: "degree", ylab: "mean squared error", ratio: 0.32,
      polys: [{ pts: M.slice(0, upto + 1).map((q, d) => [d, q.efit]), colour: "--ink-2", width: 2, dots: 3 }, { pts: M.slice(0, upto + 1).map((q, d) => [d, q.eval]), colour: "--accent", width: 2.5, dots: 3 }, { pts: [[deg, 0.1], [deg, 1e9]], colour: "--line-strong", width: 1, dash: [3, 3] }] });
    if (upto < 9) { $("#of-err-cap").textContent = `Degree ${deg} of 9. ${deg ? `One more number to choose than degree ${deg - 1} (dashed): the fitting error ${m.efit < M[deg - 1].efit ? "falls" : "stays"}, the validation error ${m.eval < M[deg - 1].eval ? "falls" : "rises"}.` : "A flat line: the average petal length."}`; return; }
    $("#of-err-cap").textContent = `Error on the fitting flowers falls with every degree; on the validation flowers it is lowest at degree ${M.reduce((b, q, d) => (q.eval < M[b].eval ? d : b), 0)} and then explodes.`;
  }
  const press = () => $$("[data-deg]").forEach(o => o.setAttribute("aria-pressed", String(+o.dataset.deg === deg)));
  PLAY.bind($("#of-play"), { n: 10, ms: 1100, step: k => { deg = upto = k; press(); picture(); }, end: () => { upto = 9; picture(); } });
  $$("[data-deg]").forEach(b => b.addEventListener("click", () => { deg = +b.dataset.deg; upto = 9; $$("[data-deg]").forEach(o => o.setAttribute("aria-pressed", o === b)); picture(); }));
  $("#hand-ok").innerHTML = `${TB.tick}<span>Recomputed in your browser: degree 1 validation error ${M[1].eval.toFixed(12)}, test error ${M[1].etest.toFixed(12)}.</span>`;

  function tryIt() {
    const n = +$("#s-n").value, d = +$("#s-d").value, m = model(n, d);
    $("#v-n").textContent = n; $("#v-d").textContent = d;
    PL.plot($("#ot-plot"), { ...view, pts: pts(m), fns: [{ f: m.f, colour: "--accent", width: 2.5 }] });
    $("#ot-cap").textContent = `${n} fitting flowers, degree ${d}: error ${m.efit.toFixed(3)} on them, ${m.val.length ? big(m.eval) : "none"} on the other ${m.val.length} training flowers, ${big(m.etest)} on the ${O.test.length} test flowers.`;
  }
  ["n", "d"].forEach(k => $("#s-" + k).addEventListener("input", tryIt));
  const all = () => { picture(); tryIt(); };
  TB.onTheme(all); addEventListener("resize", all); all();
})();
