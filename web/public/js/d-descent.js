/* Track B, stage 3: gradient descent on the iris line's loss. Contours are the bowl's exact ellipses (the loss is
   quadratic); paths are real gradient-descent steps from js/classic.js. */
(function () {
  "use strict";
  const $ = s => document.querySelector(s), $$ = s => Array.from(document.querySelectorAll(s));
  const TB = window.TB, CL = window.CL, PL = window.PL, IRIS = JSON.parse($("#iris").textContent);
  const tr = IRIS.filter(r => !r[5]), y = tr.map(r => r[3]), x0 = tr.map(r => r[2]), xm = CL.mean(x0), f = (v, d = 4) => v.toFixed(d);
  const B = {};
  for (const [k, x] of [["raw", x0], ["centred", x0.map(v => v - xm)]]) {
    const { H, lam } = CL.bowl(x), t = CL.leastSquares(x, y);
    // eigenvector of the larger eigenvalue, for the ellipses
    const a = H[0][0], c = H[0][1], v1 = [c, lam[1] - a], n1 = Math.hypot(...v1), u1 = [v1[0] / n1, v1[1] / n1], u0 = [-u1[1], u1[0]];
    B[k] = { x, H, lam, t: [t.w, t.b], u: [u0, u1], best: 2 / (lam[0] + lam[1]), view: k === "raw" ? { xr: [-0.15, 0.75], yr: [-1, 0.4] } : { xr: [-0.15, 0.75], yr: [-0.2, 1.5] } };
  }
  function contours(k) {
    const b = B[k], out = [];
    for (const c of [0.002, 0.01, 0.03, 0.08, 0.2, 0.5, 1.2]) {
      const r0 = Math.sqrt(2 * c / b.lam[0]), r1 = Math.sqrt(2 * c / b.lam[1]), pts = [];
      for (let i = 0; i <= 120; i++) { const t = i / 120 * 2 * Math.PI, p = r0 * Math.cos(t), q = r1 * Math.sin(t); pts.push([b.t[0] + p * b.u[0][0] + q * b.u[1][0], b.t[1] + p * b.u[0][1] + q * b.u[1][1]]); }
      out.push({ pts, colour: "--line-strong", width: 1 });
    }
    return out;
  }
  function draw(cv, k, lr, keep = 200, upto = Infinity) {
    const b = B[k], run = CL.descend(b.x, y, lr, { target: b.t, keep }), path = run.path.slice(0, upto + 1);
    const here = upto < run.path.length - 1 ? [{ pts: [path[path.length - 1]], colour: "--neg", width: 0, dots: 6 }] : [];
    const polys = [...contours(k), { pts: path, colour: "--accent", width: 0.8, dots: 2.2 }, ...here, { pts: [[b.t[0] - 0.02, b.t[1]], [b.t[0] + 0.02, b.t[1]]], colour: "--ink", width: 2 }, { pts: [[b.t[0], b.t[1] - 0.03], [b.t[0], b.t[1] + 0.03]], colour: "--ink", width: 2 }];
    PL.plot(cv, { ...b.view, xlab: "slope w", ylab: "intercept b", ratio: 0.6, polys });
    return run;
  }
  let pk = "raw", cur = Infinity;
  function picture(upto = cur) {
    cur = upto;
    const b = B[pk], run = draw($("#bowl"), pk, b.best, 40, upto);
    if (upto < run.path.length - 1) {
      const [w, bb] = run.path[upto];
      $("#bowl-cap").textContent = `Step ${upto} of ${run.path.length - 1} shown: w = ${f(w)}, b = ${f(bb)}, loss ${f(CL.mse(w, bb, b.x, y), 5)}. The answer is at (${f(b.t[0])}, ${f(b.t[1])}), loss ${f(CL.mse(b.t[0], b.t[1], b.x, y), 5)}.`;
      return;
    }
    $("#bowl-cap").textContent = `${pk === "raw" ? "As measured" : "Centred"}: curvatures ${f(b.lam[0])} and ${f(b.lam[1])}, κ = ${f(b.lam[1] / b.lam[0], 1)}. At the best fixed rate ${f(b.best)} it reaches the answer (${f(b.t[0])}, ${f(b.t[1])}) in ${run.steps} steps.`;
  }
  $$("[data-in]").forEach(o => o.addEventListener("click", () => { pk = o.dataset.in; $$("[data-in]").forEach(z => z.setAttribute("aria-pressed", z === o)); picture(Infinity); }));
  PLAY.bind($("#bowl-play"), { n: 41, ms: 160, step: k => picture(k), end: () => picture(Infinity) });
  $("#hand-ok").innerHTML = `${TB.tick}<span>Recomputed in your browser: ${CL.descend(B.raw.x, y, B.raw.best, { target: B.raw.t }).steps} steps as measured, ${CL.descend(B.centred.x, y, B.centred.best, { target: B.centred.t }).steps} centred.</span>`;

  let tk = "raw";
  function tryIt() {
    const lr = +(10 ** +$("#s-lr").value).toPrecision(3), b = B[tk], run = draw($("#gd-bowl"), tk, lr), max = 2 / b.lam[1];
    $("#v-lr").textContent = lr;
    $("#gd-cap").textContent = run.diverged ? `η = ${lr} is above 2/λ = ${f(max)}: every step overshoots further, and the numbers blow up.` :
      run.steps ? `η = ${lr}: within a millionth of the answer after ${run.steps.toLocaleString("en")} steps${lr > b.best ? " (it zig-zags across the valley: above the best rate " + f(b.best) + ")" : ""}.` : `η = ${lr}: still not there after 100,000 steps.`;
  }
  $$("[data-tin]").forEach(o => o.addEventListener("click", () => { tk = o.dataset.tin; $$("[data-tin]").forEach(z => z.setAttribute("aria-pressed", z === o)); tryIt(); }));
  $("#s-lr").addEventListener("input", tryIt);
  const all = () => { picture(); tryIt(); };
  TB.onTheme(all); addEventListener("resize", all); all();
})();
