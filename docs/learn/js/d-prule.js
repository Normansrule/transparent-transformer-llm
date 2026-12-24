/* Track B, stage 2: the perceptron rule. The picture replays each mistake and the line it moves (Play the mistakes runs them all, the point ringed and the old line dashed); the try angle
   trains on the petal flowers with another learning rate or order. Everything is recomputed by js/classic.js. */
(function () {
  "use strict";
  const $ = s => document.querySelector(s), $$ = s => Array.from(document.querySelectorAll(s));
  const TB = window.TB, CL = window.CL, PL = window.PL, IRIS = JSON.parse($("#iris").textContent);
  const OR = [[0, 0], [0, 1], [1, 0], [1, 1]], keep = IRIS.filter(r => !r[5] && r[4] < 2);
  const DS = {
    or: { X: OR, y: [0, 1, 1, 1], xr: [-0.6, 1.6], yr: [-0.6, 1.6], xlab: "x₁", ylab: "x₂", name: "OR" },
    xor: { X: OR, y: [0, 1, 1, 0], xr: [-0.6, 1.6], yr: [-0.6, 1.6], xlab: "x₁", ylab: "x₂", name: "XOR", max: 12 },
    iris: { X: keep.map(r => [r[2], r[3]]), y: keep.map(r => r[4]), xr: [0.5, 5.5], yr: [-0.3, 2.2], xlab: "petal length (cm)", ylab: "petal width (cm)", name: "the petals" },
  };
  for (const d of Object.values(DS)) d.run = CL.perceptron(d.X, d.y);
  const num = v => (Math.abs(v) < 1e-9 ? "0" : String(+v.toFixed(3)));
  const line = (w, b) => w[1] !== 0 ? [{ f: x => -(w[0] * x + b) / w[1], colour: "--ink", width: 2.5 }] : [];
  // the line before this mistake (dashed) and the point being corrected (ringed), when replaying one mistake
  function draw(cv, d, w, b, was = null, ring = null) {
    const vert = w[1] === 0 && w[0] !== 0 ? [[-b / w[0], d.yr[0], -b / w[0], d.yr[1], "--ink"]] : [];
    const old = was && was.w[1] !== 0 ? [{ f: x => -(was.w[0] * x + was.b) / was.w[1], colour: "--ink-2", width: 1.5, dash: [5, 4] }] : [];
    const p = PL.plot(cv, { xr: d.xr, yr: d.yr, xlab: d.xlab, ylab: d.ylab, ratio: 0.58, pts: d.X.map((x, i) => [x[0], x[1], d.y[i], false]),
      shade: (x, y) => w[0] * x + w[1] * y + b >= 0, fns: [...old, ...line(w, b)], segs: vert });
    if (ring) { const g = p.g; g.save(); g.strokeStyle = PL.css("--neg"); g.lineWidth = 2.5; g.beginPath(); g.arc(p.X(ring[0]), p.Y(ring[1]), 12, 0, 7); g.stroke(); g.restore(); }
  }
  let ds = "or", k = 0;
  function picture() {
    const d = DS[ds], log = d.run.log, n = Math.min(log.length, d.max || Infinity), m = k ? log[k - 1] : null, w = m ? m.w : [0, 0], b = m ? m.b : 0;
    const prev = k > 1 ? log[k - 2] : { w: [0, 0], b: 0 };
    draw($("#pr-plot"), d, w, b, m ? prev : null, m ? d.X[m.i] : null);
    const done = k >= n;
    $("#pr-cap").textContent = (m ? `Mistake ${k}${d.max ? "" : ` of ${log.length}`}, pass ${m.epoch + 1}: the point (${d.X[m.i].map(num).join(", ")}) should be ${d.y[m.i]}, error ${m.e > 0 ? "+1" : "−1"}. Now w = (${w.map(num).join(", ")}), b = ${num(b)}.` : `Start: w = (0, 0), b = 0, so every point answers 1.`) +
      (done ? (d.run.epochs ? ` No more mistakes: ${d.name} is learned after ${d.run.epochs} passes.` : ` It never stops: ${log.length} mistakes in 100 passes.`) : "");
    $("#pr-next").disabled = done; $("#pr-end").disabled = done;
  }
  $$("[data-ds]").forEach(b => b.addEventListener("click", () => { ds = b.dataset.ds; k = 0; $$("[data-ds]").forEach(o => o.setAttribute("aria-pressed", o === b)); picture(); }));
  $("#pr-next").addEventListener("click", () => { k++; picture(); });
  $("#pr-end").addEventListener("click", () => { k = Math.min(DS[ds].run.log.length, DS[ds].max || Infinity); picture(); });
  $("#pr-reset").addEventListener("click", () => { k = 0; picture(); });
  const total = () => Math.min(DS[ds].run.log.length, DS[ds].max || Infinity);
  PLAY.bind($("#pr-play"), { get n() { return total() + 1; }, get ms() { return Math.max(140, Math.min(900, 9000 / total())); }, step: i => { k = i; picture(); }, end: () => { k = total(); picture(); } });

  const ir = DS.iris, nv = CL.novikoff(ir.X, ir.y, ir.run.w, ir.run.b);
  $("#hand-ok").innerHTML = `${TB.tick}<span>Recomputed in your browser: ${ir.run.log.length} mistakes on the petals, bound (R/γ)² = ${nv.bound.toFixed(6)}.</span>`;

  function rng(seed) { return () => { seed |= 0; seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }
  function train() {
    const eta = +$("#t-eta").value, s = +$("#t-ord").value, idx = ir.X.map((_, i) => i);
    if (s) { const r = rng(s); for (let i = idx.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [idx[i], idx[j]] = [idx[j], idx[i]]; } }
    const X = idx.map(i => ir.X[i]), y = idx.map(i => ir.y[i]), run = CL.perceptron(X, y, eta), g = CL.novikoff(X, y, run.w, run.b);
    draw($("#pt-plot"), ir, run.w, run.b);
    $("#t-cap").textContent = `η = ${eta}, ${s ? `shuffled with seed ${s}` : "in the listed order"}: ${run.log.length} mistakes in ${run.epochs} passes. w = (${run.w.map(num).join(", ")}), b = ${num(run.b)}; divided by η: (${run.w.map(v => num(v / eta)).join(", ")}), ${num(run.b / eta)}. Bound from this line: ${Math.round(g.bound).toLocaleString("en")}.`;
  }
  $("#t-run").addEventListener("click", train);
  const all = () => { picture(); train(); };
  TB.onTheme(all); addEventListener("resize", all); all();
})();
