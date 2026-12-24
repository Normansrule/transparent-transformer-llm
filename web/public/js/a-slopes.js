/* Track A, stage 3: slopes. The picture draws GELU with its tangent and the line through two nudged points; the try
   angle plots the error of nudged slopes against the nudge size. The hand angle's neuron is recomputed here from the
   lesson model (TB.forward, then block 1's MLP) and checked by nudging its weight. */
(function () {
  "use strict";
  const $ = s => document.querySelector(s);
  const TB = window.TB, E = window.Engine, PL = window.PL;
  const A = Math.sqrt(2 / Math.PI), gelu = x => 0.5 * x * (1 + Math.tanh(A * (x + 0.044715 * x ** 3)));
  const slope = x => { const t = Math.tanh(A * (x + 0.044715 * x ** 3)); return 0.5 * (1 + t) + 0.5 * x * (1 - t * t) * A * (1 + 3 * 0.044715 * x * x); };
  const f = (v, d = 4) => v.toFixed(d), SUP = { "-": "⁻", 0: "⁰", 1: "¹", 2: "²", 3: "³", 4: "⁴", 5: "⁵", 6: "⁶", 7: "⁷", 8: "⁸", 9: "⁹" };
  const sci = v => { const [m, e] = v.toExponential(1).split("e"); return `${m} × 10${String(+e).split("").map(c => SUP[c]).join("")}`; };

  function picture() {
    const x = +$("#s-x").value, h = +$("#s-h").value, s = slope(x), y = gelu(x), sec = (gelu(x + h) - gelu(x - h)) / (2 * h);
    $("#v-x").textContent = f(x, 2); $("#v-h").textContent = f(h, 2);
    PL.plot($("#gl"), { xr: [-3.5, 3.5], yr: [-1, 3.5], xlab: "x", ylab: "GELU(x)", ratio: 0.58,
      fns: [{ f: gelu, colour: "--ink", width: 2.5 }, { f: v => y + s * (v - x), colour: "--accent", width: 2 }, { f: v => y + sec * (v - x), colour: "--a-hand", width: 2, dash: [7, 5] }],
      polys: [{ pts: [[x - h, gelu(x - h)], [x + h, gelu(x + h)]], colour: "--a-hand", width: 0.01, dots: 4.5 }, { pts: [[x, y]], colour: "--accent", dots: 5 }] });
    $("#gl-cap").textContent = `At x = ${f(x, 2)}: GELU = ${f(y)}, exact slope ${f(s)}. Nudged by ±${f(h, 2)}: (${f(gelu(x + h))} − ${gelu(x - h) < 0 ? `(${f(gelu(x - h))})` : f(gelu(x - h))}) / ${f(2 * h, 2)} = ${f(sec)}, off by ${f(Math.abs(sec - s), 4)}.`;
  }

  function errors() {
    const x = +$("#e-x").value, lh = +$("#e-h").value, s = slope(x), fl = v => Math.max(1e-16, v);
    const one = h => Math.abs((gelu(x + h) - gelu(x)) / h - s), two = h => Math.abs((gelu(x + h) - gelu(x - h)) / (2 * h) - s);
    const grid = Array.from({ length: 221 }, (_, k) => -12 + k * 0.05);
    $("#v-ex").textContent = f(x, 2); $("#v-eh").textContent = sci(10 ** lh);
    const p = PL.plot($("#err"), { xr: [-12.5, -0.5], yr: [1e-16, 1], ylog: true, ystep: 2, xlab: "nudge h, as a power of 10", ratio: ($("#err").clientWidth || 720) < 520 ? 0.8 : 0.52,
      polys: [{ pts: grid.map(e => [e, fl(one(10 ** e))]), colour: "--a-hand", width: 2 }, { pts: grid.map(e => [e, fl(two(10 ** e))]), colour: "--accent", width: 2 }] });
    const g = p.g; g.strokeStyle = getComputedStyle(document.documentElement).getPropertyValue("--ink-2"); g.setLineDash([3, 3]); g.beginPath(); g.moveTo(p.X(lh), p.P.t); g.lineTo(p.X(lh), p.H - p.P.b); g.stroke(); g.setLineDash([]);
    const best1 = grid.reduce((a, e) => (one(10 ** e) < one(10 ** a) ? e : a)), best2 = grid.reduce((a, e) => (two(10 ** e) < two(10 ** a) ? e : a)), h = 10 ** lh;
    $("#err-cap").textContent = `At h = ${sci(10 ** lh)}: one way off by ${sci(one(h))}, both ways off by ${sci(two(h))}. Best one way near h = ${sci(10 ** best1)}, both ways near ${sci(10 ** best2)}; smaller nudges lose digits to rounding.`;
  }

  // the hand angle's neuron, from the browser's own forward pass
  (function hand() {
    const ids = E.encode(E.formatPrompt("What is the weather in Los Angeles?")), T = ids.length, D = E.config.d_model, FF = E.config.d_ff, W = E.weights("aligned");
    const xa = TB.forward(ids).streams[1].x.subarray((T - 1) * D, T * D), mu = xa.reduce((s, v) => s + v, 0) / D, va = xa.reduce((s, v) => s + (v - mu) ** 2, 0) / D;
    const xh = Array.from(xa, (v, k) => (v - mu) / Math.sqrt(va + 1e-5) * W["block0.ln2.g"][k] + W["block0.ln2.b"][k]), Up = W["block0.mlp.up.W"], bu = W["block0.mlp.up.b"];
    const pre = (j, i, wij) => xh.reduce((s, v, k) => s + v * (k === i ? wij : Up[k * FF + j]), 0) + bu[j];
    let j = 0; for (let c = 1; c < FF; c++) if (pre(c, -1) > pre(j, -1)) j = c;
    let i = 0; for (let k = 1; k < D; k++) if (Math.abs(xh[k]) > Math.abs(xh[i])) i = k;
    const w0 = Up[i * FF + j], H = 1e-4, an = slope(pre(j, -1)) * xh[i], nd = (gelu(pre(j, i, w0 + H)) - gelu(pre(j, i, w0 - H))) / (2 * H);
    $("#hand-ok").innerHTML = `${TB.tick}<span>Recomputed in your browser: neuron ${j + 1}, input ${i + 1}; chain rule ${an.toFixed(9)}, nudged ${nd.toFixed(9)}.</span>`;
  })();

  PLAY.bind($("#gl-play"), { n: 40, ms: 110, step: k => { $("#s-h").value = (1.5 * Math.pow(0.01 / 1.5, k / 39)).toFixed(2); picture(); } });
  $("#s-x").addEventListener("input", picture); $("#s-h").addEventListener("input", picture);
  $("#e-x").addEventListener("input", errors); $("#e-h").addEventListener("input", errors);
  const all = () => { picture(); errors(); };
  TB.onTheme(all); addEventListener("resize", all); all();
})();
