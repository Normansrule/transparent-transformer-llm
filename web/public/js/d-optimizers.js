/* Track C, stage 5: optimizers. The picture draws the recorded seed-0 loss curves; the try angle re-trains all starts
   with js/optim.js (the trainer of tools/make_optimizers.py) and compares with Python's numbers. */
(function () {
  "use strict";
  const $ = s => document.querySelector(s), $$ = s => Array.from(document.querySelectorAll(s));
  const TB = window.TB, OPT = window.OPT, D = JSON.parse($("#opt-data").textContent);
  const css = k => getComputedStyle(document.documentElement).getPropertyValue(k).trim();
  const OPTS = ["gd", "momentum", "adam"], med = a => { if (!a.length) return null; const s = a.slice().sort((x, y) => x - y), k = s.length >> 1; return s.length % 2 ? s[k] : (s[k - 1] + s[k]) / 2; };
  const fmt = v => (v === null ? "none" : v % 1 ? v.toFixed(1) : String(v));
  function fit(cv, ratio) {
    const r = devicePixelRatio || 1, W = cv.clientWidth || cv.width, H = Math.round(W * ratio);
    cv.width = W * r; cv.height = H * r; cv.style.height = H + "px";
    const g = cv.getContext("2d"); g.setTransform(r, 0, 0, r, 0, 0); g.clearRect(0, 0, W, H); return { g, W, H };
  }

  // ------------------------------------------------------------ picture: recorded seed-0 curves
  let task = "add2";
  const style = { gd: { c: "--ink-2", dash: [], w: 1.5 }, momentum: { c: "--a-picture", dash: [7, 4], w: 2 }, adam: { c: "--accent", dash: [], w: 2.5 } };
  function drawLoss() {
    const T = D.tasks[task], { g, W, H } = fit($("#loss"), 0.36), pad = { l: 46, r: 12, t: 12, b: 24 };
    const all = OPTS.flatMap(o => T.curves[o]), lo = Math.floor(Math.log10(Math.max(1e-6, Math.min(...all)))), hi = Math.ceil(Math.log10(Math.max(...all)));
    const n = T.curves.gd.length - 1, X = i => pad.l + i / n * (W - pad.l - pad.r), Y = v => pad.t + (hi - Math.log10(Math.max(v, 1e-6))) / (hi - lo) * (H - pad.t - pad.b);
    g.font = `11.5px ${css("--mono")}`; g.lineWidth = 1;
    for (let e = lo; e <= hi; e++) { g.strokeStyle = css("--line"); g.beginPath(); g.moveTo(pad.l, Y(10 ** e)); g.lineTo(W - pad.r, Y(10 ** e)); g.stroke(); g.fillStyle = css("--ink-2"); g.fillText(e === 0 ? "1" : "1e" + e, 6, Y(10 ** e) + 4); }
    g.fillStyle = css("--ink-2"); g.textAlign = "right"; g.fillText(`${D.steps.toLocaleString("en")} steps`, W - pad.r, H - 6); g.textAlign = "left"; g.fillText("0", pad.l, H - 6);
    for (const o of OPTS) {
      const s = style[o], c = T.curves[o]; g.strokeStyle = css(s.c); g.lineWidth = s.w; g.setLineDash(s.dash); g.beginPath();
      c.forEach((v, i) => (i ? g.lineTo(X(i), Y(v)) : g.moveTo(X(i), Y(v)))); g.stroke(); g.setLineDash([]);
    }
    $("#loss-cap").textContent = "Start 0. " + OPTS.map(o => {
      const r = T.grid[o].find(x => x.lr === T.best[o]), s = r.per_seed[0];
      return `${D.names[o]} (${o === "gd" ? "solid grey" : o === "momentum" ? "dashed" : "thick pink"}), η = ${T.best[o]}: ${s === null ? "never solves it" : `solves it at step ${s}`}, final loss ${T.curves[o].at(-1).toExponential(1)}`;
    }).join(". ") + ".";
  }
  $$("[data-task]").forEach(b => b.addEventListener("click", () => {
    task = b.dataset.task; $$("[data-task]").forEach(x => x.setAttribute("aria-pressed", x === b));
    $$("[data-grid]").forEach(t => (t.hidden = t.dataset.grid !== task)); drawLoss();
  }));

  // ------------------------------------------------------------ by hand: recomputed here
  { const T = D.tasks.xor, w = []; OPT.run(T.inits[0], T.X, T.Y, { opt: "adam", lr: T.best.adam, steps: 2, trace: (t, P) => w.push(P[0][0][0][0]) });
    $("#hand-ok").innerHTML = `${TB.tick}<span>Recomputed in your browser: Adam's w₂ = ${w[2].toFixed(12)}.</span>`; }

  // ------------------------------------------------------------ try: train every start
  const sel = id => $("#" + id);
  function rates() {
    const T = D.tasks[sel("t-task").value], o = sel("t-opt").value;
    sel("t-lr").innerHTML = T.grid[o].map(r => `<option value="${r.lr}"${r.lr === T.best[o] ? " selected" : ""}>${r.lr}${r.lr === T.best[o] ? " (best)" : ""}</option>`).join("");
  }
  let job = 0;
  function train() {
    const k = sel("t-task").value, o = sel("t-opt").value, lr = +sel("t-lr").value, T = D.tasks[k], rec = T.grid[o].find(r => r.lr === lr), my = ++job, got = [];
    const btn = sel("t-run"); btn.disabled = true;
    const show = () => {
      const done = got.filter(v => v !== null), n = got.length;
      TB.bars(sel("t-bars"), got.map((v, i) => ({ label: `start ${i}`, v: v === null ? D.steps : v, text: v === null ? "stuck" : String(v) })), { max: D.steps });
      if (n < D.seeds) { sel("t-cap").textContent = `Training start ${n + 1} of ${D.seeds}…`; return; }
      const same = got.every((v, i) => v === rec.per_seed[i]);
      const say = (k, m) => `${k} of ${D.seeds} starts solved` + (k ? `, median ${fmt(m)} steps` : "");
      sel("t-cap").textContent = `Your browser: ${say(done.length, med(done))}. Python: ${say(rec.solved, rec.median)}.` +
        (same ? " Every start matches." : ` ${got.filter((v, i) => v !== rec.per_seed[i]).length} starts differ: at a learning rate this large, a difference in the last decimal place changes where a run ends up.`);
      btn.disabled = false;
    };
    const next = () => {
      if (my !== job) return;
      got.push(OPT.run(T.inits[got.length], T.X, T.Y, { opt: o, lr, steps: D.steps, stopAtSolve: true }).solved); show();
      if (got.length < D.seeds) setTimeout(next, 0);
    };
    show(); setTimeout(next, 0);
  }
  sel("t-task").addEventListener("change", rates); sel("t-opt").addEventListener("change", rates);
  sel("t-run").addEventListener("click", train);

  TB.onTheme(drawLoss); addEventListener("resize", drawLoss);
  rates(); drawLoss();
})();
