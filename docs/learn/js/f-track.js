/* Track F, lesson 5: tracking. A js/track.js run is drawn on the robot world: the belief as a glow, the cells at the
   sensor's distance outlined, the particle cloud moving, weighed and drawn again; then the reader plays the drone. */
(function () {
  "use strict";
  const $ = s => document.querySelector(s), $$ = s => Array.from(document.querySelectorAll(s));
  const X = JSON.parse($("#tk-data").textContent), T = window.TRACK, RW = window.RW, Y = X.yard, C = T.cells(Y), P = T.patrol(Y);
  const reduce = () => matchMedia("(prefers-reduced-motion: reduce)").matches;
  const cellName = k => { const [r, c] = T.rc(k); return `(${r}, ${c})`; };
  const pct = v => (v >= 0.995 ? "100" : v < 0.005 && v > 0 ? "under 1" : String(Math.round(v * 100))) + "%";

  // a soft glow per cell, brightest where the belief is highest; then dots for particles
  function glow(g, s, B, colour) {
    let m = 0; for (const v of B.values()) m = Math.max(m, v);
    if (!m) return;
    const c = RW.mix(colour, colour, 0).match(/\d+/g).join(",");
    for (const [k, v] of B) {
      if (v <= 0) continue;
      const [r, cc] = T.rc(k), x = cc * s + s / 2, y = r * s + s / 2, a = Math.sqrt(v / m);
      const grd = g.createRadialGradient(x, y, 0, x, y, s * 0.95);
      grd.addColorStop(0, `rgba(${c},${0.85 * a})`); grd.addColorStop(0.55, `rgba(${c},${0.35 * a})`); grd.addColorStop(1, `rgba(${c},0)`);
      g.fillStyle = grd; g.fillRect(x - s, y - s, 2 * s, 2 * s);
    }
  }
  function dots(g, s, ps, w) {   // particles: spread inside their cell on a small spiral, sized by weight when weighing
    const seen = new Map(), ink = RW.css("--ink"), hot = RW.css("--accent-ink");
    const n = ps.length, base = Math.max(1.3, Math.min(3.2, s * (n > 300 ? 0.045 : 0.07)));
    ps.forEach((k, i) => {
      const j = seen.get(k) || 0; seen.set(k, j + 1);
      const [r, c] = T.rc(k), a = j * 2.39996, d = Math.min(s * 0.38, Math.sqrt(j) * s * (n > 300 ? 0.045 : 0.09));
      const x = c * s + s / 2 + Math.cos(a) * d, y = r * s + s / 2 + Math.sin(a) * d;
      const wt = w ? w[i] / 0.4 : 1;
      g.globalAlpha = w && !w[i] ? 0.25 : 0.9; g.fillStyle = w && !w[i] ? ink : hot;
      g.beginPath(); g.arc(x, y, w ? Math.max(0.9, base * (0.5 + 1.1 * wt)) : base, 0, 7); g.fill();
    });
    g.globalAlpha = 1;
  }
  const ringAt = (robot, e) => new Set(C.filter(k => T.distance(k, robot) === e));
  function scene(cv, o) {
    const cell = Math.min(54, RW.fit(cv, Y, 54));
    const { g, s } = RW.grid(cv, Y, { cell, ring: o.ring, trail: o.trail });
    if (o.B) glow(g, s, o.B, RW.css("--accent"));
    if (o.ps) dots(g, s, o.ps, o.w);
    if (o.guess != null) { const [r, c] = T.rc(o.guess); g.strokeStyle = RW.css("--ink"); g.lineWidth = 2; g.beginPath(); g.arc(c * s + s / 2, r * s + s / 2, s * 0.42, 0, 7); g.stroke(); }
    if (o.drone != null) { const [r, c] = T.rc(o.drone); g.globalAlpha = o.ghost ? 0.85 : 1; RW.drone(g, c * s + s / 2, r * s + s / 2, s, o.spin || 0, o.halo || 0); g.globalAlpha = 1; }
    if (o.robot != null) { const [r, c] = T.rc(o.robot); const [r2, c2] = T.rc(P[(P.indexOf(o.robot) + 1) % P.length]); RW.robot(g, c * s + s / 2, r * s + s / 2, s, [Math.sign(c2 - c), Math.sign(r2 - r)]); }
    return { g, s };
  }

  // part 1: the hunt
  let seed = 1, mode = "exact", n = 200, run, F, S, PF, t = -1, phase = 1, timer = null;
  const fresh = () => { run = T.simulate(Y, X.steps, seed); F = T.forward(Y, run); S = T.sensorOnly(Y, run); PF = T.particles(Y, run, n, 100 + seed); t = -1; phase = 1; };
  const start = new Map(C.map(k => [k, 1 / C.length]));
  function draw() {
    const cv = $("#tk-cv"), show = $("#tk-show").checked, s0 = t >= 0 ? run[t] : null;
    let B = start, ps = null, w = null;
    if (t >= 0) {
      if (mode === "exact") B = F[t];
      else if (mode === "sensor") B = S[t];
      else { const st = PF[t]; if (phase === 0) { ps = st.moved; w = st.w; } else ps = st.after; B = T.counts(phase === 0 ? st.moved : st.after, C); }
    } else if (mode === "particles") { const f = T.filter(Y, n, 100 + seed); ps = f.ps; B = T.counts(ps, C); }
    const gss = t >= 0 && !(mode === "particles" && phase === 0) ? T.guess(B, C) : null;
    scene(cv, { B: mode === "particles" ? null : B, ps, w, ring: s0 ? ringAt(s0.robot, s0.reading) : null, guess: gss, drone: show && s0 ? s0.drone : null, robot: s0 ? s0.robot : P[0], spin: t * 0.9, halo: 0, trail: show && t > 0 ? run.slice(Math.max(0, t - 8), t + 1).map(x => T.rc(x.drone)) : null });
    let cap;
    if (!s0) cap = mode === "particles" ? `${n.toLocaleString("en")} particles, scattered at random: the robot knows nothing yet. Press Play the hunt.` : "Every cell starts equally likely. Press Play the hunt.";
    else {
      const head = `Step ${t + 1} of ${X.steps}: the robot at ${cellName(s0.robot)} reads ${s0.reading}.`;
      if (mode === "particles" && phase === 0) cap = `${head} Each particle moved one random step and is weighed by how well it fits: ${w.filter(v => v > 0).length} of ${n} fit at all.`;
      else {
        const off = T.distance(gss, s0.drone), mine = B.get(s0.drone);
        cap = `${head} Best guess ${cellName(gss)}, ${off === 0 ? "right on the drone" : off + (off === 1 ? " cell" : " cells") + " from the drone"}; the drone's own cell has ${pct(mine)}.` +
          (mode === "particles" ? ` The cloud covers ${new Set(ps).size} cells; gap to the exact belief ${T.gap(B, F[t], C).toFixed(2)}.` : "");
      }
    }
    $("#tk-cap").textContent = cap;
  }
  const play = $("#tk-play"), label = play.textContent;
  const halt = () => { clearTimeout(timer); timer = null; play.textContent = label; };
  function advance() {
    if (t >= X.steps - 1 && phase === 1) return false;
    if (mode === "particles") { if (phase === 1) { t++; phase = 0; } else phase = 1; } else { t++; phase = 1; }
    return true;
  }
  play.addEventListener("click", () => {
    if (timer) { halt(); return; }
    if (t >= X.steps - 1 && phase === 1) { t = -1; phase = 1; }
    if (reduce()) { t = X.steps - 1; phase = 1; draw(); return; }
    play.textContent = "Pause";
    const tick = () => { if (!advance()) { halt(); return; } draw(); timer = setTimeout(tick, mode === "particles" ? (phase === 0 ? 520 : 380) : 480); };
    tick();
  });
  $("#tk-step").addEventListener("click", () => { halt(); if (!advance()) { t = -1; phase = 1; } draw(); });
  $("#tk-new").addEventListener("click", () => { halt(); seed++; fresh(); draw(); });
  $("#tk-show").addEventListener("change", draw);
  const seg = (sel, set) => $(sel).addEventListener("click", ev => { const b = ev.target.closest("button[data-v]"); if (!b) return; $$(`${sel} button`).forEach(x => x.setAttribute("aria-pressed", String(x === b))); set(b.dataset.v); });
  seg("#tk-mode", v => { mode = v; if (phase === 0) phase = 1; draw(); });
  seg("#tk-n", v => { n = +v; PF = T.particles(Y, run, n, 100 + seed); if (phase === 0) phase = 1; draw(); });

  function chart() {
    const a = RW.css("--accent-ink"), b = RW.css("--ink-2");
    RW.chart($("#tk-chart"), [{ ys: X.byStep.sensor, colour: b, width: 2 }, { ys: X.byStep.exact, colour: a, width: 2.5 }], { xlabel: "step", ymin: 0, ymax: 8, height: 190, xmax: X.byStep.exact.length });
    $("#tk-key").innerHTML = `<li><i style="background:${a}"></i>exact belief</li><li><i style="background:${b}"></i>latest reading only</li>`;
  }

  // try it: you are the drone
  let me, tt, B, r, note = "", last = null;
  const home = T.key(4, 6);
  const reset = () => { me = home; tt = 0; B = new Map(start); r = T.rng(1 + Math.floor(Math.random() * 1e6)); note = "You are hiding in the middle of the yard. Make your first move."; last = null; drawTry(); };
  function drawTry() {
    const robot = P[tt % P.length];
    scene($("#ty-cv"), { B, ring: last ? ringAt(last.robot, last.reading) : null, guess: tt ? T.guess(B, C) : null, drone: me, robot, halo: 1.6, spin: tt * 0.9 });
    $("#ty-note").textContent = note;
  }
  function go(to) {
    if (!T.options(Y, me).includes(to)) return;
    me = to;
    const robot = P[tt % P.length], e = T.read(T.distance(me, robot), r());
    B = T.observe(T.predict(Y, B, C), C, robot, e); tt++;
    const gss = T.guess(B, C), off = T.distance(gss, me);
    note = `Step ${tt}: the robot at ${cellName(robot)} read ${e} (you were ${T.distance(me, robot)} away). Its best guess is ${off === 0 ? "your cell: found you" : off + (off === 1 ? " cell" : " cells") + " from you"}, and it gives your cell ${pct(B.get(me))}.`;
    last = { robot, reading: e }; drawTry();
  }
  const tc = $("#ty-cv");
  tc.addEventListener("keydown", ev => {
    const d = { ArrowUp: -100, ArrowDown: 100, ArrowLeft: -1, ArrowRight: 1, " ": 0 }[ev.key];
    if (d === undefined) return; ev.preventDefault(); go(me + d);
  });
  tc.addEventListener("click", ev => { const b = tc.getBoundingClientRect(), s = b.width / Y[0].length; go(T.key(Math.floor((ev.clientY - b.top) / s), Math.floor((ev.clientX - b.left) / s))); });
  $("#ty-reset").addEventListener("click", reset);

  const redraw = () => { draw(); chart(); drawTry(); };
  if (window.TB && TB.onTheme) TB.onTheme(redraw);
  addEventListener("resize", redraw);
  fresh(); reset(); draw(); chart();
})();
