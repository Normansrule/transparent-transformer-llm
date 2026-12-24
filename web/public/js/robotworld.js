/* The robot world (window.RW): one way of drawing the grid lessons of Track F in the textbook's risograph inks.
   Walls are solid ink, floor is paper, mud is paper with wavy lines. The robot is a rounded square with an antenna
   and two eyes; the drone is a diamond with four rotors; a battery is a small cell with a cap. All of it is our own,
   drawn with canvas paths, so nothing is copied from any game.
     RW.grid(canvas, maze, { cell, shade: Map(key -> [0..1]), ring: Set(key), path: [[r, c]...], marks: Map(key -> text),
       heat: Map(key -> value), heatMax, arrows: Map(key -> "north"|...), quads: Map(key -> [n, e, s, w]), trail: [[r, c]...] })
     RW.robot(g, x, y, s, look) · RW.drone(g, x, y, s, spin, halo) · RW.battery(g, x, y, s) · RW.mix(a, b, t)
   Lessons 3 and 4 add a charger 'C' (a pad with a bolt) and pits 'P'. Heat colours good values green and bad ones pink.
   A key is r * 100 + c. */
(function (root) {
  "use strict";
  const css = k => getComputedStyle(document.documentElement).getPropertyValue(k).trim();
  const key = (r, c) => r * 100 + c;
  function size(cv, w, h) {
    const d = devicePixelRatio || 1;
    cv.width = Math.round(w * d); cv.height = Math.round(h * d); cv.style.width = w + "px"; cv.style.height = h + "px";
    const g = cv.getContext("2d"); g.setTransform(d, 0, 0, d, 0, 0); return g;
  }
  function fit(cv, maze, max = 34) {   // a cell size that fits the canvas's box
    const W = cv.parentElement ? cv.parentElement.clientWidth : 600;
    return Math.max(12, Math.min(max, Math.floor(W / maze[0].length)));
  }
  function rgb(c) {
    c = c.trim();
    if (c[0] === "#") { const h = c.length === 4 ? [...c.slice(1)].map(x => x + x).join("") : c.slice(1); return [0, 2, 4].map(i => parseInt(h.slice(i, i + 2), 16)); }
    const m = c.match(/[\d.]+/g); return m ? m.slice(0, 3).map(Number) : [0, 0, 0];
  }
  function mix(a, b, t) { const A = rgb(a), B = rgb(b); return `rgb(${A.map((x, i) => Math.round(x + (B[i] - x) * t)).join(",")})`; }
  function robot(g, x, y, s, look = [0, 1]) {   // centre x, y; size s
    const ink = css("--ink"), b = s * 0.36;
    g.save(); g.translate(x, y);
    g.fillStyle = ink; g.globalAlpha = 0.18; g.beginPath(); g.ellipse(s * 0.04, b + s * 0.07, b * 0.95, s * 0.07, 0, 0, 7); g.fill(); g.globalAlpha = 1;
    g.strokeStyle = ink; g.lineWidth = Math.max(1.2, s * 0.06);
    g.beginPath(); g.moveTo(0, -b); g.lineTo(0, -b - s * 0.16); g.stroke();
    g.fillStyle = css("--pos"); g.beginPath(); g.arc(0, -b - s * 0.18, s * 0.06, 0, 7); g.fill();
    g.fillStyle = css("--accent"); g.beginPath(); g.roundRect(-b, -b, 2 * b, 2 * b, s * 0.12); g.fill(); g.stroke();
    g.fillStyle = css("--on-accent");
    const ex = look[1] * s * 0.06, ey = look[0] * s * 0.06;
    for (const sx of [-1, 1]) { g.beginPath(); g.arc(sx * b * 0.42 + ex, -b * 0.15 + ey, s * 0.075, 0, 7); g.fill(); }
    g.fillRect(-b * 0.45, b * 0.42, b * 0.9, Math.max(1, s * 0.04));
    g.restore();
  }
  function drone(g, x, y, s, spin = 0, halo = 0) {
    const ink = css("--ink"), r = s * 0.3;
    g.save(); g.translate(x, y);
    if (halo > 0) {   // the cells the drone can reach next, as a soft glow
      const R = s * halo, grd = g.createRadialGradient(0, 0, s * 0.2, 0, 0, R), c = rgb(css("--neg"));
      grd.addColorStop(0, `rgba(${c},0.32)`); grd.addColorStop(1, `rgba(${c},0)`);
      g.fillStyle = grd; g.beginPath(); g.arc(0, 0, R, 0, 7); g.fill();
    }
    g.strokeStyle = ink; g.lineWidth = Math.max(1, s * 0.05);
    for (const [dx, dy] of [[-1, -1], [1, -1], [1, 1], [-1, 1]]) {
      g.beginPath(); g.moveTo(0, 0); g.lineTo(dx * r, dy * r); g.stroke();
      g.save(); g.translate(dx * r, dy * r); g.rotate(spin); g.beginPath(); g.ellipse(0, 0, s * 0.14, s * 0.04, 0, 0, 7); g.stroke(); g.restore();
    }
    g.fillStyle = css("--neg"); g.beginPath(); g.moveTo(0, -s * 0.2); g.lineTo(s * 0.2, 0); g.lineTo(0, s * 0.2); g.lineTo(-s * 0.2, 0); g.closePath(); g.fill(); g.stroke();
    g.restore();
  }
  function battery(g, x, y, s) {
    const w = s * 0.24, h = s * 0.4;
    g.save(); g.translate(x, y);
    g.fillStyle = css("--ok"); g.strokeStyle = css("--ink"); g.lineWidth = Math.max(1, s * 0.04);
    g.beginPath(); g.roundRect(-w / 2, -h / 2, w, h, s * 0.04); g.fill(); g.stroke();
    g.fillStyle = css("--ink"); g.fillRect(-w * 0.25, -h / 2 - s * 0.06, w * 0.5, s * 0.06);
    g.restore();
  }
  function charger(g, x, y, s) {
    g.save(); g.translate(x, y);
    const ok = css("--ok"), r = s * 0.36, grd = g.createRadialGradient(0, 0, 0, 0, 0, s * 0.62), c = rgb(ok);
    grd.addColorStop(0, `rgba(${c},0.45)`); grd.addColorStop(1, `rgba(${c},0)`);
    g.fillStyle = grd; g.fillRect(-s / 2, -s / 2, s, s);
    g.fillStyle = ok; g.strokeStyle = css("--ink"); g.lineWidth = Math.max(1, s * 0.04);
    g.beginPath(); g.roundRect(-r, -r, 2 * r, 2 * r, s * 0.1); g.fill(); g.stroke();
    g.fillStyle = css("--surface"); g.beginPath();
    g.moveTo(s * 0.05, -r * 0.8); g.lineTo(-r * 0.45, s * 0.04); g.lineTo(-s * 0.01, s * 0.04); g.lineTo(-s * 0.06, r * 0.8); g.lineTo(r * 0.45, -s * 0.05); g.lineTo(s * 0.02, -s * 0.05); g.closePath(); g.fill();
    g.restore();
  }
  function pit(g, x, y, s) {
    g.save(); g.translate(x, y);
    const grd = g.createRadialGradient(0, s * 0.05, s * 0.02, 0, 0, s * 0.4), lum = c => rgb(c).reduce((a, x) => a + x, 0), ink0 = css("--ink"), ink = lum(ink0) < lum(css("--surface")) ? ink0 : mix(css("--surface"), "#000000", 0.6);   // a hole is always dark
    grd.addColorStop(0, ink); grd.addColorStop(0.75, mix(ink, css("--pos"), 0.25)); grd.addColorStop(1, mix(css("--surface"), css("--pos"), 0.35));
    g.fillStyle = grd; g.beginPath(); g.ellipse(0, 0, s * 0.4, s * 0.34, 0, 0, 7); g.fill();
    g.strokeStyle = css("--pos"); g.lineWidth = Math.max(1, s * 0.05); g.stroke();
    g.restore();
  }
  function arrow(g, x, y, s, dir, col) {
    const a = { north: -Math.PI / 2, east: 0, south: Math.PI / 2, west: Math.PI }[dir];
    g.save(); g.translate(x, y); g.rotate(a); g.fillStyle = col;
    g.beginPath(); g.moveTo(s * 0.3, 0); g.lineTo(-s * 0.08, -s * 0.2); g.lineTo(0, 0); g.lineTo(-s * 0.08, s * 0.2); g.closePath(); g.fill();
    g.restore();
  }
  function grid(cv, maze, o = {}) {
    const s = o.cell || fit(cv, maze), R = maze.length, C = maze[0].length, g = size(cv, C * s, R * s);
    const paper = css("--surface"), ink = css("--ink"), line = css("--line"), mud = css("--line-strong");
    g.fillStyle = paper; g.fillRect(0, 0, C * s, R * s);
    for (let r = 0; r < R; r++) for (let c = 0; c < C; c++) {
      const x = c * s, y = r * s, ch = maze[r][c], k = key(r, c);
      if (ch === "#") { g.fillStyle = ink; g.fillRect(x, y, s, s); continue; }
      if (o.shade && o.shade.has(k)) { g.globalAlpha = 0.18 + 0.62 * o.shade.get(k); g.fillStyle = o.shadeColour || css("--pos"); g.fillRect(x + 1, y + 1, s - 2, s - 2); g.globalAlpha = 1; }
      const hot = (v) => { const m = o.heatMax || 10, t = Math.min(1, Math.abs(v) / m); return [mix(paper, v >= 0 ? css("--ok") : css("--pos"), 0.08 + 0.82 * t), t]; };
      if (o.heat && o.heat.has(k) && ch !== "C" && ch !== "P") { const [col] = hot(o.heat.get(k)); g.fillStyle = col; g.fillRect(x, y, s, s); }
      if (o.quads && o.quads.has(k) && ch !== "C" && ch !== "P") {
        const q = o.quads.get(k), cx = x + s / 2, cy = y + s / 2, P = [[x, y], [x + s, y], [x + s, y + s], [x, y + s]];
        let best = 0; for (let i = 1; i < 4; i++) if (q[i] > q[best]) best = i;
        for (let i = 0; i < 4; i++) {
          g.fillStyle = hot(q[i])[0]; g.beginPath(); g.moveTo(cx, cy); g.lineTo(...P[i]); g.lineTo(...P[(i + 1) % 4]); g.closePath(); g.fill();
          g.strokeStyle = paper; g.lineWidth = 0.8; g.stroke();
        }
        if (q.some(v => v !== 0)) { const e = [[0, -1], [1, 0], [0, 1], [-1, 0]][best]; g.fillStyle = ink; g.beginPath(); g.arc(cx + e[0] * s * 0.3, cy + e[1] * s * 0.3, Math.max(1.5, s * 0.06), 0, 7); g.fill(); }
      }
      if (ch === "~") {
        g.strokeStyle = mud; g.lineWidth = 1;
        for (let i = 1; i <= 2; i++) { g.beginPath(); for (let t = 0; t <= 1.0001; t += 0.125) { const px = x + 3 + t * (s - 6), py = y + (i * s) / 3 + Math.sin(t * Math.PI * 2) * s * 0.06; t ? g.lineTo(px, py) : g.moveTo(px, py); } g.stroke(); }
      }
      g.strokeStyle = line; g.lineWidth = 0.5; g.strokeRect(x + 0.25, y + 0.25, s - 0.5, s - 0.5);
      if (o.ring && o.ring.has(k)) { g.strokeStyle = css("--accent-ink"); g.lineWidth = 2; g.setLineDash([3, 2]); g.strokeRect(x + 2.5, y + 2.5, s - 5, s - 5); g.setLineDash([]); }
      if (o.arrows && o.arrows.has(k)) {   // with a number in the cell, a small arrow sits at the edge it points to
        const d = o.arrows.get(k), [dy, dx] = { north: [-1, 0], east: [0, 1], south: [1, 0], west: [0, -1] }[d], m = o.marks && o.marks.has(k);
        arrow(g, x + s / 2 + (m ? dx * s * 0.36 : 0), y + s / 2 + (m ? dy * s * 0.36 : 0), m ? s * 0.5 : s, d, o.heat && o.heat.has(k) && hot(o.heat.get(k))[1] > 0.6 ? paper : ink);
      }
      if (ch === "C") charger(g, x + s / 2, y + s / 2, s);
      if (ch === "P") pit(g, x + s / 2, y + s / 2, s);
      if (ch === "G" || ch === "b") battery(g, x + s / 2, y + s / 2, s);
    }
    const stroke = (pts, w) => { g.beginPath(); pts.forEach(([r, c], i) => (i ? g.lineTo(c * s + s / 2, r * s + s / 2) : g.moveTo(c * s + s / 2, r * s + s / 2))); g.lineWidth = w; g.stroke(); };
    if (o.path && o.path.length > 1) {   // a glowing path: a wide soft stroke under a sharp one
      g.lineCap = g.lineJoin = "round";
      g.save(); g.strokeStyle = css("--accent"); g.globalAlpha = 0.22; stroke(o.path, Math.max(6, s * 0.5)); g.restore();
      g.strokeStyle = css("--accent-ink"); stroke(o.path, Math.max(2, s * 0.12));
      const [er, ec] = o.path[o.path.length - 1]; g.fillStyle = css("--accent-ink"); g.beginPath(); g.arc(ec * s + s / 2, er * s + s / 2, Math.max(2, s * 0.1), 0, 7); g.fill();
    }
    if (o.trail && o.trail.length > 1) {   // the robot's last moves, fading out behind it
      g.lineCap = g.lineJoin = "round"; g.strokeStyle = css("--accent");
      for (let i = 1; i < o.trail.length; i++) { g.globalAlpha = 0.1 + 0.6 * (i / o.trail.length); stroke([o.trail[i - 1], o.trail[i]], Math.max(2, s * 0.14)); }
      g.globalAlpha = 1;
    }
    if (o.marks) for (let r = 0; r < R; r++) for (let c = 0; c < C; c++) {   // numbers last, so trails never cover them
      const x = c * s, y = r * s, k = key(r, c);
      const hot = v => { const m = o.heatMax || 10; return [null, Math.min(1, Math.abs(v) / m)]; };
      if (o.marks.has(k)) { g.fillStyle = o.heat && o.heat.has(k) && hot(o.heat.get(k))[1] > 0.6 ? paper : ink; g.font = `${Math.max(8, Math.floor(s * 0.34))}px ${css("--mono")}`; g.textAlign = "center"; g.textBaseline = "middle"; g.fillText(o.marks.get(k), x + s / 2, y + s / 2); }
    }
    return { g, s };
  }
  // a small line chart: series [{ ys, colour, width, alpha }], o { log, ymin, ymax, ref: { y, label }, xlabel, ylabel, upto }
  function chart(cv, series, o = {}) {
    const W = Math.max(240, cv.parentElement ? cv.parentElement.clientWidth : 600), H = o.height || 190, g = size(cv, W, H);
    const ink = css("--ink"), ink2 = css("--ink-2"), line = css("--line"), font = `11px ${css("--mono")}`;
    g.fillStyle = css("--surface"); g.fillRect(0, 0, W, H);
    const L = 46, R = o.right ?? 12, T = 12, B = 30, f = v => (o.log ? Math.log10(Math.max(v, 1e-12)) : v);
    const all = series.flatMap(x => x.ys).filter(Number.isFinite);
    let lo = o.ymin ?? Math.min(...all.map(f)), hi = o.ymax ?? Math.max(...all.map(f));
    if (o.ref) { lo = Math.min(lo, f(o.ref.y)); hi = Math.max(hi, f(o.ref.y)); }
    if (hi - lo < 1e-9) hi = lo + 1;
    if (o.log) { lo = Math.floor(lo); hi = Math.ceil(hi); }
    const ticks = o.log && hi - lo <= 8 ? hi - lo : 4;
    const n = Math.max(...series.map(x => x.n || x.ys.length)), X = i => L + (W - L - R) * (n > 1 ? i / (n - 1) : 0), Y = v => T + (H - T - B) * (1 - (f(v) - lo) / (hi - lo));
    g.strokeStyle = line; g.lineWidth = 1; g.font = font; g.fillStyle = ink2; g.textBaseline = "middle"; g.textAlign = "right";
    for (let k = 0; k <= ticks; k++) { const v = lo + (hi - lo) * k / ticks, y = T + (H - T - B) * (1 - k / ticks); g.beginPath(); g.moveTo(L, y); g.lineTo(W - R, y); g.stroke(); g.fillText(o.log ? "1e" + Math.round(v) : (Math.abs(v) >= 10 ? v.toFixed(0) : Math.abs(v * 10 - Math.round(v * 10)) < 1e-9 ? v.toFixed(1) : v.toFixed(2)), L - 6, y); }
    g.textAlign = "center"; g.textBaseline = "top"; g.fillText(o.xlabel || "", L + (W - L - R) / 2, H - B + 12);
    g.fillText("0", L, H - B + 2); g.fillText(String(o.xmax ?? n), W - R - 8, H - B + 2);
    if (o.ref) { const y = Y(o.ref.y); g.setLineDash([5, 4]); g.strokeStyle = ink; g.beginPath(); g.moveTo(L, y); g.lineTo(W - R, y); g.stroke(); g.setLineDash([]); g.fillStyle = ink; g.textAlign = "right"; g.textBaseline = "bottom"; g.fillText(o.ref.label, W - R, y - 3); }
    for (const x of series) {
      const m = Math.min(x.ys.length, o.upto ?? Infinity); if (m < 1) continue;
      g.strokeStyle = x.colour || css("--accent-ink"); g.globalAlpha = x.alpha ?? 1; g.lineWidth = x.width || 2; g.lineJoin = "round";
      g.beginPath(); for (let i = 0; i < m; i++) { const px = X(i), py = Y(x.ys[i]); i ? g.lineTo(px, py) : g.moveTo(px, py); } g.stroke(); g.globalAlpha = 1;
      if (x.label) { g.fillStyle = x.colour || css("--accent-ink"); g.font = `12px ${css("--mono")}`; g.textAlign = "left"; g.textBaseline = "middle"; g.fillText(x.label, Math.min(X(m - 1) + 6, W - R - g.measureText(x.label).width), Math.max(T + 6, Math.min(H - B - 6, Y(x.ys[m - 1]) + (x.dy || 0)))); }
    }
    return g;
  }
  root.RW = { grid, robot, drone, battery, charger, pit, arrow, chart, key, size, fit, css, mix };
})(window);
