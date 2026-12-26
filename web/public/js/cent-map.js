/* cent-map.js - the whole Centurion-100 as one map you can drag, zoom and fly through, plus the ring in the header.
   Every node of the design (CSPEC.nodes) is placed in the order the numbers flow; edges carry the residual stream,
   the tap drafts to their correction layers, the register bus, the loop arc and the verifier's rerun line. Values come
   from the twin's real trace of the text above the map (CX.trace), at the character you pick. */
(function () {
  "use strict";
  const X = window.CX, { C, S, $, f, esc, col, css } = X, doc = document;
  const GN = S.nodes(S.GIANT), TN = S.nodes(Object.assign({}, S.TWIN, { L: X.data.twinCfg.L })), L = 100;
  const tw = X.data.twinCfg, giantById = new Map(GN.nodes.map(n => [n.id, n])), twinById = new Map(TN.nodes.map(n => [n.id, n]));
  // ---------------------------------------------------------------------------------------- geometry (world units)
  const CW = 176, X0 = 470, colX = l => X0 + (l - 1) * CW, BOX = { w: 66, h: 36 };
  const nodes = [];                                                  // {id, kind, label, x, y, w, h, l, ...}
  const put = (n, x, y, w = BOX.w, h = BOX.h) => { const o = Object.assign({}, n, { x, y, w, h }); nodes.push(o); return o; };
  for (const n of GN.nodes) {
    if (n.id === "tok") put(n, 20, -18, 80, 36); else if (n.id === "emb") put(n, 150, -18, 90, 36); else if (n.id === "reg") put(n, 300, -120, 110, 36);
    else if (n.id === "final") put(n, colX(L) + CW + 30, -18, 110, 40); else if (n.id === "mtp") put(n, colX(L) + CW + 180, -18, 100, 40);
    else {
      const x = colX(n.l);
      if (n.kind === "correct") put(n, x - 6, -108, 70, 34); else if (n.kind === "pass") put(n, x - 6, -60, 70, 30);
      else if (n.id.startsWith("n1_")) put(n, x + 10, 52, 64, 28); else if (["sliding", "global", "linear"].includes(n.kind)) put(n, x + 6, 100, 72, 50);
      else if (n.kind === "gate") put(n, x + 10, 170, 64, 28); else if (n.id.startsWith("r1_")) put(n, x + 82, -12, 24, 24);
      else if (n.id.startsWith("n2_")) put(n, x + 100, 52, 64, 28); else if (n.kind === "router") put(n, x + 96, 100, 72, 34);
      else if (n.kind === "moe") put(n, x + 96, 150, 72, 64); else if (n.kind === "dense") put(n, x + 96, 100, 72, 80);
      else if (n.id.startsWith("r2_")) put(n, x + 168 - 12, -12, 24, 24);
      else if (n.kind === "tap") put(n, x + 100, -112, 74, 40); else if (n.kind === "halt") put(n, x + 100, -112, 74, 40); else if (n.kind === "verifier") put(n, x + 100, -112, 74, 40);
    }
  }
  const byId = new Map(nodes.map(n => [n.id, n])), flow = nodes.slice();          // flow order = CSPEC order
  const WORLD = { x0: -40, x1: colX(L) + CW + 320, y0: -230, y1: 340 };
  const LOOP = TN.loop, TAPS = TN.taps, VER = TN.ver;
  // ---------------------------------------------------------------------------------------- state
  const cv = $("cx-map"), mini = $("cx-mini"), panel = $("cx-node"), stage = $("cx-stage");
  let cam = { x: 0, y: 0, s: 0.5 }, sel = byId.get("a1"), pos = 0, text = X.data.question, tr = null, tr2 = null, showVals = true, pass2 = false, flying = null, W = 0, H = 0, g = null;
  const reduce = X.reduce;
  function size() { const r = devicePixelRatio || 1; W = cv.clientWidth; H = cv.clientHeight; cv.width = W * r; cv.height = H * r; g = cv.getContext("2d"); g.setTransform(r, 0, 0, r, 0, 0); }
  const toScreen = (x, y) => [(x - cam.x) * cam.s + W / 2, (y - cam.y) * cam.s + H / 2];
  const toWorld = (px, py) => [(px - W / 2) / cam.s + cam.x, (py - H / 2) / cam.s + cam.y];
  function fitAll() { cam.s = Math.min(W / (WORLD.x1 - WORLD.x0), H / (WORLD.y1 - WORLD.y0)) * 0.98; cam.x = (WORLD.x0 + WORLD.x1) / 2; cam.y = (WORLD.y0 + WORLD.y1) / 2; }
  function focus(n, s) { cam.x = n.x + n.w / 2; cam.y = 40; if (s) cam.s = s; }
  // ---------------------------------------------------------------------------------------- the twin's numbers
  function run() {
    text = $("cx-text").value || X.data.question; tr = X.trace(text, 1); tr2 = X.trace(text, 2);
    pos = Math.min(pos, tr.ids.length - 1); if (!tokBuilt || tokBuilt !== text) buildTok();
    draw(); showPanel(sel);
  }
  let tokBuilt = null;
  function buildTok() {
    const box = $("cx-tok"); box.innerHTML = ""; tokBuilt = text;
    Array.from(text.slice(-tw.T)).forEach((c, i) => { const b = doc.createElement("button"); b.type = "button"; b.textContent = X.showChar(c); b.setAttribute("aria-label", `character ${i + 1}: ${c === " " ? "space" : c}`); b.setAttribute("aria-pressed", String(i === pos)); b.onclick = () => { pos = i; box.querySelectorAll("button").forEach((x, k) => x.setAttribute("aria-pressed", String(k === i))); draw(); showPanel(sel); }; box.appendChild(b); });
  }
  const T = () => (pass2 ? tr2 : tr);
  function recOf(l, p) { const t = T(); return t.out.rec.filter(r => r.l === l && r.hout).filter(r => (p == null ? true : r.pass === p)).pop(); }
  const corrOf = l => T().out.rec.find(r => r.correct && r.l === l);
  const rowOf = (a, w, i) => Array.from(a.subarray(i * w, (i + 1) * w));
  function valuesOf(n) {                                             // {in, z, out, extra} for the selected character
    const t = T(), m = t.m, d = m.cfg.d, R = t.R, row = R + pos, out = {};
    if (!t || !n) return out;
    if (n.id === "tok") { out.extra = `id ${t.ids[pos]} = “${X.showChar(X.D.chars[t.ids[pos]])}”`; return out; }
    if (n.id === "emb") { out.out = rowOf(m.E.data, d, t.ids[pos]).map(v => v * Math.sqrt(d)); return out; }
    if (n.id === "reg") { out.out = Array.from(m.reg.data.subarray(0, d)); out.extra = `${m.cfg.R} rows; row 1 shown`; return out; }
    if (n.kind === "correct") { const c = corrOf(n.l); if (!c) return out; out.in = Array.from(c.draft.subarray(pos * (d + 1), pos * (d + 1) + d)); out.z = [c.draft[pos * (d + 1) + d]]; out.out = Array.from(c.added.subarray(pos * d, (pos + 1) * d)); out.gate = c.gate; return out; }
    if (n.kind === "pass") { const P = m.layers[n.l - 1].passE.data; out.out = Array.from(P.subarray(pass2 ? d : 0, pass2 ? 2 * d : d)); return out; }
    if (n.kind === "tap" || n.id === "final") {
      const k = n.kind === "tap" ? +n.id.slice(1) - 1 : -1, lg = k < 0 ? t.out.logits.data : t.out.taps[k].data, V = m.cfg.V;
      out.z = rowOf(lg, V, pos); const p = X.softmaxRow(lg, pos * V, V); out.top = X.topk(p, 5); if (k >= 0) out.conf = X.sig(t.out.conf[k].data[pos]); return out;
    }
    if (n.kind === "halt") { const h = t.out.halts; out.p = X.sig((h[pass2 ? 1 : 0] || h[0]).data[pos]); return out; }
    if (n.kind === "verifier") { out.p = X.sig(t.out.ver.data[pos]); return out; }
    if (n.id === "mtp") { out.extra = "the extra heads train the model to plan 2 and 3 characters ahead; at inference they can be dropped"; return out; }
    const r = recOf(n.l, pass2 && n.l >= LOOP[0] && n.l <= LOOP[1] ? 1 : 0); if (!r) return out;
    const Hq = m.cfg.Hq, dh = m.cfg.dh, Dq = Hq * dh, Dk = m.cfg.Hkv * dh;
    if (n.id.startsWith("n1_")) { out.in = rowOf(r.hin, d, row); out.out = rowOf(r.hn, d, row); }
    else if (["sliding", "global"].includes(n.kind)) {
      out.in = rowOf(r.hn, d, row); out.out = rowOf(r.y, Dq, row); const zw = r.z.length / (t.S); out.zproj = rowOf(r.z, zw, row);
      const S = t.S, sc = 1 / Math.sqrt(dh), grp = Hq / m.cfg.Hkv;
      out.scores = Array.from({ length: Hq }, (_, h) => Array.from({ length: S }, (_, j) => { if (r.att[(h * S + row) * S + j] === 0 && j !== row) return null; let s = 0; const kh = Math.floor(h / grp); for (let c = 0; c < dh; c++) s += r.q[row * Dq + h * dh + c] * r.k[j * Dk + kh * dh + c]; return s * sc; }));
      out.att = Array.from({ length: Hq }, (_, h) => Array.from({ length: S }, (_, j) => r.att[(h * S + row) * S + j]));
      out.z = out.scores[0].filter(v => v != null);
    } else if (n.kind === "linear") { out.in = rowOf(r.hn, d, row); const zw = r.z.length / t.S; out.z = rowOf(r.z, zw, row); out.out = rowOf(r.y, d, row); }
    else if (n.kind === "gate") { if (n.l && byId.get("a" + n.l).kind !== "linear") { const zw = r.z.length / t.S; out.z = rowOf(r.z, zw, row).slice(Dq + 2 * Dk, Dq + 2 * Dk + Dq); out.in = rowOf(r.y, Dq, row); out.out = r.gate ? rowOf(r.gate, Dq, row) : out.in; } else { const zw = r.z.length / t.S; out.z = rowOf(r.z, zw, row).slice(3 * d, 4 * d); out.out = rowOf(r.gate, d, row); } }
    else if (n.id.startsWith("r1_")) { out.in = rowOf(r.hin, d, row); out.out = rowOf(r.hmid, d, row); }
    else if (n.id.startsWith("n2_")) { out.in = rowOf(r.hmid, d, row); out.out = rowOf(r.hn2, d, row); }
    else if (n.kind === "router") { const E = r.route.E, k = r.route.topk; out.z = rowOf(r.routerZ, E, row); out.s = out.z.map(X.sig); out.sel = Array.from(r.route.sel.subarray(row * k, row * k + k)); out.gw = Array.from(r.route.gw.subarray(row * k, row * k + k)); out.bias = Array.from(m.layers[n.l - 1].bias); }
    else if (n.kind === "moe") { const E = r.route.E, k = r.route.topk; out.sel = Array.from(r.route.sel.subarray(row * k, row * k + k)); out.gw = Array.from(r.route.gw.subarray(row * k, row * k + k)); out.in = rowOf(r.hn2, d, row);
      out.out = rowOf(r.hout, d, row).map((v, j) => v - r.hmid[row * d + j]); out.ex = (r.experts || []).map(e => { const i = e.rows.indexOf(row); return i < 0 ? null : { e: e.e, z: Array.from(e.a.subarray(i * e.h, (i + 1) * e.h)) }; }).filter(Boolean); out.z = (out.ex[0] || { z: [] }).z; }
    else if (n.kind === "dense") { out.in = rowOf(r.hn2, d, row); out.z = rowOf(r.ffnZ, r.ffnZ.length / t.S, row); out.out = rowOf(r.hout, d, row).map((v, j) => v - r.hmid[row * d + j]); }
    else if (n.id.startsWith("r2_")) { out.in = rowOf(r.hmid, d, row); out.out = rowOf(r.hout, d, row); }
    return out;
  }
  // ---------------------------------------------------------------------------------------- drawing
  const rr = (x, y, w, h, r) => { g.beginPath(); g.moveTo(x + r, y); g.arcTo(x + w, y, x + w, y + h, r); g.arcTo(x + w, y + h, x, y + h, r); g.arcTo(x, y + h, x, y, r); g.arcTo(x, y, x + w, y, r); g.closePath(); };
  function curve(a, b, c, d2, dash, colr, w) { g.beginPath(); g.moveTo(...toScreen(a[0], a[1])); g.bezierCurveTo(...toScreen(b[0], b[1]), ...toScreen(c[0], c[1]), ...toScreen(d2[0], d2[1])); g.setLineDash(dash || []); g.strokeStyle = colr; g.lineWidth = w || 1.5; g.stroke(); g.setLineDash([]); }
  function line(x1, y1, x2, y2, colr, w, dash) { g.beginPath(); g.moveTo(...toScreen(x1, y1)); g.lineTo(...toScreen(x2, y2)); g.strokeStyle = colr; g.lineWidth = w || 1.5; g.setLineDash(dash || []); g.stroke(); g.setLineDash([]); }
  const mid = n => [n.x + n.w / 2, n.y + n.h / 2];
  let pulse = null;                                                 // world x of the fly-through pulse
  function draw() {
    if (!g) return; g.clearRect(0, 0, W, H);
    const s = cam.s, ink = css("--ink"), ink2 = css("--ink-2"), lineC = css("--line"), strong = css("--line-strong"), acc = css("--accent");
    const [vx0] = toWorld(0, 0), [vx1] = toWorld(W, 0), vis = (x, w) => x + w >= vx0 - 40 && x <= vx1 + 40;
    // stage bands
    for (let k = 0; k < 4; k++) { const a = colX(k * 25 + 1) - 14, b = colX(k * 25 + 25) + CW - 14, [sx] = toScreen(a, 0), [ex] = toScreen(b, 0), [, sy] = toScreen(0, -200), [, ey] = toScreen(0, 300);
      g.fillStyle = X.mix(css("--surface"), [css("--k-sliding"), css("--k-linear"), css("--k-moe"), css("--k-global")][k], 0.07); g.fillRect(sx, sy, ex - sx, ey - sy);
      g.fillStyle = ink2; g.font = `700 ${Math.max(11, Math.min(26, 26 * s))}px ${css("--sans")}`; g.fillText(`Stage ${"ABCD"[k]} · ${C.STAGES[k]} · L${k * 25 + 1}–L${k * 25 + 25}`, Math.max(sx + 8, 8), sy + Math.max(16, 30 * s)); }
    // the residual stream and the register bus
    line(byId.get("tok").x + 80, 0, WORLD.x1 - 60, 0, acc, Math.max(2, 5 * s));
    const reg = byId.get("reg"); line(reg.x + reg.w, -102, colX(L) + 50, -102 + 0, X.mix(css("--surface"), css("--k-correct"), 0.55), Math.max(1, 1.5 * s), [4, 4]);
    // edges inside each visible layer
    for (let l = 1; l <= L; l++) {
      const x = colX(l); if (!vis(x - 20, CW + 40)) continue;
      const a = byId.get("a" + l), n1 = byId.get("n1_" + l), gt = byId.get("g" + l), r1 = byId.get("r1_" + l), n2 = byId.get("n2_" + l), fN = byId.get("f" + l), rt = byId.get("rt" + l), r2 = byId.get("r2_" + l);
      const ec = X.mix(css("--surface"), strong, 0.85), w = Math.max(1, 1.6 * s);
      curve([x + 4, 0], [x + 4, 30], [n1.x + 10, n1.y - 20], [n1.x + 10, n1.y], null, ec, w);
      line(n1.x + n1.w / 2, n1.y + n1.h, a.x + a.w / 2, a.y, ec, w); line(a.x + a.w / 2, a.y + a.h, gt.x + gt.w / 2, gt.y, ec, w);
      curve([gt.x + gt.w, gt.y + gt.h / 2], [r1.x + 12, gt.y + 10], [r1.x + 12, 40], [r1.x + 12, r1.y + 24], null, ec, w);
      if (a.kind !== "linear") line(a.x + a.w / 2, -102, a.x + a.w / 2, a.y, X.mix(css("--surface"), css("--k-correct"), 0.35), Math.max(.6, s), [3, 4]);
      curve([r1.x + 24, 0], [r1.x + 30, 30], [n2.x + 6, n2.y - 20], [n2.x + 10, n2.y], null, ec, w);
      if (rt) { line(n2.x + n2.w / 2, n2.y + n2.h, rt.x + rt.w / 2, rt.y, ec, w); line(rt.x + rt.w / 2, rt.y + rt.h, fN.x + fN.w / 2, fN.y, ec, w); }
      else line(n2.x + n2.w / 2, n2.y + n2.h, fN.x + fN.w / 2, fN.y, ec, w);
      curve([fN.x + fN.w, fN.y + fN.h / 2], [r2.x + 12, fN.y + 10], [r2.x + 12, 40], [r2.x + 12, r2.y + 24], null, ec, w);
    }
    // taps -> corrections, the loop arc, the verifier's rerun line
    TAPS.forEach((tl, k) => { const t = byId.get("t" + (k + 1)), c = byId.get("c" + (tl + 1)), r2 = byId.get("r2_" + tl);
      line(r2.x + 12, -12, t.x + t.w / 2, t.y + t.h, css("--k-tap"), Math.max(1.2, 2 * s));
      curve([t.x + t.w, t.y + 14], [t.x + t.w + 50, t.y - 50], [c.x - 40, c.y - 50], [c.x + 10, c.y], null, css("--k-tap"), Math.max(1.4, 2.4 * s));
      line(c.x + c.w / 2, c.y + c.h, c.x + c.w / 2, 0, css("--k-correct"), Math.max(1.2, 2 * s)); });
    { const a = colX(LOOP[1]) + CW - 6, b = colX(LOOP[0]) - 2, y = 345; g.lineWidth = Math.max(1.5, 3 * s);
      curve([a, 0], [a + 60, y], [b - 60, y], [b, 0], null, css("--k-loop"), Math.max(1.6, 3 * s));
      const [lx, ly] = toScreen((a + b) / 2, y - 18); g.fillStyle = css("--k-loop"); g.font = `600 ${Math.max(10, 16 * s)}px ${css("--sans")}`; g.textAlign = "center"; g.fillText(`⟳ loop block L${LOOP[0]}–L${LOOP[1]}: a second pass when the halting head or the verifier asks`, lx, ly); g.textAlign = "left";
      const v = byId.get("ver"), h = byId.get("halt"); curve([v.x, v.y + 20], [v.x - 300, v.y - 120], [h.x + h.w + 300, h.y - 120], [h.x + h.w, h.y + 20], [6, 5], css("--k-verifier"), Math.max(1.2, 2 * s));
      const pe = byId.get("pass"); line(pe.x + pe.w / 2, pe.y + pe.h, pe.x + pe.w / 2, 0, css("--k-loop"), Math.max(1, 1.6 * s)); }
    // input edges and the output end
    { const t = byId.get("tok"), e = byId.get("emb"), fl = byId.get("final"), mt = byId.get("mtp"); line(t.x + t.w, 0, e.x, 0, acc, 2); line(reg.x + reg.w / 2, reg.y + reg.h, reg.x + reg.w / 2, 0, css("--k-correct"), 2); line(fl.x + fl.w, 0, mt.x, 0, css("--k-dense"), 1.5, [5, 4]); }
    // nodes
    const vals = showVals && tr && s > 0.33;
    g.textBaseline = "middle";
    for (const n of nodes) {
      if (!vis(n.x, n.w)) continue;
      const [sx, sy] = toScreen(n.x, n.y), w = n.w * s, h = n.h * s, kc = col(n.kind === "router" || n.kind === "moe" ? "moe" : n.kind), isSel = n === sel;
      if (s < 0.16 && n.kind !== "sliding" && n.kind !== "global" && n.kind !== "linear" && n.kind !== "tap") continue;
      if (n.id.startsWith("r1_") || n.id.startsWith("r2_")) { g.beginPath(); g.arc(sx + w / 2, sy + h / 2, Math.max(3, w / 2), 0, 7); g.fillStyle = css("--surface"); g.fill(); g.strokeStyle = acc; g.lineWidth = isSel ? 3 : 1.5; g.stroke(); if (s > 0.35) { g.fillStyle = acc; g.font = `700 ${14 * s}px ${css("--sans")}`; g.textAlign = "center"; g.fillText("+", sx + w / 2, sy + h / 2); g.textAlign = "left"; } continue; }
      rr(sx, sy, w, h, Math.max(2, 7 * s)); g.fillStyle = X.mix(css("--surface"), kc, n.kind === "norm" ? 0.12 : 0.22); g.fill();
      g.strokeStyle = isSel ? acc : kc; g.lineWidth = isSel ? 3 : Math.max(1, 1.5 * s); g.stroke();
      if (pulse != null && Math.abs(n.x + n.w / 2 - pulse) < CW * 0.6) { g.save(); g.shadowColor = kc; g.shadowBlur = 24; g.stroke(); g.restore(); }
      if (n.kind === "moe" && s > 0.25) {                                // 8 routed experts + the shared one, lit by the router's weights
        const v = vals ? valuesOf(n) : null, E = tw.E;
        for (let e = 0; e <= E; e++) { const cx = sx + (4 + (e % 5) * 13) * s, cy = sy + (24 + Math.floor(e / 5) * 18) * s, k = v && v.sel ? v.sel.indexOf(e) : -1;
          g.fillStyle = e === E ? X.mix(css("--surface"), kc, 0.8) : k >= 0 ? X.mix(css("--surface"), kc, 0.35 + 0.65 * v.gw[k]) : X.mix(css("--surface"), lineC, 0.9); g.fillRect(cx, cy, 11 * s, 14 * s); }
      }
      if (s > 0.42) {
        g.fillStyle = ink; g.font = `600 ${Math.min(13, 11 * s)}px ${css("--sans")}`; const lbl = { moe: `${S.GIANT.E}+1 experts`, router: "Router", sliding: "Sliding attn", global: "Global attn", linear: "DeltaNet", gate: "Gate σ", dense: "SwiGLU", norm: "RMSNorm" }[n.kind] || n.label;
        g.fillText(lbl.length > 18 ? lbl.slice(0, 17) + "…" : lbl, sx + 5 * s, sy + (n.kind === "moe" ? 11 : n.h / 2 - (vals ? 6 : 0)) * s);
      } else if (s > 0.16 && ["sliding", "global", "linear"].includes(n.kind)) { g.fillStyle = ink; g.font = `600 ${Math.max(8, 20 * s)}px ${css("--sans")}`; g.fillText(n.l, sx + 3, sy + h / 2); }
      if (vals && n.kind !== "moe" && s > 0.42) {                        // a strip of the node's output (or z) numbers
        const v = valuesOf(n), arr = v.out || v.z; if (arr && arr.length) { const k = Math.min(arr.length, 16), sc = Math.max(1e-9, ...arr.slice(0, k).map(Math.abs)), cw = (n.w - 10) / k;
          for (let j = 0; j < k; j++) { g.fillStyle = X.heat(arr[j], sc); g.fillRect(sx + (5 + j * cw) * s, sy + (n.h - 12) * s, Math.max(1, cw * s - 0.5), 8 * s); } }
        if (v.top && s > 0.5) { g.fillStyle = ink2; g.font = `${Math.min(12, 10 * s)}px ${css("--mono")}`; g.fillText(`“${X.showChar(X.D.chars[v.top[0][1]])}” ${(100 * v.top[0][0]).toFixed(0)}%`, sx + 5 * s, sy + (n.h + 9) * s); }
        if (v.p != null && s > 0.5) { g.fillStyle = ink2; g.font = `${Math.min(12, 10 * s)}px ${css("--mono")}`; g.fillText(`p = ${v.p.toFixed(2)}`, sx + 5 * s, sy + (n.h + 9) * s); }
      }
      if (s > 1.1 && n.fn) { g.fillStyle = ink2; g.font = `${Math.min(11, 8 * s)}px ${css("--mono")}`; const fn = n.fn.length > 40 ? n.fn.slice(0, 39) + "…" : n.fn; g.fillText(fn, sx, sy - 7 * s); }
    }
    if (pulse != null) { const [px, py] = toScreen(pulse, 0); g.beginPath(); g.arc(px, py, 7, 0, 7); g.fillStyle = acc; g.shadowColor = acc; g.shadowBlur = 20; g.fill(); g.shadowBlur = 0; }
    g.textBaseline = "alphabetic";
    drawMini();
  }
  function drawMini() {
    const r = devicePixelRatio || 1, w = mini.clientWidth, h = mini.clientHeight; mini.width = w * r; mini.height = h * r; const m = mini.getContext("2d"); m.setTransform(r, 0, 0, r, 0, 0); m.clearRect(0, 0, w, h);
    const sx = w / (WORLD.x1 - WORLD.x0), sy = h / (WORLD.y1 - WORLD.y0), mx = x => (x - WORLD.x0) * sx, my = y => (y - WORLD.y0) * sy;
    for (let l = 1; l <= L; l++) { const a = byId.get("a" + l); m.fillStyle = col(a.kind); m.fillRect(mx(a.x), my(-40), Math.max(1, a.w * sx), h * 0.5); }
    m.strokeStyle = css("--accent"); m.lineWidth = 1.5; const [a0, b0] = toWorld(0, 0), [a1, b1] = toWorld(W, H); m.strokeRect(mx(a0), my(b0), (a1 - a0) * sx, (b1 - b0) * sy);
  }
  // ---------------------------------------------------------------------------------------- the panel
  const kindName = { sliding: "sliding-window attention", global: "global attention", linear: "Gated DeltaNet (linear)", moe: "mixture of experts", dense: "dense SwiGLU", router: "router", norm: "RMSNorm", gate: "output gate", add: "residual addition", tap: "tap (middle output)", correct: "correction layer", verifier: "verifier tap", halt: "halting head", pass: "pass embedding", embed: "embedding", input: "tokens", registers: "memory registers", head: "output head", mtp: "multi-token prediction" };
  function bars(vs, labels, hi) { return `<div class="bars">${vs.map((v, i) => `<div class="bar"><span>${labels[i]}</span><span class="tr"><i style="width:${Math.max(0, Math.min(100, 100 * v / (hi || 1)))}%"></i></span><span>${f(v, 3)}</span></div>`).join("")}</div>`; }
  function showPanel(n) {
    if (!n) return; sel = n;
    const gN = giantById.get(n.id), tN = twinById.get(n.id), v = tr ? valuesOf(n) : {}, ch = tr ? X.showChar(text.slice(-tw.T)[pos]) : "";
    const st = n.l && n.l <= L ? ` · layer ${n.l} · stage ${"ABCD"[Math.min(3, Math.floor((n.l - 1) / 25))]}` : "";
    let h = `<h3>${esc(n.label)}</h3><p class="kind-of">${esc(kindName[n.kind] || n.kind)}${st}</p><div class="fn">${esc(n.fn || "")}</div>`;
    h += `<dl><dt>Full design</dt><dd>${esc(gN.shape)}</dd><dt>weights</dt><dd>${S.fmt(gN.params)}${gN.active ? " (" + S.fmt(gN.active) + " used per token)" : ""}</dd><dt>Twin</dt><dd>${esc(tN.shape)}</dd><dt>weights</dt><dd>${(tN.params || 0).toLocaleString("en")}</dd></dl>`;
    if (tr) {
      h += `<p class="note">The twin's numbers at “${esc(ch)}” (character ${pos + 1})${pass2 && n.l >= LOOP[0] && n.l <= LOOP[1] ? ", second loop pass" : ""}:</p>`;
      const sw = (name, a) => a && a.length ? `<div class="strip-l"><span>${name} (${a.length})</span><span>${f(Math.min(...a))} … ${f(Math.max(...a))}</span></div>${X.strip(a)}` : "";
      h += sw("in", v.in) + sw("z", v.zproj || v.z) + sw("out", v.out);
      if (v.att) h += `<p class="note">Attention of this character, head by head (registers first):</p><canvas class="pane-canvas" id="np-att" role="img" aria-label="Attention weights of the picked character for each head"></canvas><p class="note">z = q·k/√d_h of head 1: ${v.scores[0].map((x, j) => x == null ? null : `${j < X.data.twinCfg.R ? "r" + (j + 1) : X.showChar(text.slice(-tw.T)[j - X.data.twinCfg.R])} ${f(x, 2)}`).filter(Boolean).slice(-8).join(", ")}</p>`;
      if (v.s) h += `<p class="note">Router scores σ(z), chosen: ${v.sel.map((e, i) => `expert ${e + 1} (weight ${f(v.gw[i], 3)})`).join(", ")}</p>` + bars(v.s, v.s.map((_, e) => (v.sel.includes(e) ? "▶ " : "") + "e" + (e + 1)), 1);
      if (v.ex) h += v.ex.map(e => `<div class="strip-l"><span>${e.e < 0 ? "shared expert" : "expert " + (e.e + 1)}: z = x W₁</span><span>${f(Math.min(...e.z))} … ${f(Math.max(...e.z))}</span></div>${X.strip(e.z)}`).join("");
      if (v.top) h += `<p class="note">Next character${v.conf != null ? `, confidence c = ${f(v.conf, 3)}` : ""}:</p>` + bars(v.top.map(x => x[0]), v.top.map(x => "“" + X.showChar(X.D.chars[x[1]]) + "”"), 1);
      if (v.p != null) h += `<p class="note">${n.kind === "verifier" ? "Risk that the final guess is wrong" : "Chance that stopping after this pass is right"}: <b>${f(v.p, 3)}</b></p>`;
      if (v.gate != null) h += `<p class="note">Gate σ(γ) = ${f(v.gate, 4)}; the draft's confidence c = ${f(v.z[0], 3)}.</p>`;
      if (v.extra) h += `<p class="note">${esc(v.extra)}</p>`;
    }
    panel.innerHTML = h;
    const ac = panel.querySelector("#np-att");
    if (ac && v.att) X.heatmap(ac, v.att.map(r => r.map(x => x || 0)), { lw: 30, rowLabel: r => "h" + (r + 1), maxCell: 14, scale: 1 });
    listSel();
  }
  // ---------------------------------------------------------------------------------------- interaction
  let drag = null, pinch = null;
  cv.addEventListener("pointerdown", e => { cv.setPointerCapture(e.pointerId); drag = { x: e.clientX, y: e.clientY, cx: cam.x, cy: cam.y, moved: false, id: e.pointerId }; cv.classList.add("drag"); stopFly(); });
  cv.addEventListener("pointermove", e => { if (!drag || e.pointerId !== drag.id) return; const dx = e.clientX - drag.x, dy = e.clientY - drag.y; if (Math.abs(dx) + Math.abs(dy) > 3) drag.moved = true; cam.x = drag.cx - dx / cam.s; cam.y = drag.cy - dy / cam.s; clampCam(); draw(); });
  cv.addEventListener("pointerup", e => { cv.classList.remove("drag"); if (drag && !drag.moved) { const r = cv.getBoundingClientRect(), [wx, wy] = toWorld(e.clientX - r.left, e.clientY - r.top); const hit = nodes.find(n => wx >= n.x - 4 && wx <= n.x + n.w + 4 && wy >= n.y - 4 && wy <= n.y + n.h + 4); if (hit) { showPanel(hit); draw(); } } drag = null; });
  cv.addEventListener("wheel", e => { e.preventDefault(); const r = cv.getBoundingClientRect(), px = e.clientX - r.left, py = e.clientY - r.top, [wx, wy] = toWorld(px, py); zoomAt(Math.exp(-e.deltaY * 0.0015), wx, wy, px, py); }, { passive: false });
  cv.addEventListener("touchstart", e => { if (e.touches.length === 2) { drag = null; const [a, b] = e.touches; pinch = { d: Math.hypot(a.clientX - b.clientX, a.clientY - b.clientY), s: cam.s }; } }, { passive: true });
  cv.addEventListener("touchmove", e => { if (pinch && e.touches.length === 2) { const [a, b] = e.touches; cam.s = Math.max(0.05, Math.min(4, pinch.s * Math.hypot(a.clientX - b.clientX, a.clientY - b.clientY) / pinch.d)); draw(); } }, { passive: true });
  cv.addEventListener("touchend", () => (pinch = null));
  function zoomAt(k, wx, wy, px, py) { cam.s = Math.max(0.05, Math.min(4, cam.s * k)); cam.x = wx - (px - W / 2) / cam.s; cam.y = wy - (py - H / 2) / cam.s; clampCam(); draw(); }
  function clampCam() { cam.x = Math.max(WORLD.x0, Math.min(WORLD.x1, cam.x)); cam.y = Math.max(WORLD.y0, Math.min(WORLD.y1, cam.y)); }
  cv.addEventListener("keydown", e => {
    const i = flow.indexOf(sel); let n = null;
    if (e.key === "ArrowRight") n = flow[Math.min(flow.length - 1, i + 1)]; else if (e.key === "ArrowLeft") n = flow[Math.max(0, i - 1)];
    else if (e.key === "ArrowDown" || e.key === "ArrowUp") { const same = flow.filter(x => x.l === sel.l).sort((a, b) => a.y - b.y), k = same.indexOf(sel); n = same[Math.max(0, Math.min(same.length - 1, k + (e.key === "ArrowDown" ? 1 : -1)))]; }
    else if (e.key === "+" || e.key === "=") { zoomAt(1.25, cam.x, cam.y, W / 2, H / 2); e.preventDefault(); return; } else if (e.key === "-") { zoomAt(0.8, cam.x, cam.y, W / 2, H / 2); e.preventDefault(); return; }
    else if (e.key === "0") { fitAll(); draw(); return; } else if (e.key === "Enter") { showPanel(sel); return; } else return;
    e.preventDefault(); if (n) { sel = n; if (cam.s < 0.5) cam.s = 0.8; cam.x = n.x + n.w / 2; clampCam(); showPanel(n); draw(); }
  });
  $("mp-in").onclick = () => zoomAt(1.3, cam.x, cam.y, W / 2, H / 2);
  $("mp-out").onclick = () => zoomAt(1 / 1.3, cam.x, cam.y, W / 2, H / 2);
  $("mp-fit").onclick = () => { stopFly(); fitAll(); draw(); };
  $("mp-vals").onclick = e => { showVals = !showVals; e.currentTarget.setAttribute("aria-pressed", String(showVals)); draw(); };
  $("mp-pass").onclick = e => { pass2 = !pass2; e.currentTarget.setAttribute("aria-pressed", String(pass2)); draw(); showPanel(sel); };
  $("cx-run").onclick = () => { pos = 0; tokBuilt = null; run(); };
  $("cx-text").addEventListener("keydown", e => { if (e.key === "Enter") { pos = 0; tokBuilt = null; run(); } });
  mini.addEventListener("pointerdown", e => { const r = mini.getBoundingClientRect(); cam.x = WORLD.x0 + (e.clientX - r.left) / r.width * (WORLD.x1 - WORLD.x0); draw(); });
  // fly-through: the camera rides the residual stream from the input to the output while a pulse carries the
  // character; the help line names each layer's kind and what the logit lens reads there (real numbers)
  function stopFly() { if (flying) { cancelAnimationFrame(flying); flying = null; pulse = null; $("mp-fly").textContent = "Fly through"; draw(); } }
  const lensAt = l => { const t = tr, m = t.m, d = m.cfg.d, r = t.out.rec.filter(x => x.l === l && x.hout).pop(), row = t.R + pos, h = r.hout.subarray(row * d, row * d + d); let s2 = 0; for (const v of h) s2 += v * v; const inv = 1 / Math.sqrt(s2 / d + 1e-5), V = m.cfg.V, lg = new Float64Array(V); for (let v = 0; v < V; v++) { let s = 0; for (let j = 0; j < d; j++) s += m.gf.data[j] * h[j] * inv * m.out.data[j * V + v]; lg[v] = s; } const p = X.softmaxRow(lg, 0, V), k = X.topk(p, 1)[0]; return `“${X.showChar(X.D.chars[k[1]])}” ${(100 * k[0]).toFixed(0)}%`; };
  $("mp-fly").onclick = () => {
    if (flying) return stopFly();
    if (reduce()) { const l = L; cam.s = 0.7; cam.x = colX(l) + CW / 2; draw(); $("mp-help").textContent = `Reduced motion: jumped to layer ${l}; the lens reads ${lensAt(l)}`; return; }
    $("mp-fly").textContent = "Stop"; cam.s = Math.max(0.55, Math.min(0.9, cam.s)); const t0 = performance.now(), dur = 22000, a = colX(1) - 200, b = colX(L) + CW + 200;
    const tick = now => { const p = Math.min(1, (now - t0) / dur), e = p < 0.5 ? 2 * p * p : 1 - (-2 * p + 2) ** 2 / 2; pulse = a + (b - a) * e; cam.x = pulse; cam.y = 20;
      const l = Math.max(1, Math.min(L, Math.floor((pulse - X0) / CW) + 1)); const an = byId.get("a" + l);
      $("mp-help").textContent = `Layer ${l} · ${kindName[an.kind]} · ${l <= 3 ? "dense" : "experts"} · lens: ${lensAt(l)}`;
      draw(); if (p < 1) flying = requestAnimationFrame(tick); else { flying = null; pulse = null; $("mp-fly").textContent = "Fly through"; draw(); } };
    flying = requestAnimationFrame(tick);
  };
  // the keyboard and screen reader list of every node
  function buildList() {
    const ol = $("cx-list"); ol.innerHTML = flow.map((n, i) => `<li><button type="button" data-i="${i}">${n.l && n.l <= L ? "L" + n.l + " " : ""}${esc(n.label)}</button></li>`).join("");
    ol.addEventListener("click", e => { const b = e.target.closest("button"); if (!b) return; const n = flow[+b.dataset.i]; if (cam.s < 0.5) cam.s = 0.8; cam.x = n.x + n.w / 2; clampCam(); showPanel(n); draw(); cv.focus(); });
  }
  function listSel() {}
  function legend() {
    const k = [["sliding", "sliding attention (60)"], ["global", "global attention (20)"], ["linear", "Gated DeltaNet (20)"], ["moe", "router + experts (97)"], ["dense", "dense SwiGLU (3)"], ["tap", "taps (3)"], ["correct", "corrections (3)"], ["loop", "loop and halting"], ["verifier", "verifier"]];
    $("cx-legend").innerHTML = k.map(([c, t]) => `<span class="chip"><i style="background:var(--k-${c})"></i>${t}</span>`).join("") + `<span class="chip"><i style="background:var(--accent)"></i>residual stream</span>`;
  }
  // ---------------------------------------------------------------------------------------- the ring in the header
  function hero() {
    const hc = $("cx-hero"), cap = $("cx-hero-cap"), t = X.trace(X.data.question, 1), last = t.ids.length - 1;
    const lens = X.REC.c100.lens; let a0 = 0, raf = null;
    function paint(phase) {
      const { g: h, W: w, H: hh } = X.fit(hc); h.clearRect(0, 0, w, hh); const cx = w / 2, cy = hh / 2, R0 = Math.min(w, hh) * 0.2, R1 = Math.min(w, hh) * 0.44;
      for (let l = 1; l <= L; l++) {
        const a = -Math.PI / 2 + (l - 0.5) / L * 2 * Math.PI, k = S.kinds(S.GIANT)[l - 1], hot = phase != null && Math.abs(((phase * L) % L) - (l - 1)) < 1.5;
        const ln = lens.find(x => x.l === l && x.pass === 0), p = ln ? ln.pTop[last] : 0.5;
        h.strokeStyle = col(k); h.globalAlpha = hot ? 1 : 0.55; h.lineWidth = Math.max(2, (R1 * 2 * Math.PI / L) * 0.55);
        h.beginPath(); h.moveTo(cx + Math.cos(a) * R0, cy + Math.sin(a) * R0); h.lineTo(cx + Math.cos(a) * (R0 + (R1 - R0) * (0.35 + 0.65 * p)), cy + Math.sin(a) * (R0 + (R1 - R0) * (0.35 + 0.65 * p))); h.stroke();
        if (TAPS.includes(l) || l === VER) { h.globalAlpha = 1; h.fillStyle = l === VER ? css("--k-verifier") : css("--k-tap"); h.beginPath(); h.arc(cx + Math.cos(a) * (R1 + 12), cy + Math.sin(a) * (R1 + 12), 5, 0, 7); h.fill(); }
      }
      h.globalAlpha = 1; const la = -Math.PI / 2 + (LOOP[0] - 1) / L * 2 * Math.PI, lb = -Math.PI / 2 + LOOP[1] / L * 2 * Math.PI;
      h.strokeStyle = css("--k-loop"); h.lineWidth = 3; h.beginPath(); h.arc(cx, cy, R0 - 10, la, lb); h.stroke();
      h.fillStyle = css("--ink"); h.font = `700 ${Math.round(R0 * 0.32)}px ${css("--sans")}`; h.textAlign = "center"; h.fillText("100", cx, cy - 4); h.font = `${Math.round(R0 * 0.13)}px ${css("--sans")}`; h.fillStyle = css("--ink-2"); h.fillText("layers · bar length = layer's", cx, cy + R0 * 0.22); h.fillText("confidence in its next guess", cx, cy + R0 * 0.36); h.textAlign = "left";
      if (phase != null) { const l = Math.floor((phase * L) % L) + 1, a = -Math.PI / 2 + (l - 0.5) / L * 2 * Math.PI; h.fillStyle = css("--accent"); h.shadowColor = css("--accent"); h.shadowBlur = 18; h.beginPath(); h.arc(cx + Math.cos(a) * (R0 - 10), cy + Math.sin(a) * (R0 - 10), 6, 0, 7); h.fill(); h.shadowBlur = 0;
        const ln = lens.find(x => x.l === l && x.pass === 0); cap.textContent = `Layer ${l} (${S.kinds(S.GIANT)[l - 1]}) reads “…${X.data.question.slice(-12)}” and guesses “${X.showChar(X.D.chars[ln.top[last]])}” at ${(100 * ln.pTop[last]).toFixed(0)}%`; }
    }
    if (reduce()) { paint(null); cap.textContent = `Each bar is one layer of the twin, coloured by kind; its length is how sure that layer already is about the next character after “${X.data.question}”.`; return; }
    const loop = now => { if (!a0) a0 = now; paint(((now - a0) / 16000) % 1); raf = requestAnimationFrame(loop); };
    raf = requestAnimationFrame(loop);
    const io = new IntersectionObserver(es => es.forEach(e => { if (!e.isIntersecting && raf) { cancelAnimationFrame(raf); raf = null; } else if (e.isIntersecting && !raf) raf = requestAnimationFrame(loop); }));
    io.observe(hc);
  }
  // ---------------------------------------------------------------------------------------- start
  function start() { size(); cam.s = W < 700 ? 0.6 : 0.9; cam.x = WORLD.x0 + 20 + W / (2 * cam.s); cam.y = 30; run(); buildList(); legend(); hero(); }
  new ResizeObserver(() => { size(); draw(); }).observe(stage);
  window.addEventListener("cx-theme", () => { draw(); });
  window.addEventListener("cx-weights", () => { run(); });                     // v84: the twin was trained live
  start();
  window.CXMAP = { focus: id => { const n = byId.get(id); if (n) { cam.s = 0.9; cam.x = n.x + n.w / 2; showPanel(n); draw(); } }, nodes, valuesOf };
})();
