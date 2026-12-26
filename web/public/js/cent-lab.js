/* cent-lab.js - the measured parts of the Centurion page: the taps' learning curves, the research arena (sortable,
   pick rows to compare curves), distillation (the recorded runs and a live one in the page), the look-inside views
   (logit lens, layer ablation, expert work, attention entropy, a precision lab) and the scale calculator. */
(function () {
  "use strict";
  const X = window.CX, { C, S, $, f, esc, css, col } = X, G = C.G, REC = X.REC, data = X.data, tw = data.twinCfg;
  const pc = v => (100 * v).toFixed(1) + "%";

  // ------------------------------------------------------------------------------------------ taps while training
  function ecTaps() {
    const cv = data.c100.curve, s = cv.map(c => c.s), tc = [css("--k-tap"), css("--k-sliding"), css("--k-linear")];
    const ser = [0, 1, 2].map(k => ({ v: cv.map(c => c.taps[k]), x: s, colour: tc[k], label: `TAP-${k + 1} (layer ${[25, 50, 75][k]})`, dots: true }));
    ser.push({ v: cv.map(c => c.val), x: s, colour: css("--k-global"), label: "final (layer 100)", w: 3, dots: true });
    X.chart($("ec-taps"), ser, { xlabel: "step", h: 240, zero: false });
  }

  // ------------------------------------------------------------------------------------------ the arena
  function arena() {
    const A = data.arena.slice(), tbl = $("ar-table"), picked = new Set(["full", "plain"]); let key = "loss", dir = 1;
    const cols = [["name", "Design", r => esc(r.name)], ["loss", "Held-out loss", r => `${f(r.loss, 3)} <span class="note">(${f(r.lossLo, 3)}–${f(r.lossHi, 3)})</span>`], ["acc", "Right", r => pc(r.acc)], ["fp8", "Loss in FP8", r => f(r.fp8, 3)], ["params", "Weights", r => r.params.toLocaleString("en")], ["sec", "Seconds", r => Math.round(r.sec)]];
    const full = A.find(r => r.kind === "full");
    function render() {
      A.sort((a, b) => dir * ((a[key] > b[key]) - (a[key] < b[key])));
      tbl.innerHTML = `<caption class="sr-only">Arena results, sortable</caption><thead><tr><th scope="col">Plot</th>${cols.map(([k, t]) => `<th scope="col" aria-sort="${k === key ? (dir > 0 ? "ascending" : "descending") : "none"}"><button type="button" class="sort" data-k="${k}">${t}${k === key ? (dir > 0 ? " ▲" : " ▼") : ""}</button></th>`).join("")}<th scope="col">vs every module</th></tr></thead><tbody>` +
        A.map((r, i) => `<tr class="${r.kind === "full" ? "sel" : ""}${i === 0 && key === "loss" && dir > 0 ? " best" : ""}"><td><input type="checkbox" data-kind="${r.kind}" aria-label="Plot ${esc(r.name)}"${picked.has(r.kind) ? " checked" : ""}></td>${cols.map(([, , fn]) => `<td>${fn(r)}</td>`).join("")}<td class="${r.loss < full.loss ? "ok" : r.loss > full.loss ? "bad" : ""}">${r.kind === "full" ? "·" : (r.loss > full.loss ? "+" : "") + f(r.loss - full.loss, 3)}</td></tr>`).join("") + "</tbody>";
    }
    tbl.addEventListener("click", e => { const b = e.target.closest("button.sort"); if (!b) return; const k = b.dataset.k; dir = k === key ? -dir : 1; key = k; render(); tbl.querySelector(`button[data-k="${k}"]`).focus(); });
    tbl.addEventListener("change", e => { const c = e.target.closest("input[data-kind]"); if (!c) return; c.checked ? picked.add(c.dataset.kind) : picked.delete(c.dataset.kind); curves(); });
    const palette = () => ["--k-global", "--k-sliding", "--k-moe", "--k-tap", "--k-linear", "--k-dense", "--k-verifier", "--k-loop", "--k-correct"].map(css);
    function curves() {
      const P = palette(), rows = data.arena.filter(r => picked.has(r.kind));
      if (!rows.length) { X.chart($("ar-curves"), [{ v: [0], colour: css("--line") }], { h: 240 }); return; }
      X.chart($("ar-curves"), rows.map((r, i) => ({ v: r.curve.map(c => c.val), x: r.curve.map(c => c.s), colour: P[i % P.length], label: r.kind, w: r.kind === "full" ? 3 : 2 })), { xlabel: "step", h: 240, zero: false });
    }
    function bars() {
      const B = data.arena.slice().sort((a, b) => a.loss - b.loss), { g, W, H } = X.fit($("ar-bars"), 22 * B.length + 30); g.clearRect(0, 0, W, H);
      const lo = Math.min(...B.map(r => r.lossLo)) * 0.95, hi = Math.max(...B.map(r => r.lossHi)) * 1.02, L0 = 120, xs = v => L0 + (W - L0 - 60) * (v - lo) / (hi - lo);
      g.font = `11px ${css("--sans")}`;
      B.forEach((r, i) => { const y = 10 + i * 22; g.fillStyle = css("--ink-2"); g.fillText(r.kind, 4, y + 12);
        g.fillStyle = r.kind === "full" ? css("--k-global") : r.kind === "plain" ? css("--k-verifier") : X.mix(css("--surface"), css("--k-sliding"), 0.7); g.fillRect(L0, y + 2, xs(r.loss) - L0, 14);
        g.strokeStyle = css("--ink"); g.lineWidth = 1.5; g.beginPath(); g.moveTo(xs(r.lossLo), y + 9); g.lineTo(xs(r.lossHi), y + 9); g.stroke();
        g.fillStyle = css("--ink"); g.fillText(f(r.loss, 3), xs(r.lossHi) + 6, y + 13); });
    }
    function wide() {
      const Wd = data.wide; if (!Wd || Wd.length < 2 || !$("ar-wide")) return;
      const { g, W, H } = X.fit($("ar-wide"), 30 * Wd.length + 44); g.clearRect(0, 0, W, H);
      const all = Wd.flatMap(r => [r.n.lo, r.n.hi, r.w.lo, r.w.hi]), lo = Math.min(...all) * 0.96, hi = Math.max(...all) * 1.02, L0 = Math.min(190, W * 0.38), xs = v => L0 + (W - L0 - 16) * (v - lo) / (hi - lo);
      g.font = `11px ${css("--sans")}`; g.textBaseline = "middle";
      const cN = css("--k-sliding"), cW = css("--k-global");
      Wd.forEach((r, i) => { const y = 16 + i * 30;
        g.fillStyle = css("--ink-2"); g.fillText(r.name.replace(/^Centurion-20,?\s*/, "").split(/[:(]/)[0].trim() || r.kind, 4, y, L0 - 10);
        g.strokeStyle = css("--line"); g.lineWidth = 2; g.beginPath(); g.moveTo(xs(r.n.loss), y); g.lineTo(xs(r.w.loss), y); g.stroke();
        for (const [s, c, fill] of [[r.n, cN, false], [r.w, cW, true]]) {
          g.strokeStyle = c; g.lineWidth = 1.5; g.beginPath(); g.moveTo(xs(s.lo), y - 6); g.lineTo(xs(s.lo), y + 6); g.moveTo(xs(s.lo), y); g.lineTo(xs(s.hi), y); g.moveTo(xs(s.hi), y - 6); g.lineTo(xs(s.hi), y + 6); g.stroke();
          g.beginPath(); g.arc(xs(s.loss), y, 5.5, 0, 7); if (fill) { g.fillStyle = c; g.fill(); } else { g.fillStyle = css("--surface"); g.fill(); g.lineWidth = 2.5; g.stroke(); } }
      });
      g.fillStyle = css("--ink-2"); g.textBaseline = "alphabetic"; const yA = H - 8;
      for (let k = 0; k <= 4; k++) { const v = lo + (hi - lo) * k / 4; g.fillText(f(v, 2), xs(v) - 10, yA); }
      const f32 = Wd.find(r => r.kind === "full"), grew = Wd.filter(r => r.kind !== "full" && r.sure32 > 0 && !(r.sure16 > 0)).map(r => r.name), faded = Wd.filter(r => r.kind !== "full" && r.sure16 > 0 && !(r.sure32 > 0)).map(r => r.name), kept = Wd.filter(r => r.kind !== "full" && r.sure16 > 0 && r.sure32 > 0), flipped = Wd.filter(r => r.kind !== "full" && Math.abs(r.e16) >= 0.0005 && Math.abs(r.e32) >= 0.0005 && Math.sign(r.e16) !== Math.sign(r.e32) && !r.sure16 && !r.sure32).map(r => r.name);
      $("ar-wide-v").innerHTML = `<b>What width changed.</b> Doubling the width took every module together from ${f(f32.n.loss, 3)} to ${f(f32.w.loss, 3)}. ` +
        (grew.length ? `Removing these hurt in both seeds only at the larger width, so they start to pay off: ${esc(grew.join("; "))}. ` : "No module became clearly useful only at the larger width. ") +
        (faded.length ? `Clear at width 16, gone at the larger width: ${esc(faded.join("; "))}. ` : "") +
        kept.map(r => `${esc(r.name.split(/[:(]/)[0].trim())} is worse in both seeds at both widths, but its gap shrank from ${f(r.e16, 3)} to ${f(r.e32, 3)}. `).join("") +
        (flipped.length ? `The effect changed sign for ${esc(flipped.join("; "))}, but at both widths it sits inside the seed spread, so neither sign is trustworthy. ` : "Every effect kept its sign. ") +
        `Two seeds and one width step are still a small sample: treat any effect inside the seed bars as unknown.`;
    }
    function verdict() {
      const B = data.arena.slice().sort((a, b) => a.loss - b.loss), plain = B.find(r => r.kind === "plain"), best = B[0];
      const hurt = B.filter(r => r.kind !== "full" && r.kind !== "plain" && r.lossLo > full.lossHi).map(r => r.name.toLowerCase()), helped = B.filter(r => r.kind !== "full" && r.kind !== "plain" && r.lossHi < full.lossLo).map(r => r.name.toLowerCase());
      $("ar-verdict").innerHTML = `<b>Verdict on this data.</b> The best design is <b>${esc(best.name)}</b> at ${f(best.loss, 3)}. Every module together scores ${f(full.loss, 3)}; the plain transformer ${f(plain.loss, 3)}. ` +
        (hurt.length ? `Removing these made it worse in both seeds: ${esc(hurt.join("; "))}. ` : "") + (helped.length ? `Removing these made it better in both seeds, so at this size they cost more than they give: ${esc(helped.join("; "))}. ` : "") +
        `Differences smaller than the spread between seeds (the thin bars) are noise. A ${tw.d}-wide model on ${(X.D.train.length / 1000).toFixed(0)} thousand characters is a test bench, not a verdict on the 567B design.`;
    }
    render(); curves(); bars(); verdict(); wide();
    window.addEventListener("cx-theme", () => { curves(); bars(); });
  }

  // ------------------------------------------------------------------------------------------ distillation, live
  function distill() {
    const outs = ["tau", "alpha", "layers", "steps"].map(k => { const i = $("ds-" + k), o = $("ds-" + k + "-o"); i.oninput = () => (o.textContent = i.value); return i; });
    let stop = false, busy = false;
    const teacher = () => X.model("c100_0");
    function soft(tau) {                                              // the teacher's spread at one position of the question, at tau and at 1
      const m = teacher(), q = data.question, ids = Array.from(X.D.enc(q)), V = m.cfg.V; G.record(() => null); const lg = m.forward(Int32Array.from(ids), 1, ids.length, {}).logits.data; G.record(() => null);
      const n = ids.length - 1, sm = t => { const p = new Float64Array(V); let mx = -Infinity; for (let v = 0; v < V; v++) mx = Math.max(mx, lg[n * V + v] / t); let z = 0; for (let v = 0; v < V; v++) { p[v] = Math.exp(lg[n * V + v] / t - mx); z += p[v]; } return p.map(v => v / z); };
      const p1 = sm(1), pt = sm(tau), top = X.topk(p1, 12).map(x => x[1]);
      const { g, W, H } = X.fit($("ds-soft"), 220); g.clearRect(0, 0, W, H); const bw = (W - 40) / top.length;
      g.font = `12px ${css("--mono")}`;
      top.forEach((v, i) => { const x = 30 + i * bw; [[p1[v], css("--ink-2")], [pt[v], css("--k-linear")]].forEach(([p, c], k) => { const h = (H - 50) * p; g.fillStyle = c; g.fillRect(x + k * bw * 0.4, H - 26 - h, bw * 0.38, h); });
        g.fillStyle = css("--ink"); g.fillText(X.showChar(X.D.chars[v]), x + bw * 0.25, H - 10); });
      g.fillStyle = css("--ink-2"); g.font = `12px ${css("--sans")}`; g.fillText(`after “…${q.slice(-14)}”: τ = 1 (grey), τ = ${tau} (violet)`, 30, 14);
    }
    soft(2); outs[0].addEventListener("input", () => soft(+outs[0].value));
    $("ds-stop").onclick = () => (stop = true);
    $("ds-go").onclick = async () => {
      if (busy) return; busy = true; stop = false;
      const tau = +outs[0].value, alpha = +outs[1].value, L = +outs[2].value, steps = +outs[3].value;
      const st = new C.Model(Object.assign({ V: X.D.V }, data.distillRun.student, { L }), 1), run = new C.DistillRun(st, teacher(), X.D, { steps, tau, alpha, lr: data.distillRun.lr, B: 8, seed: 0 });
      const t0 = performance.now(), hard = [], sft = [], xs = [];
      for (let s = 0; s < steps && !stop; s++) {
        const r = run.step(); xs.push(r.s); hard.push(r.hard); sft.push(alpha > 0 ? r.soft : NaN);
        if (s % 5 === 4 || s === steps - 1) { X.chart($("ds-chart"), [{ v: hard, x: xs, colour: css("--k-global"), label: "text" }, { v: sft, x: xs, colour: css("--k-linear"), label: alpha > 0 ? "teacher" : "" }], { xlabel: "step", h: 220, zero: false });
          $("ds-status").textContent = `step ${r.s} of ${steps} · ${st.nParams.toLocaleString("en")} weights · ${((performance.now() - t0) / 1000).toFixed(1)} s`; }
        await new Promise(res => setTimeout(res, 0));                       // yield every step: the 100-layer teacher makes one step slow
      }
      const ag = C.agreement(st, teacher(), X.D, { n: 16 }), ev = st.evaluate(X.D, { n: 16 });
      const write = (m, prompt) => { const ids = Array.from(X.D.enc(prompt)); for (let i = 0; i < 40; i++) { const x = Int32Array.from(ids.slice(-m.cfg.T)); G.record(() => null); const lg = m.forward(x, 1, x.length, {}).logits.data; G.record(() => null); ids.push(C.argmax(lg, (x.length - 1) * m.cfg.V, m.cfg.V)); } return X.D.dec(ids.slice(X.D.enc(prompt).length)); };
      const p = "The weather in Rome is";
      $("ds-compare").innerHTML = `<h4>Your student after ${run.s} steps</h4><p>Held-out loss <b>${f(ev.loss, 3)}</b>, ${pc(ev.acc)} right, agrees with the teacher on <b>${pc(ag.agree)}</b> of next characters (KL ${f(ag.kl, 3)}).</p>` +
        `<p class="mono">Teacher: ${esc(p)}<b>${esc(write(teacher(), p))}</b></p><p class="mono">Student: ${esc(p)}<b>${esc(write(st, p))}</b></p>`;
      busy = false;
    };
  }

  // ------------------------------------------------------------------------------------------ look inside
  function inside() {
    const lens = REC.c100.lens, q = data.question, chars = Array.from(q);
    function drawLens() {
      const M = lens.map(r => r.pTrue.map(v => (v == null ? null : v)));
      const o = X.heatmap($("in-lens"), M, { lw: 52, maxCell: 26, ch: 4, scale: 1, colour: css("--k-tap"), rowLabel: r => (lens[r].l % 25 === 0 || r === 0 ? `L${lens[r].l}${lens[r].pass ? "′" : ""}` : ""), colLabel: c => X.showChar(chars[c]) });
      return o;
    }
    let geo = drawLens();
    const cv = $("in-lens"), cap = $("in-lens-cap");
    const at = e => { const r = cv.getBoundingClientRect(), c = Math.floor((e.clientX - r.left - geo.lw) / geo.cell), w = Math.floor((e.clientY - r.top - geo.top) / geo.ch); return lens[w] && c >= 0 && c < chars.length ? [w, c] : null; };
    cv.addEventListener("pointermove", e => { const h = at(e); if (!h) return; const [w, c] = h, L = lens[w], nx = chars[c + 1];
      cap.textContent = `Layer ${L.l}${L.pass ? " (second pass)" : ""}, after “${q.slice(0, c + 1)}”: guesses “${X.showChar(X.D.chars[L.top[c]])}” at ${(100 * L.pTop[c]).toFixed(0)}%${nx ? `; the real next character “${X.showChar(nx)}” gets ${(100 * L.pTrue[c]).toFixed(1)}%` : ""}.`; });
    const firstRight = chars.slice(0, -1).map((_, c) => { const w = lens.findIndex((L, i) => L.pass === 0 && lens.slice(i).filter(x => x.pass === 0).every(x => X.D.chars[x.top[c]] === chars[c + 1])); return w < 0 ? null : lens[w].l; }).filter(v => v != null);
    cap.textContent = firstRight.length ? `Of the ${chars.length - 1} next characters the final head gets right, the median one is settled by layer ${firstRight.sort((a, b) => a - b)[Math.floor(firstRight.length / 2)]} and stays settled. Hover for any cell.` : "Hover for any cell.";
    // ablation
    function abl() {
      const v = REC.c100.ablate, kinds = S.kinds(S.TWIN), { g, W, H } = X.fit($("in-ablate"), 240); g.clearRect(0, 0, W, H);
      const mx = Math.max(...v.filter(x => x != null).map(Math.abs)), mid = H / 2, bw = (W - 40) / v.length;
      g.strokeStyle = css("--line"); g.beginPath(); g.moveTo(34, mid); g.lineTo(W, mid); g.stroke();
      v.forEach((x, i) => { if (x == null) { g.fillStyle = css("--ink-2"); g.fillRect(36 + i * bw + bw / 2 - 1, mid - 2, 2, 4); return; } const h = (mid - 16) * x / mx; g.fillStyle = col(kinds[i]); g.fillRect(36 + i * bw, h > 0 ? mid - h : mid, Math.max(1, bw - 1), Math.abs(h)); });
      g.fillStyle = css("--ink-2"); g.font = `11px ${css("--mono")}`; g.fillText("+" + f(mx, 3), 0, 14); g.fillText("layer 1", 36, H - 4); g.textAlign = "right"; g.fillText("100", W - 2, H - 4); g.textAlign = "left";
      const top = v.map((x, i) => [x, i + 1]).filter(a => a[0] != null).sort((a, b) => b[0] - a[0]).slice(0, 3);
      $("in-ablate").setAttribute("aria-label", `Loss change per layer; the three layers that matter most: ${top.map(([x, l]) => `layer ${l} (+${f(x, 3)})`).join(", ")}`);
    }
    abl();
    // expert usage while training (the bias balancing's work), one row per MoE layer
    function usage() { const Ld = data.c100.load; if (!Ld) return; const M = Ld.map(r => { const s = r.reduce((a, b) => a + b, 0); return r.map(v => v / s); }); X.heatmap($("in-usage"), M, { lw: 34, maxCell: 26, ch: 3, scale: 2 / M[0].length, colour: css("--k-moe"), rowLabel: r => ((r + tw.dense + 1) % 25 === 0 ? "L" + (r + tw.dense + 1) : ""), colLabel: e => "e" + (e + 1) }); }
    usage();
    function ent() { const E = REC.c100.entropy, M = E.map(r => r.h); X.heatmap($("in-ent"), M, { lw: 34, maxCell: 30, ch: 3, colour: css("--k-sliding"), rowLabel: r => (E[r].l % 25 === 0 ? "L" + E[r].l : ""), colLabel: h => "h" + (h + 1) }); }
    ent();
    // precision lab
    const E2M1 = [0, 0.5, 1, 1.5, 2, 3, 4, 6];
    function squeeze(kind) {
      const m = C.clone(X.model("c100_0"));
      for (const p of m.named) { if (p.shape.length !== 2) continue; const [r, c] = p.shape, w = p.data;
        for (let i = 0; i < r; i++) { const row = w.subarray(i * c, (i + 1) * c);
          if (kind === "fp4") { const s = Math.max(...Array.from(row, Math.abs)) / 6 || 1; for (let j = 0; j < c; j++) { const a = Math.abs(row[j]) / s; let b = E2M1[0]; for (const e of E2M1) if (Math.abs(e - a) < Math.abs(b - a)) b = e; row[j] = Math.sign(row[j]) * b * s; } }
          else if (kind === "tern") { const s = row.reduce((a, v) => a + Math.abs(v), 0) / c || 1; for (let j = 0; j < c; j++) row[j] = Math.max(-1, Math.min(1, Math.round(row[j] / s))) * s; } } }
      return m;
    }
    const qBtns = Array.from(document.querySelectorAll("[data-q]")); let base = null;
    qBtns.forEach(b => (b.onclick = () => { $("in-q").textContent = "Measuring on 16 held-out windows…"; setTimeout(() => {
      const t0 = performance.now(); if (base == null) base = X.model("c100_0").evaluate(X.D, { n: 16 });
      const k = b.dataset.q, ev = k === "fp8" ? base : squeeze(k).evaluate(X.D, { n: 16 }), bits = { fp8: 8, fp4: 4, tern: 1.58 }[k];
      qBtns.forEach(x => x.setAttribute("aria-pressed", String(x === b)));
      $("in-q").innerHTML = `${{ fp8: "FP8 E4M3", fp4: "FP4 E2M1, one scale per row", tern: "ternary, one scale per row (mean |w|, as BitNet b1.58)" }[k]}: <b>${bits} bits</b> a weight, held-out loss <b>${f(ev.loss, 3)}</b>, ${pc(ev.acc)} right${k !== "fp8" ? ` (FP8: ${f(base.loss, 3)}, change ${ev.loss >= base.loss ? "+" : ""}${f(ev.loss - base.loss, 3)})` : ""}. ${((performance.now() - t0) / 1000).toFixed(1)} s.`;
    }, 20); }));
    window.addEventListener("cx-theme", () => { geo = drawLens(); abl(); usage(); ent(); });
  }

  // ------------------------------------------------------------------------------------------ the scale calculator
  function scale() {
    const DEF = [["L", "Layers", 5, 200, 5], ["d", "Width d", 512, 16384, 512], ["Hq", "Query heads", 8, 128, 8], ["Hkv", "Key-value heads", 1, 32, 1], ["dh", "Head size", 64, 256, 64], ["E", "Routed experts", 8, 512, 8],
      ["topk", "Experts per token", 1, 16, 1], ["eh", "Expert width", 256, 8192, 256], ["ctx", "Context (tokens)", 4096, 1048576, 4096], ["win", "Sliding window", 512, 16384, 512], ["V", "Vocabulary", 32000, 256000, 8000]];
    const box = $("sc-sliders"); let c = Object.assign({}, S.GIANT);
    box.innerHTML = DEF.map(([k, t, lo, hi, st]) => `<div class="ctl"><label for="sc-${k}">${t}</label><input type="range" id="sc-${k}" min="${lo}" max="${hi}" step="${st}"><output id="sc-${k}-o"></output></div>`).join("");
    const set = () => DEF.forEach(([k]) => { const i = $("sc-" + k); i.value = c[k]; $("sc-" + k + "-o").textContent = c[k].toLocaleString("en"); });
    DEF.forEach(([k]) => ($("sc-" + k).oninput = e => { c[k] = +e.target.value; if (k === "Hq" || k === "Hkv") c.Hq = Math.max(c.Hkv, Math.round(c.Hq / c.Hkv) * c.Hkv); $("sc-" + k + "-o").textContent = c[k].toLocaleString("en"); draw(); }));
    document.querySelectorAll("[data-preset]").forEach(b => (b.onclick = () => { c = Object.assign({}, { giant: S.GIANT, twin: S.TWIN, mini: S.MINI }[b.dataset.preset]); document.querySelectorAll("[data-preset]").forEach(x => x.setAttribute("aria-pressed", String(x === b))); set(); draw(); }));
    function draw() {
      const n = S.count(c), k = S.cache(c), fl = S.flops(c), tr = S.training(c);
      const card = (t, v, s) => `<div class="card"><h3>${t}</h3><div class="big">${v}</div><p>${s}</p></div>`;
      $("sc-cards").innerHTML = card("Total weights", S.fmt(n.total), `${S.bytes(n.total)} at 1 byte each (FP8)`) + card("Used per token", S.fmt(n.active), `${(100 * n.active / n.total).toFixed(1)}% of the total`) +
        card("Memory while writing", S.bytes(k.globalBytes + k.slidingBytes + k.linearBytes), `at ${c.ctx.toLocaleString("en")} tokens; ${S.bytes(k.allGlobalBytes)} if every layer were global`) +
        card("Compute per token", S.fmt(fl.total), `${(100 * fl.attention / fl.total).toFixed(0)}% of it attention at full context`) + card("Training on 20T tokens", tr.days.toFixed(0) + " days", `${tr.flops.toExponential(2)} operations on 2,048 H100s at 40%`);
      const xs = [], kv = [], kvAll = [], fw = [], fa = []; for (let p = 10; p <= 20; p += 0.5) { const t = Math.round(2 ** p); xs.push(t); const kk = S.cache(c, t), ff = S.flops(c, t); kv.push(kk.globalBytes + kk.slidingBytes + kk.linearBytes); kvAll.push(kk.allGlobalBytes); fw.push(ff.weights); fa.push(ff.attention); }
      const lx = xs.map(Math.log2), ft = v => "2^" + Math.round(v);
      X.chart($("sc-kv"), [{ v: kv, x: lx, colour: css("--k-tap"), label: "hybrid" }, { v: kvAll, x: lx, colour: css("--k-verifier"), dash: [5, 4], label: "all global" }], { log: true, h: 220, xlabel: "context (tokens, log₂)", fmtX: ft, fmtY: v => S.bytes(10 ** v) });
      X.chart($("sc-flops"), [{ v: fw, x: lx, colour: css("--k-global"), label: "weights" }, { v: fa, x: lx, colour: css("--k-sliding"), label: "attention" }], { log: true, h: 220, xlabel: "context (tokens, log₂)", fmtX: ft, fmtY: v => S.fmt(10 ** v) });
    }
    set(); draw(); window.addEventListener("cx-theme", draw);
  }

  ecTaps(); arena(); distill(); inside(); scale();
  window.addEventListener("cx-theme", ecTaps);
})();
