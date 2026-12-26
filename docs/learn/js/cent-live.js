/* cent-live.js - the parts of the Centurion page that run a model while you watch: the block anatomy, the attention
   close-up (scores, softmax, mask, the worked sum with real numbers; for Gated DeltaNet layers the fade and the write
   strength), live writing with a per-character dashboard, and training Centurion-20 in the page with fault injection. */
(function () {
  "use strict";
  const X = window.CX, { C, $, f, esc, css, col } = X, G = C.G, doc = document;
  const tw = X.data.twinCfg;

  // ------------------------------------------------------------------------------------------ block anatomy (SVG)
  function anatomy() {
    const svg = $("cx-anat"), NS = "http://www.w3.org/2000/svg", el = (t, a, p = svg) => { const e = doc.createElementNS(NS, t); for (const k in a) e.setAttribute(k, a[k]); p.appendChild(e); return e; };
    svg.innerHTML = "";
    const box = (x, y, w, h, kind, label, sub) => { const g = el("g", { class: "an-box" }); el("rect", { x, y, width: w, height: h, rx: 10, fill: `color-mix(in srgb, var(${X.KIND[kind] || "--accent"}) 18%, var(--surface))`, stroke: `var(${X.KIND[kind] || "--accent"})`, "stroke-width": 1.6 }, g);
      el("text", { x: x + 12, y: y + (sub ? 20 : h / 2 + 5), fill: "var(--ink)", "font-size": 14, "font-weight": 600, "font-family": "var(--sans)" }, g).textContent = label;
      if (sub) el("text", { x: x + 12, y: y + 38, fill: "var(--ink-2)", "font-size": 11.5, "font-family": "var(--mono)" }, g).textContent = sub; return g; };
    const wire = (d, kind, w = 2) => el("path", { d, fill: "none", stroke: `var(${X.KIND[kind] || "--accent"})`, "stroke-width": w, class: "an-wire" });
    const plus = (x, y) => { el("circle", { cx: x, cy: y, r: 13, fill: "var(--surface)", stroke: "var(--accent)", "stroke-width": 2 }); el("text", { x, y: y + 5, "text-anchor": "middle", fill: "var(--accent)", "font-size": 17, "font-weight": 700 }).textContent = "+"; };
    const main = wire("M60 10 L60 420", "add", 5);
    const b1 = wire("M60 40 C60 60 150 50 150 70", "norm"), b2 = wire("M150 106 L150 130", "sliding"), b3 = wire("M150 196 L150 214", "gate"), b4 = wire("M150 248 C150 262 60 250 60 262", "gate");
    const c1 = wire("M60 276 C60 290 150 280 150 296", "norm"), c2 = wire("M150 330 L150 344", "moe"), c3 = wire("M330 330 C330 360 330 370 330 380 C330 395 60 380 60 398", "moe");
    const c4 = wire("M218 361 L262 361", "moe");
    box(100, 70, 120, 36, "norm", "RMSNorm"); box(90, 130, 250, 66, "sliding", "Attention", "sliding · global · DeltaNet"); box(100, 214, 140, 34, "gate", "Gate σ(x W_g)");
    box(100, 296, 120, 34, "norm", "RMSNorm"); box(84, 344, 134, 34, "moe", "Router top-k"); box(262, 296, 230, 82, "moe", "Experts", "128 routed + 1 shared");
    plus(60, 262); plus(60, 398);
    el("text", { x: 72, y: 24, fill: "var(--ink-2)", "font-size": 12, "font-family": "var(--sans)" }).textContent = "residual stream h";
    const wires = [main, b1, b2, b3, b4, c1, c2, c4, c3];
    if (window.MO) MO.draw(wires, { stagger: 90 });
    const route = [main, b1, b2, b3, b4, c1, c2, c4, c3].map(p => ({ p, n: p.getTotalLength() }));
    const dot = el("circle", { r: 6, fill: "var(--accent)", class: "an-dot" }); if (X.reduce()) { dot.remove(); return; }
    // the dot rides the main stream, then every branch in order, one after another
    const legs = [1, 2, 3, 4, 5, 6, 7, 8].map(i => route[i]); let t0 = 0, raf = null;
    const loop = now => { if (!t0) t0 = now; const total = legs.length * 700, u = ((now - t0) % total) / 700, k = Math.floor(u), r = legs[k], pt = r.p.getPointAtLength((u - k) * r.n); dot.setAttribute("cx", pt.x); dot.setAttribute("cy", pt.y); raf = requestAnimationFrame(loop); };
    new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting && !raf) raf = requestAnimationFrame(loop); else if (!e.isIntersecting && raf) { cancelAnimationFrame(raf); raf = null; } })).observe(svg);
  }

  // ------------------------------------------------------------------------------------------ the attention close-up
  function attention() {
    const selL = $("at-layer"), selH = $("at-head"); let t = X.trace(X.data.question, 1), m = t.m, recs = t.out.rec.filter(r => r.hout);
    selL.innerHTML = recs.map(r => `<option value="${r.l}">${r.l} · ${r.mixer === "linear" ? "Gated DeltaNet" : r.mixer}</option>`).join(""); selL.value = "5";
    selH.innerHTML = Array.from({ length: tw.Hq }, (_, h) => `<option value="${h}">${h + 1} (shares key-value head ${Math.floor(h / (tw.Hq / tw.Hkv)) + 1})</option>`).join("");
    const S = t.S, R = t.R, chars = Array.from(X.data.question.slice(-tw.T)), lab = j => (j < R ? "r" + (j + 1) : X.showChar(chars[j - R]));
    function draw() {
      const l = +selL.value, h = +selH.value, r = recs.find(x => x.l === l), box = $("at-maps"), dh = tw.dh, Dq = tw.Hq * dh, Dk = tw.Hkv * dh, kh = Math.floor(h / (tw.Hq / tw.Hkv));
      $("at-kind").textContent = r.mixer === "sliding" ? `sliding window of ${tw.win}, plus the ${R} registers` : r.mixer === "global" ? "global: every earlier position" : "Gated DeltaNet: no attention map, a 4 × 4 memory per head";
      if (r.mixer === "linear") {
        const b = m.layers[l - 1], d = tw.d, Hq = tw.Hq, zw = 4 * d + 2 * Hq, sp = v => (v > 20 ? v : Math.log1p(Math.exp(v)));
        const A = [], Bt = [];
        for (let hh = 0; hh < Hq; hh++) { A.push([]); Bt.push([]); for (let j = 0; j < S; j++) { const z = r.z[j * zw + 4 * d + hh] + b.dtb.data[hh]; A[hh].push(Math.exp(-Math.exp(b.Alog.data[hh]) * sp(z))); Bt[hh].push(X.sig(r.z[j * zw + 4 * d + Hq + hh])); } }
        box.innerHTML = `<figure><figcaption>Fade a_t per head (1 keeps the memory, 0 wipes it)</figcaption><canvas class="heat" id="at-a" role="img" aria-label="Fade per head and position"></canvas></figure><figure><figcaption>Write strength b_t per head</figcaption><canvas class="heat" id="at-b" role="img" aria-label="Write strength per head and position"></canvas></figure>`;
        const opts = { lw: 26, rowLabel: i => "h" + (i + 1), colLabel: j => (j % 4 === 0 ? lab(j) : ""), scale: 1, colour: css("--k-linear") };
        X.heatmap($("at-a"), A, opts); X.heatmap($("at-b"), Bt, opts);
        const j = S - 1, a = A[h][j], bb = Bt[h][j];
        $("at-eq").innerHTML = katex.renderToString(String.raw`S_t = ${f(a, 3)}\,S_{t-1}\,(I - ${f(bb, 3)}\,k_t k_t^{\top}) + ${f(bb, 3)}\,v_t k_t^{\top}`, { displayMode: true, throwOnError: false });
        $("at-note").textContent = `Head ${h + 1} at the last character “${X.showChar(chars[chars.length - 1])}”: it keeps ${f(100 * a, 1)}% of its memory and writes the new value with strength ${f(bb, 3)}. Mean fade across the question: ${f(A[h].reduce((s, v) => s + v, 0) / S, 3)}.`;
        return;
      }
      const sc = 1 / Math.sqrt(dh), Z = [], W = [];
      for (let i = 0; i < S; i++) { Z.push([]); W.push([]); for (let j = 0; j < S; j++) { const a = r.att[(h * S + i) * S + j]; if (j > i || (a === 0 && j !== i)) { Z[i].push(null); W[i].push(null); continue; } let s = 0; for (let c = 0; c < dh; c++) s += r.q[i * Dq + h * dh + c] * r.k[j * Dk + kh * dh + c]; Z[i].push(s * sc); W[i].push(a); } }
      box.innerHTML = `<figure><figcaption>Scores z = q·k / √d_h (blank = masked)</figcaption><canvas class="heat" id="at-z" role="img" aria-label="Attention scores before softmax"></canvas></figure><figure><figcaption>Weights after softmax, each row sums to 1 (colour scaled to the largest)</figcaption><canvas class="heat" id="at-w" role="img" aria-label="Attention weights after softmax"></canvas></figure>`;
      const opts = { lw: 22, maxCell: 8, rowLabel: i => (i % 4 === 0 ? lab(i) : ""), colLabel: j => (j % 8 === 0 ? lab(j) : "") };
      X.heatmap($("at-z"), Z, Object.assign({ signed: true }, opts)); X.heatmap($("at-w"), W, Object.assign({ colour: col(r.mixer) }, opts));
      const i = S - 1, top = W[i].map((w, j) => [w, j]).filter(x => x[0] != null).sort((a, b) => b[0] - a[0]).slice(0, 3);
      const zt = top.map(([, j]) => Z[i][j]), mx = Math.max(...Z[i].filter(v => v != null)), den = Z[i].filter(v => v != null).reduce((s, v) => s + Math.exp(v - mx), 0);
      $("at-eq").innerHTML = katex.renderToString(String.raw`a_{\text{“${X.showChar(chars[chars.length - 1])}”},\,\text{“${lab(top[0][1])}”}} = \frac{e^{${f(zt[0], 3)} - ${f(mx, 3)}}}{\sum_j e^{z_j - ${f(mx, 3)}}} = \frac{${f(Math.exp(zt[0] - mx), 4)}}{${f(den, 4)}} = ${f(top[0][0], 4)}`, { displayMode: true, throwOnError: false });
      const regShare = W[i].slice(0, R).reduce((s, v) => s + (v || 0), 0);
      $("at-note").textContent = `The last character “${X.showChar(chars[chars.length - 1])}” looks most at ${top.map(([w, j]) => `“${lab(j)}” ${f(100 * w, 1)}%`).join(", ")}. The ${R} registers take ${f(100 * regShare, 1)}% of its attention${regShare > 0.3 ? ": a place to park attention it doesn't need, as Darcet et al. found in vision transformers" : ""}.`;
    }
    selL.onchange = draw; selH.onchange = draw; draw();
    window.addEventListener("cx-theme", draw);
    window.addEventListener("cx-weights", () => { t = X.trace(X.data.question, 1); m = t.m; recs = t.out.rec.filter(r => r.hout); draw(); });   // v84: trained live
  }

  // ------------------------------------------------------------------------------------------ live writing
  function live() {
    const out = $("lv-out"), dash = $("lv-dash"), status = $("lv-status"); let stop = false, rec = [], busy = false;
    const temp = $("lv-temp"), ex = $("lv-exit");
    temp.oninput = () => ($("lv-temp-o").textContent = +temp.value === 0 ? "0 (greedy)" : temp.value);
    ex.oninput = () => ($("lv-exit-o").textContent = (+ex.value).toFixed(2));
    function sample(p, T, r) { if (T === 0) return X.topk(p, 1)[0][1]; const q = Array.from(p, v => Math.pow(v, 1 / T)), z = q.reduce((a, b) => a + b, 0); let u = r() * z; for (let i = 0; i < q.length; i++) { u -= q[i]; if (u <= 0) return i; } return q.length - 1; }
    function step(m, ids, th, adapt) {
      const V = m.cfg.V, T = ids.length, x = Int32Array.from(ids), loop = m.cfg.f.loop;
      G.record(() => null); const o1 = m.forward(x, 1, T, { trace: true }); G.record(() => null);
      const n = T - 1, row = o1.R + n;
      const taps = o1.taps.map((tl, k) => { const p = X.softmaxRow(tl.data, n * V, V), t = X.topk(p, 1)[0]; return { top: t[1], p: t[0], conf: X.sig(o1.conf[k].data[n]) }; });
      const halt = o1.halt ? X.sig(o1.halt.data[n]) : null, ver = o1.ver ? X.sig(o1.ver.data[n]) : null;
      let passes = 1, o = o1;
      if (loop && adapt && (halt < 0.5 || ver > 0.5)) { G.record(() => null); o = m.forward(x, 1, T, { trace: true, passes: 2 }); G.record(() => null); passes = 2; }
      const p = X.softmaxRow(o.logits.data, n * V, V), exitAt = taps.findIndex(t => t.conf > th);
      const experts = o.rec.filter(r => r.route).map(r => ({ l: r.l, pass: r.pass, sel: Array.from(r.route.sel.subarray(row * r.route.topk, (row + 1) * r.route.topk)), gw: Array.from(r.route.gw.subarray(row * r.route.topk, (row + 1) * r.route.topk)) }));
      const verAfter = passes === 2 && o.ver ? X.sig(o.ver.data[n]) : null;
      return { p, taps, halt, ver, verAfter, passes, exitAt, experts, top5: X.topk(p, 5) };
    }
    function show(i) {
      const r = rec[i]; if (!r) return; out.querySelectorAll("button").forEach((b, k) => b.setAttribute("aria-pressed", String(k === i)));
      const ch = c => `“${esc(X.showChar(X.D.chars[c]))}”`, E = tw.E;
      let h = `<h4>${ch(r.pick)} · ${r.passes === 2 ? "loop ran twice" : "one pass"}</h4>`;
      h += `<div class="bars">${r.top5.map(([p, c]) => `<div class="bar"><span>${ch(c)}</span><span class="tr"><i style="width:${(100 * p).toFixed(1)}%"></i></span><span>${f(100 * p, 1)}%</span></div>`).join("")}</div>`;
      if (r.taps.length) h += `<table class="tbl mini"><thead><tr><th scope="col">Tap</th><th scope="col">Guess</th><th scope="col">p</th><th scope="col">Confidence</th></tr></thead><tbody>${r.taps.map((t, k) => `<tr${r.exitAt === k ? ' class="sel"' : ""}><td>${["25", "50", "75"][k]}</td><td>${ch(t.top)}</td><td>${f(t.p, 3)}</td><td>${f(t.conf, 3)}${r.exitAt === k ? " · exit" : ""}</td></tr>`).join("")}</tbody></table>`;
      if (r.halt != null) h += `<p class="note">Halting head: p(stop is right) = <b>${f(r.halt, 3)}</b> · verifier risk = <b>${f(r.ver, 3)}</b>${r.verAfter != null ? ` → ${f(r.verAfter, 3)} after the second pass` : ""}</p>`;
      if (r.experts.length) {
        h += `<p class="note">Experts chosen in each mixture-of-experts layer (rows: layers 4 to 100${r.passes === 2 ? ", loop layers twice" : ""}; brightness = routing weight):</p><canvas class="heat" id="lv-ex" role="img" aria-label="Expert choice per layer"></canvas>`;
      }
      dash.innerHTML = h;
      const cv = $("lv-ex"); if (cv) { const M = r.experts.map(e => { const row = new Array(E).fill(0); e.sel.forEach((s, k) => (row[s] = e.gw[k])); return row; }); X.heatmap(cv, M, { lw: 30, maxCell: 22, ch: 3, rowLabel: k => (r.experts[k].l % 25 === 0 && !r.experts[k].pass ? "L" + r.experts[k].l : ""), colLabel: e => "e" + (e + 1), scale: 1, colour: css("--k-moe") }); }
    }
    out.addEventListener("click", e => { const b = e.target.closest("button[data-i]"); if (b) show(+b.dataset.i); });
    out.addEventListener("keydown", e => { const b = e.target.closest("button[data-i]"); if (!b) return; const k = +b.dataset.i + (e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0); const nb = out.querySelector(`button[data-i="${k}"]`); if (nb && nb !== b) { nb.focus(); show(k); e.preventDefault(); } });
    $("lv-stop").onclick = () => (stop = true);
    $("lv-go").onclick = async () => {
      if (busy) return; busy = true; stop = false; rec = [];
      const key = $("lv-model").value, m = X.model(key), prompt = $("lv-prompt").value || "The weather in Rome is", th = +ex.value, T = +temp.value, adapt = $("lv-adapt").checked, rng = G.rng(7);
      let ids = Array.from(X.D.enc(prompt)); out.innerHTML = `<span class="prompt">${esc(prompt)}</span>`;
      const t0 = performance.now(); let layers = 0, two = 0;
      for (let i = 0; i < 60 && !stop; i++) {
        const r = step(m, ids.slice(-m.cfg.T), th, adapt), pick = sample(r.p, T, rng); r.pick = pick; rec.push(r); ids.push(pick);
        const L = m.cfg.L; layers += r.exitAt >= 0 ? [L / 4, L / 2, 3 * L / 4][r.exitAt] : L; two += r.passes === 2;
        const b = doc.createElement("button"); b.type = "button"; b.dataset.i = i; b.dataset.x = r.taps.length ? (r.exitAt >= 0 ? r.exitAt + 1 : 4) : 4; b.textContent = X.D.chars[pick]; if (r.passes === 2) b.classList.add("two");
        b.setAttribute("aria-label", `${X.D.chars[pick] === " " ? "space" : X.D.chars[pick]}, ${(100 * r.p[pick]).toFixed(0)} percent${r.passes === 2 ? ", second pass" : ""}`); out.appendChild(b);
        status.textContent = `${i + 1} characters · ${((performance.now() - t0) / (i + 1)).toFixed(0)} ms each`;
        if (i === 0) show(0);
        await new Promise(res => setTimeout(res, X.reduce() ? 0 : 30));
        if (X.D.chars[pick] === "\n" || (X.D.chars[pick] === "." && i > 12)) break;
      }
      const n = rec.length;
      $("lv-sum").textContent = n ? `${n} characters. ${m.cfg.f.taps ? `With early exit at ${th.toFixed(2)} the model would run ${(layers / n).toFixed(1)} of ${m.cfg.L} layers per character on average. ` : ""}${m.cfg.f.loop && adapt ? `The loop ran twice for ${two} of them.` : ""}` : "";
      show(n - 1); busy = false;
    };
  }

  // ------------------------------------------------------------------------------------------ train live, with faults
  function trainLive() {
    const status = $("tr-status"), log = $("tr-log"), rc = X.REC.runs.find(r => r.kind === "full" && r.seed === 0), K = X.data.kinds.full;
    let run = null, stop = false, poison = null, busy = false;
    function draw() {
      if (!run) return; const L = run.log;
      const recd = rc && rc.log ? rc.log.filter(r => r[0] <= run.s) : [];
      X.chart($("tr-chart"), [{ v: L.map(r => r.loss), x: L.map(r => r.s), colour: css("--k-global"), label: "yours", w: 1.5 }, { v: recd.map(r => r[1]), x: recd.map(r => r[0]), colour: css("--ink-2"), dash: [5, 4], dots: true, label: recd.length ? "record" : "" }], { xlabel: "step", h: 220 });
    }
    function events() { log.innerHTML = `<h4>Guard log</h4>` + (run.events.length ? `<ul>${run.events.map(e => `<li>step ${e.s}: ${e.kind === "nan" ? "the loss was NaN, so the step was skipped and the last good snapshot reloaded" : `loss ${f(e.loss, 3)} was over 1.5 × the moving average ${f(e.avg, 3)}: rolled back to the snapshot and skipped the batch`}</li>`).join("")}</ul>` : `<p class="note">No faults yet. Snapshots every ${run.every} steps.</p>`); }
    $("tr-stop").onclick = () => (stop = true);
    $("tr-spike").onclick = () => { poison = L => L * 4; status.textContent = "A spike will hit the next step."; };
    $("tr-nan").onclick = () => { poison = () => NaN; status.textContent = "A NaN will hit the next step."; };
    $("tr-go").onclick = async () => {
      if (busy) return; busy = true; stop = false;
      if (!run) { const m = new C.Model(Object.assign({ V: X.D.V }, K.cfg), 1); run = new C.Run(m, X.D, { B: X.data.run.B, steps: X.data.run.steps, lr: X.data.run.lr, seed: 0 }); }
      const t0 = performance.now(), until = run.s + 100;
      while (run.s < until && !stop) {
        const r = run.step(poison ? { poison } : {}); poison = null;
        if (r.skipped) events();
        if (run.s % 5 === 0) { draw(); status.textContent = `step ${run.s} · loss ${f(run.log.length ? run.log[run.log.length - 1].loss : NaN, 3)} · ${((performance.now() - t0) / 1000).toFixed(1)} s`; await new Promise(res => setTimeout(res, 0)); }
      }
      draw(); events(); busy = false;
    };
  }

  anatomy(); attention(); live(); trainLive();
})();
