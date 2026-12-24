/* Track E: look inside. Causal tracing rerun live with TB.forward's patch option (one forward pass per cell, drawn as
   it goes), the sparse autoencoder from docs/inside.js applied to block 1's neuron outputs, the by-hand patch
   rechecked against the Python record, and patches and features of the reader's own choosing. */
(function () {
  "use strict";
  const $ = s => document.querySelector(s), $$ = s => Array.from(document.querySelectorAll(s));
  const TB = window.TB, E = window.Engine, I = window.INSIDE, D = E.config.d_model, L = E.config.n_layers;
  const css = k => getComputedStyle(document.documentElement).getPropertyValue(k).trim();
  const pc = v => Math.round(100 * v) + "%";
  const plain = s => TB.show(s).replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/&amp;/g, "&").replace(/&quot;/g, '"');
  TB.load();

  // ------------------------------------------------------------ one city pair: the clean run, the corrupt run, patches
  const text = c => E.encode(E.formatPrompt(`What is ${c} like in summer?`) + ` In summer ${c} is usually`);
  const pairs = {};
  function pair(i) {
    if (pairs[i]) return pairs[i];
    const p = I.trace.pairs[i], ia = text(p.clean), ib = text(p.corrupt), ta = E.encode(p.clean_word)[0], tb = E.encode(p.corrupt_word)[0];
    const C = {}, ra = TB.forward(ia, { cache: C }), rb = TB.forward(ib);
    const dc = ra.logits[ta] - ra.logits[tb], dd = rb.logits[ta] - rb.logits[tb];
    const patch = (kind, layer, pos) => TB.forward(ib, { patch: { kind, layer, pos, vec: C[kind][layer].slice(pos * D, pos * D + D) } });
    const rec = r => (r.logits[ta] - r.logits[tb] - dd) / (dc - dd + 1e-9);
    return (pairs[i] = { p, ia, ib, ta, tb, ra, rb, patch, rec, pieces: ib.map(id => E.piece(id)) });
  }
  const rowsOf = v => v === "resid" ? L + 1 : L;
  const rowName = (v, l) => v === "resid" ? (l < L ? `entering block ${l}` : "entering output") : `block ${l} ${v === "attn" ? "attention" : "MLP"}`;

  // ------------------------------------------------------------ picture 1: the trace, cell by cell
  let pi = 0, view = "resid", grid = null;
  function compute(k) {                       // fill cells 0..k-1 of the grid (row-major), computing what is missing
    const P = pair(pi), T = P.ib.length;
    if (!grid) grid = Array.from({ length: rowsOf(view) }, () => new Array(T).fill(null));
    for (let c = 0; c < k; c++) { const l = Math.floor(c / T), t = c % T; if (grid[l][t] === null) grid[l][t] = P.rec(P.patch(view, l, t)); }
  }
  function draw(k) {
    const P = pair(pi), T = P.ib.length, R = rowsOf(view);
    compute(k);
    const cv = $("#tr"), r = devicePixelRatio || 1, W = cv.clientWidth || 720, narrow = W < 560;
    const lab = narrow ? 76 : 128, head = narrow ? 64 : 76, ch = narrow ? 26 : 30, Hh = head + R * ch + 4, cw = (W - lab - (narrow ? 22 : 40)) / T;
    cv.width = W * r; cv.height = Hh * r; cv.style.height = Hh + "px";
    const g = cv.getContext("2d"); g.setTransform(r, 0, 0, r, 0, 0); g.clearRect(0, 0, W, Hh);
    const pos = css("--pos"), neg = css("--neg"), ink = css("--ink"), ink2 = css("--ink-2"), blank = css("--surface-2"), paper = css("--surface"), mono = css("--mono");
    g.textBaseline = "middle";
    P.pieces.forEach((s, t) => {                                          // column heads, turned so long tokens fit
      g.save(); g.translate(lab + (t + 0.5) * cw + 3, head - 4); g.rotate(-Math.PI / 3);
      g.font = `${t === 4 || t === 12 ? 650 : 400} ${narrow ? 10 : 11}px ${mono}`; g.fillStyle = t === 4 || t === 12 ? ink : ink2;
      g.fillText(plain(s).slice(0, narrow ? 8 : 12), 0, 0); g.restore();
    });
    for (let l = 0; l < R; l++) {
      const y = head + l * ch;
      g.font = `${narrow ? 10 : 11.5}px ${mono}`; g.fillStyle = ink2; g.textAlign = "right"; g.fillText(narrow ? rowName(view, l).replace("entering ", "into ").replace("attention", "att") : rowName(view, l), lab - 6, y + ch / 2); g.textAlign = "left";
      for (let t = 0; t < T; t++) {
        const v = l * T + t < k ? grid[l][t] : null, x = lab + t * cw;
        if (v === null) { g.fillStyle = blank; g.fillRect(x + 1, y + 1, cw - 2, ch - 2); continue; }
        g.fillStyle = paper; g.fillRect(x + 1, y + 1, cw - 2, ch - 2);
        g.globalAlpha = Math.min(1, 0.06 + Math.abs(v)); g.fillStyle = v >= 0 ? pos : neg; g.fillRect(x + 1, y + 1, cw - 2, ch - 2); g.globalAlpha = 1;
        if (cw >= 22) { g.font = `${narrow ? 9.5 : 11}px ${mono}`; g.textAlign = "center"; g.fillStyle = Math.abs(v) > 0.5 ? paper : ink; g.fillText(String(Math.round(v * 100)), x + cw / 2, y + ch / 2); g.textAlign = "left"; }
      }
    }
    const done = Math.min(k, R * T);
    if (done > 0 && done < R * T) { const l = Math.floor((done - 1) / T), t = (done - 1) % T; g.strokeStyle = ink; g.lineWidth = 2; g.strokeRect(lab + t * cw + 1, head + l * ch + 1, cw - 2, ch - 2); }
    const p = P.p, cw0 = plain(p.clean_word).trim(), xw = plain(p.corrupt_word).trim();
    if (done >= R * T) {
      let best = [0, 0]; grid.forEach((row, l) => row.forEach((v, t) => { if (v > grid[best[0]][best[1]]) best = [l, t]; }));
      const lastRow = grid[R - 1], lt = T - 1;
      $("#tr-cap").innerHTML = `${p.clean} into ${p.corrupt}, all ${R * T} patches. The strongest: ${rowName(view, best[0])} at ${TB.show(P.pieces[best[1]])}, ${pc(grid[best[0]][best[1]])} of “${TB.show(cw0)}” comes back. ` +
        (view === "resid" ? `Read top to bottom: the fact starts on the city tokens (bold), then moves to the last position, ${TB.show(P.pieces[lt])}.` : `At the last position this row gives ${pc(lastRow[lt])}.`);
    } else if (done > 0) {
      const l = Math.floor((done - 1) / T), t = (done - 1) % T;
      $("#tr-cap").innerHTML = `Patch ${done} of ${R * T}: ${rowName(view, l)} at ${TB.show(P.pieces[t])} → ${pc(grid[l][t])} of “${TB.show(cw0)}” instead of “${TB.show(xw)}”.`;
    } else $("#tr-cap").innerHTML = `Press Play to patch each of the ${R * T} places in turn.`;
  }
  const full = () => rowsOf(view) * pair(pi).ib.length;
  PLAY.bind($("#tr-play"), { get n() { return full() + 1; }, ms: 70, step: k => { if (k === 0) grid = null; draw(k); }, end: () => draw(full()) });
  $("#tr-pair").addEventListener("change", e => { pi = +e.target.value; grid = null; draw(full()); });
  $$("#tr-view [data-v]").forEach(b => b.addEventListener("click", () => {
    view = b.dataset.v; $$("#tr-view [data-v]").forEach(x => x.setAttribute("aria-pressed", String(x === b))); grid = null; draw(full());
  }));

  // ------------------------------------------------------------ the sparse autoencoder (docs/inside.js, float16)
  function f16(b64) {
    const bin = atob(b64), u = new Uint16Array(bin.length / 2);
    for (let i = 0; i < u.length; i++) u[i] = bin.charCodeAt(2 * i) | (bin.charCodeAt(2 * i + 1) << 8);
    return Float32Array.from(u, h => { const s = h >> 15 ? -1 : 1, e = (h >> 10) & 31, m = h & 1023; return e === 0 ? s * 2 ** -14 * (m / 1024) : e === 31 ? (m ? NaN : s * Infinity) : s * 2 ** (e - 15) * (1 + m / 1024); });
  }
  const WE = f16(I.W_enc), BE = f16(I.b_enc), BD = f16(I.b_dec), FM = I.m, FD = I.d;
  const CAT = {}; Object.entries(I.concepts).forEach(([c, list]) => list.forEach(x => { CAT[x.id] = c; }));
  const label = k => I.features[k].label.trim() || "a space";
  function encode(h) {
    const f = new Float64Array(FM);
    for (let k = 0; k < FM; k++) { let s = BE[k]; for (let j = 0; j < FD; j++) s += (h[j] / I.scale - BD[j]) * WE[j * FM + k]; f[k] = s > 0 ? s : 0; }
    return f;
  }
  function neuronsOf(ids) { const acts = []; TB.forward(ids, { acts }); return acts[I.layer]; }

  let S = null, si = 0;
  function saeSetup() {
    const ids = TB.tr.ids, A = neuronsOf(ids);
    S = { ids, pieces: ids.map(i => E.piece(i)), A, F: ids.map((_, t) => encode(A.subarray(t * FD, (t + 1) * FD))) };
    const concept = t => { const f = S.F[t]; let b = 0; for (let k = 1; k < FM; k++) if (f[k] > f[b]) b = k; return f[b] > 0 && CAT[b]; };
    const name = S.pieces.findIndex((p, t) => /^ ?[A-Z]/.test(p) && concept(t)), any = S.pieces.findIndex((_, t) => concept(t));
    si = name >= 0 ? name : any >= 0 ? any : ids.length - 1;
    $("#sae-toks").innerHTML = `<span class="seg-l">Token</span>` + S.pieces.map((p, k) => `<button type="button" class="chip" data-t="${k}" aria-pressed="${k === si}">${TB.show(p)}</button>`).join("");
    $$("#sae-toks [data-t]").forEach(b => b.addEventListener("click", () => { si = +b.dataset.t; $$("#sae-toks [data-t]").forEach(x => x.setAttribute("aria-pressed", String(x === b))); sae(); }));
  }
  function sae() {
    const h = S.A.subarray(si * FD, (si + 1) * FD), f = S.F[si];
    const cv = $("#sae"), r = devicePixelRatio || 1, W = cv.clientWidth || 720, Hh = 250;
    cv.width = W * r; cv.height = Hh * r; cv.style.height = Hh + "px";
    const g = cv.getContext("2d"); g.setTransform(r, 0, 0, r, 0, 0); g.clearRect(0, 0, W, Hh);
    const pos = css("--pos"), neg = css("--neg"), ink = css("--ink"), ink2 = css("--ink-2"), line = css("--line"), mono = css("--mono");
    g.font = `11px ${mono}`; g.textBaseline = "alphabetic";
    const band = (y0, hgt, vals, n, col, title) => {
      const mx = Math.max(1e-9, ...Array.from(vals, Math.abs)), mid = y0 + hgt * 0.75, bw = W / n;
      g.fillStyle = ink2; g.fillText(title, 0, y0 + 10);
      g.strokeStyle = line; g.lineWidth = 1; g.beginPath(); g.moveTo(0, mid); g.lineTo(W, mid); g.stroke();
      for (let j = 0; j < n; j++) { const v = vals[j]; if (!v) continue; const hh = v / mx * (hgt * 0.6); g.fillStyle = v >= 0 ? col : neg; g.fillRect(j * bw, mid - Math.max(hh, 0), Math.max(1, bw - (bw > 2 ? 0.5 : 0)), Math.abs(hh) || 1); }
      return { mx, mid, bw };
    };
    const onN = Array.from(h).filter(v => v > 0.05).length, onF = Array.from(f).filter(v => v > 0).length;
    band(0, 100, h, FD, pos, `${FD} neurons: ${onN} above 0.05`);
    const b = band(116, 120, f, FM, css("--a-code"), `${FM} features: ${onF} active`);
    const best = Array.from(f.keys()).sort((a, c) => f[c] - f[a]).slice(0, 3).filter(k => f[k] > 0);
    g.fillStyle = ink; g.font = `600 11px ${mono}`;
    best.forEach((k, i) => { const x = Math.min(W - 120, Math.max(0, k * b.bw - 20)), y = b.mid - f[k] / b.mx * 72 - 6 - (i % 2) * 12; g.fillText(`#${k} ${plain(label(k)).slice(0, 12)}`, x, Math.max(140, y)); });
    $("#sae-cap").innerHTML = `${TB.show(S.pieces[si])}: ${onN} of ${FD} neurons give more than 0.05, but only ${onF} of ${FM} features fire. The strongest: ${best.map(k => `feature ${k} (“${TB.show(label(k))}”${CAT[k] ? `, ${CAT[k]}` : ""}, ${TB.fmt(f[k])})`).join(", ") || "none"}.`;
  }

  // ------------------------------------------------------------ by hand: the worked patch, rechecked
  function hand() {
    const P = pair(0), T = P.ib.length, got = P.rec(P.patch("resid", 1, T - 1)), want = I.trace.pairs[0].resid[1][T - 1];
    const gap = Math.abs(got - want);
    $("#hand-ok").innerHTML = gap < 1e-5 ? `${TB.tick}<span>Your browser reran this patch: ${got.toFixed(3)}, the Python record says ${want.toFixed(3)} (gap ${gap.toExponential(1)}).</span>`
      : `<span>Your browser got ${got.toFixed(3)}, the Python record ${want.toFixed(3)}.</span>`;
  }

  // ------------------------------------------------------------ try it: one patch of your choice, features on your text
  function posOptions() {
    const P = pair(+$("#pt-pair").value), keep = $("#pt-pos").value;
    $("#pt-pos").innerHTML = P.pieces.map((s, t) => `<option value="${t}">${t + 1}: ${TB.show(s)}</option>`).join("");
    $("#pt-pos").value = keep !== "" && +keep < P.pieces.length ? keep : String(P.pieces.length - 1);
  }
  function tryPatch() {
    const P = pair(+$("#pt-pair").value), [kind, l] = $("#pt-kind").value.split("."), t = +$("#pt-pos").value;
    const r = P.patch(kind, +l, t), v = P.rec(r), cw = plain(P.p.clean_word), xw = plain(P.p.corrupt_word);
    const ids = Array.from(new Set([P.ta, P.tb, ...r.top.slice(0, 3).map(x => x.id)])).slice(0, 5);
    TB.bars($("#pt-bars"), ids.map(id => ({ label: TB.show(E.piece(id)), v: r.probs[id], ghost: P.rb.probs[id], text: TB.pct(r.probs[id]) })), { max: 1 });
    $("#pt-note").innerHTML = `Pasting ${P.p.clean}'s ${rowName(kind, +l)} at ${TB.show(P.pieces[t])} into the ${P.p.corrupt} run: “${TB.show(cw.trim())}” ${TB.pct(P.rb.probs[P.ta])} → ${TB.pct(r.probs[P.ta])}, “${TB.show(xw.trim())}” ${TB.pct(P.rb.probs[P.tb])} → ${TB.pct(r.probs[P.tb])}. ${pc(v)} of the gap between the two runs is recovered.`;
  }
  ["#pt-kind", "#pt-pos"].forEach(s => $(s).addEventListener("change", tryPatch));
  $("#pt-pair").addEventListener("change", () => { posOptions(); tryPatch(); });

  function features() {
    const ids = E.encode($("#ft-in").value).slice(-E.config.context_length), A = neuronsOf(ids);
    $("#ft-toks").innerHTML = ids.map((id, t) => {
      const f = encode(A.subarray(t * FD, (t + 1) * FD)), best = Array.from(f.keys()).sort((a, c) => f[c] - f[a]).slice(0, 3).filter(k => f[k] > 0);
      return `<div class="ins-tok"><b>${TB.show(E.piece(id))}</b>${best.map(k => `<span>${CAT[k] ? `<em>${CAT[k]}</em> ` : ""}#${k} “${TB.show(label(k))}” ${f[k].toFixed(1)}</span>`).join("") || "<span>none</span>"}</div>`;
    }).join("");
  }
  $("#ft-form").addEventListener("submit", e => { e.preventDefault(); features(); });

  TB.onTheme(() => { draw(full()); sae(); });
  addEventListener("resize", () => { draw(full()); sae(); });
  draw(full()); saeSetup(); sae(); hand(); posOptions(); tryPatch(); features();
})();
