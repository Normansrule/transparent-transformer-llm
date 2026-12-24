/* Track D, stage 3: embedding. The token rows, position rows and their sum as heat maps (from the trace), a map of
   all 768 token rows (Engine.tokenMap, two principal components), worked steps, and nearest neighbours. */
(function () {
  "use strict";
  const $ = s => document.querySelector(s), TB = window.TB, E = window.Engine, I = window.Inspector, css = k => getComputedStyle(document.documentElement).getPropertyValue(k).trim();
  TB.load();

  function block(id, title) {
    const op = TB.tr.byId[id], b = document.createElement("button");
    b.type = "button"; b.className = "emb-b";
    b.setAttribute("aria-label", `${op.label}, ${op.shape.join(" by ")}: open in the Tensor Inspector`);
    const cv = document.createElement("canvas"); I.heat(cv, op);
    b.innerHTML = `<span class="emb-t">${title}</span>`; b.append(cv);
    b.insertAdjacentHTML("beforeend", `<span class="emb-s">${op.shape.join(" × ")}</span>`);
    b.addEventListener("click", () => TB.inspect(id, b));
    return b;
  }
  function picture() {
    const box = $("#emb"); box.innerHTML = "";
    const lbl = document.createElement("div"); lbl.className = "emb-l"; lbl.setAttribute("aria-hidden", "true");
    lbl.innerHTML = `<span class="emb-t">&nbsp;</span>` + TB.tr.pieces.map(p => `<span>${TB.show(p)}</span>`).join("");
    lbl.style.setProperty("--rows", TB.tr.T);
    box.append(lbl, block("tok_emb", "token rows e"), op("+"), block("pos_emb", "position rows p"), op("="), block("x0", "stream x⁽⁰⁾"));
    box.style.setProperty("--rows", TB.tr.T);
    map();
  }
  const op = s => { const d = document.createElement("span"); d.className = "emb-op"; d.textContent = s; d.setAttribute("aria-hidden", "true"); return d; };

  let pts = null;
  function map(focus) {
    const cv = $("#tmap"), r = devicePixelRatio || 1, W = cv.clientWidth || 720, H = Math.round(W * 0.58);
    cv.width = W * r; cv.height = H * r; cv.style.height = H + "px";
    const g = cv.getContext("2d"); g.setTransform(r, 0, 0, r, 0, 0);
    pts = pts || E.tokenMap();
    // the three special tokens sit far from everything else; leave them out and scale to the middle 98% of tokens
    const sp = new Set(["<|user|>", "<|assistant|>", "<|end|>"].map(t => E.encode(t)[0])), keep = pts.map((p, id) => id).filter(id => !sp.has(id));
    const q = (a, f) => { const s = a.slice().sort((u, v) => u - v); return s[Math.floor(f * (s.length - 1))]; };
    const xs = keep.map(id => pts[id][0]), ys = keep.map(id => pts[id][1]), x0 = q(xs, 0.01), x1 = q(xs, 0.99), y0 = q(ys, 0.01), y1 = q(ys, 0.99), pad = 28;
    const cl = v => Math.max(0, Math.min(1, v)), X = v => pad + cl((v - x0) / (x1 - x0)) * (W - 2 * pad), Y = v => H - pad - cl((v - y0) / (y1 - y0)) * (H - 2 * pad);
    g.clearRect(0, 0, W, H);
    g.fillStyle = css("--line-strong"); g.globalAlpha = 0.55;
    keep.forEach(id => { const p = pts[id]; g.beginPath(); g.arc(X(p[0]), Y(p[1]), 2, 0, 7); g.fill(); });
    g.globalAlpha = 1; g.font = `500 12px ${css("--mono")}`;
    const seen = new Set();
    TB.tr.ids.forEach(id => {
      if (seen.has(id) || sp.has(id)) return; seen.add(id);
      const x = X(pts[id][0]), y = Y(pts[id][1]);
      g.fillStyle = css("--accent"); g.beginPath(); g.arc(x, y, 4.5, 0, 7); g.fill();
      g.fillStyle = css("--ink"); g.fillText(E.piece(id).replace(/ /g, "␣"), Math.min(x + 7, W - 80), y - 6);
    });
    if (focus === undefined || sp.has(focus)) return;
    const fx = X(pts[focus][0]), fy = Y(pts[focus][1]);
    g.strokeStyle = css("--pos"); g.lineWidth = 1.5;
    near(focus).forEach(n => {
      const nx = X(pts[n.id][0]), ny = Y(pts[n.id][1]);
      g.beginPath(); g.moveTo(fx, fy); g.lineTo(nx, ny); g.stroke();
      g.fillStyle = css("--pos"); g.beginPath(); g.arc(nx, ny, 3.5, 0, 7); g.fill();
      g.fillStyle = css("--ink"); g.fillText(E.piece(n.id).replace(/ /g, "␣"), Math.min(nx + 6, W - 80), ny + 14);
    });
    g.lineWidth = 2.5; g.beginPath(); g.arc(fx, fy, 9, 0, 7); g.stroke();
  }
  const near = id => { if (/^<\|.*\|>$/.test(E.piece(id))) return []; const r = E.neighbours(E.piece(id), 3); return r.ids.length === 1 && r.ids[0] === id ? r.list.slice(0, 3) : []; };

  // ---------------------------------------------------------------- Play the lookup: one token row at a time
  const rgbOf = hex => { const h = hex.replace("#", ""), f = h.length === 3 ? h.split("").map(c => c + c).join("") : h; return [0, 2, 4].map(i => parseInt(f.slice(i, i + 2), 16)); };
  let cur = 1e9;
  function look(k) {
    cur = k;
    const tr = TB.tr, T = tr.T, D = E.D, tok = tr.byId.tok_emb.data, pos = tr.byId.pos_emb.data, x0 = tr.byId.x0.data;
    const cv = $("#look"), r = devicePixelRatio || 1, W = cv.clientWidth || 720, lw = Math.min(150, W * 0.3), cw = (W - lw - 8) / D;
    const rh = Math.max(8, Math.min(14, 150 / T)), top = 3 * 26 + 22, H = top + T * rh + 6;
    cv.width = W * r; cv.height = H * r; cv.style.height = H + "px";
    const g = cv.getContext("2d"); g.setTransform(r, 0, 0, r, 0, 0); g.clearRect(0, 0, W, H);
    let m = 0; for (let j = 0; j < T * D; j++) m = Math.max(m, Math.abs(x0[j]), Math.abs(tok[j]), Math.abs(pos[j]));
    const bg = rgbOf(css("--surface")), P = rgbOf(css("--pos")), N = rgbOf(css("--neg"));
    const col = v => { const a = Math.min(1, Math.abs(v) / m), c = v >= 0 ? P : N; return `rgb(${c.map((x, i) => Math.round(bg[i] + (x - bg[i]) * a)).join(",")})`; };
    const strip = (arr, row, y, h) => { for (let j = 0; j < D; j++) { g.fillStyle = col(arr[row * D + j]); g.fillRect(lw + j * cw, y, Math.ceil(cw), h); } };
    const i = Math.min(k, T - 1), id = tr.ids[i], ink = css("--ink"), ink2 = css("--ink-2");
    g.font = `12px ${css("--mono")}`; g.textBaseline = "middle"; g.textAlign = "left";
    [["row " + id + " of W_E", tok], ["+ row " + i + " of W_P", pos], ["= stream row " + i, x0]].forEach(([lab, arr], j) => {
      g.fillStyle = j === 2 ? ink : ink2; g.fillText(lab, 0, 9 + j * 26); strip(arr, i, j * 26, 18);
    });
    g.fillStyle = ink2; g.fillText("the stream so far", 0, top - 6);
    for (let t = 0; t <= i; t++) {
      const y = top + t * rh;
      g.fillStyle = t === i ? ink : ink2; g.fillText(tr.pieces[t].replace(/ /g, "␣").slice(0, 16), 0, y + rh / 2); strip(x0, t, y, rh - 1);
    }
    g.strokeStyle = ink; g.lineWidth = 1.5; g.strokeRect(lw - 1, top + i * rh - 1, D * cw + 2, rh + 1);
    map(id);
    let gap = 0; for (let t = 0; t <= i; t++) for (let j = 0; j < D; j++) gap = Math.max(gap, Math.abs(tok[t * D + j] + pos[t * D + j] - x0[t * D + j]));
    const nb = near(id).map(n => TB.show(n.piece)).join(", ");
    $("#look-cap").innerHTML = `Token ${i + 1} of ${T}, ${TB.show(tr.pieces[i])} (id ${id}): row ${id} of the token table plus row ${i} of the position table.` +
      (nb ? ` Nearest rows: ${nb}.` : /^<\|/.test(tr.pieces[i]) ? " A special marker, left off the map." : "") + (i === T - 1 ? ` All ${T} stream rows equal token row plus position row (largest gap ${gap.toExponential(1)}).` : "");
  }
  PLAY.bind($("#look-play"), { get n() { return TB.tr.T; }, ms: 700, step: k => look(k), end: () => look(1e9) });

  function hand() {
    const r = TB.hand($("#hand"), ["tok_emb", "pos_emb", "x0"]);
    $("#hand-ok").innerHTML = `${TB.tick}<span>Every worked value matches the model's own tensor (largest gap ${r.worst.toExponential(1)}).</span>`;
  }

  const EX = [" Paris", " London", " sunny", " cold", " weather", " rain"];
  function nb(w) {
    const r = E.neighbours(w, 8);
    if (r.ids.length !== 1) {
      $("#nb-out").innerHTML = "";
      $("#nb-note").textContent = `${JSON.stringify(w)} is ${r.ids.length} tokens (${r.pieces.map(p => JSON.stringify(p)).join(" + ")}), so it has no single row. Try a word with its leading space, such as " cloudy".`;
      return;
    }
    TB.bars($("#nb-out"), r.list.map(x => ({ label: TB.show(x.piece), v: x.sim, text: x.sim.toFixed(3) })), { max: 1 });
    $("#nb-note").textContent = `Token ${r.ids[0]}. Similarities come from the 64 numbers of each row alone. Not every list makes sense to a person: try " rain", whose closest rows are pieces like "the" and "ond". The table was shaped only by predicting the next token, not by meaning.`;
  }
  $("#nb-pick").innerHTML = EX.map(w => `<button type="button" class="chip" data-w="${w}" aria-pressed="${w === " Paris"}">${TB.show(w)}</button>`).join("");
  $("#nb-pick").addEventListener("click", e => {
    const b = e.target.closest("button"); if (!b) return;
    $("#nb-pick").querySelectorAll("button").forEach(x => x.setAttribute("aria-pressed", String(x === b)));
    $("#nb-in").value = b.dataset.w; nb(b.dataset.w);
  });
  $("#nb-in").addEventListener("input", e => { if (e.target.value) nb(e.target.value); });

  TB.own(() => { picture(); hand(); look(1e9); });
  TB.onTheme(() => { picture(); hand(); look(cur); });
  addEventListener("resize", () => look(cur));
  picture(); hand(); nb(" Paris"); look(1e9);
})();
