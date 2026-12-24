/* Track E: latent attention. The lesson model's key and value weights are split by latent.js (an SVD done in the
   page), and the model answers with the rank-r weights, which give the same answers as caching r numbers per token
   per block (latent.py's generator checks that). The recorded curve comes from the build, which reran every answer. */
(function () {
  "use strict";
  const $ = s => document.querySelector(s), $$ = s => Array.from(document.querySelectorAll(s));
  const TB = window.TB, E = window.Engine, LT = window.LATENT, cfg = E.config, D = JSON.parse($("#lt-data").textContent);
  const css = k => getComputedStyle(document.documentElement).getPropertyValue(k).trim();
  const pct = v => Math.round(100 * v) + "%";
  const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
  const w = E.weights("aligned"), an = LT.analyse(w, cfg), R = D.ranks;
  const weights = {}, nw = r => weights[r] || (weights[r] = LT.withRank(w, cfg, an, r));
  const answers = {}, answer = (q, r) => { const k = r + "|" + q; return answers[k] ?? (answers[k] = TB.greedy(q, r == null ? {} : { weights: nw(r) }).text); };
  const canvas = (cv, Hh) => { const r = devicePixelRatio || 1, W = cv.clientWidth || 720; cv.width = W * r; cv.height = Hh * r; cv.style.height = Hh + "px"; const g = cv.getContext("2d"); g.setTransform(r, 0, 0, r, 0, 0); return [g, W]; };

  // ------------------------------------------------------------ singular values: the share each direction carries
  let rank = D.r0;
  function sv() {
    const [g, W] = canvas($("#lt-sv"), 240), n = cfg.d_model, pl = 44, pr = 12, pt = 14, pb = 30, Hh = 240;
    const X = i => pl + (i / n) * (W - pl - pr), Y = v => Hh - pb - v * (Hh - pt - pb), bw = (W - pl - pr) / n / 2 - 0.5;
    const ink2 = css("--ink-2"), line = css("--line"), cols = [css("--accent"), css("--neg")];
    g.font = `11px ${css("--mono")}`; g.fillStyle = ink2; g.strokeStyle = line; g.lineWidth = 1;
    [0, 0.25, 0.5, 0.75, 1].forEach(v => { g.beginPath(); g.moveTo(pl, Y(v)); g.lineTo(W - pr, Y(v)); g.stroke(); g.textAlign = "right"; g.textBaseline = "middle"; g.fillText(pct(v), pl - 6, Y(v)); });
    g.textAlign = "center"; g.textBaseline = "top"; [1, 16, 32, 48, 64].forEach(i => g.fillText(String(i), X(i - 0.5), Hh - pb + 6));
    an.forEach((a, l) => {
      const tot = a.sigma.reduce((s, x) => s + x * x, 0);
      g.fillStyle = cols[l];
      a.sigma.forEach((s, i) => { const v = (s * s) / tot; g.globalAlpha = i < rank ? 0.9 : 0.25; g.fillRect(X(i) + l * (bw + 0.5), Y(v), bw, Y(0) - Y(v)); });
      g.globalAlpha = 1; g.strokeStyle = cols[l]; g.lineWidth = 2; g.setLineDash(l ? [5, 3] : []); g.beginPath();
      let c = 0; a.sigma.forEach((s, i) => { c += (s * s) / tot; const x = X(i + 1); i ? g.lineTo(x, Y(c)) : g.moveTo(x, Y(c)); }); g.stroke(); g.setLineDash([]);
    });
    g.strokeStyle = css("--ink"); g.lineWidth = 1.5; g.beginPath(); g.moveTo(X(rank), pt); g.lineTo(X(rank), Y(0)); g.stroke();
    g.fillStyle = css("--ink"); g.textAlign = rank > 40 ? "right" : "left"; g.textBaseline = "top"; g.font = `600 12px ${css("--sans")}`;
    g.fillText(`r = ${rank}: keeps ${pct(LT.kept(an[0].sigma, rank))} and ${pct(LT.kept(an[1].sigma, rank))}`, X(rank) + (rank > 40 ? -6 : 6), Y(0.42));
    g.textAlign = "left"; g.font = `11px ${css("--sans")}`;
    ["block 0", "block 1 (dashed)"].forEach((s, l) => { g.fillStyle = cols[l]; g.fillRect(W - pr - 150, pt + 40 + l * 16, 10, 10); g.fillStyle = ink2; g.fillText(s, W - pr - 134, pt + 39 + l * 16); });
    TB.bars($("#lt-cache"), [{ label: "keys and values", v: D.kv, text: String(D.kv) }, { label: `latent, r = ${rank}`, v: rank, text: `${rank} (${pct(rank / D.kv)})` }], { max: D.kv });
  }

  // ------------------------------------------------------------ the picked questions, answered at rank r
  let job = 0;
  function list(box, rows, r, full, done) {
    const me = ++job, out = [];
    const draw = () => {
      box.innerHTML = rows.map((q, i) => {
        const a = out[i], same = a === full[i];
        return `<li class="${a == null ? "" : same ? "good" : "bad"}"><span class="rs-text"><span class="rs-q">${esc(q)}</span><br>${a == null ? "<span class=\"tk-mark\">writing…</span>" : esc(a)}</span>` +
          `<span class="tk-mark">${a == null ? "" : same ? "same" : "changed"}</span></li>`;
      }).join("");
    };
    draw();
    let i = 0;
    const go = () => { if (me !== job) return; out[i] = answer(rows[i], r); i++; draw(); if (i < rows.length) setTimeout(go, 0); else if (done) done(out); };
    setTimeout(go, 30);
  }
  const P = D.pick.map(p => p.q), PF = D.pick.map(p => p.full);
  function pic() {
    $("#lt-cap").textContent = `Writing ${P.length} answers with a cache of ${rank} numbers per token per block…`;
    list($("#lt-ans"), P, rank, PF, out => {
      const n = out.filter((a, i) => a === PF[i]).length;
      $("#lt-cap").textContent = `Rank ${rank}: ${n} of ${P.length} answers unchanged, with ${pct(rank / D.kv)} of the cache. On all ${D.n} test questions the build counted ${D.same[rank]} unchanged.`;
    });
  }
  function setRank(r) { rank = r; $$("#lt-r button").forEach(b => b.setAttribute("aria-pressed", String(+b.dataset.r === r))); sv(); pic(); }
  $("#lt-r").addEventListener("click", e => { const b = e.target.closest("button[data-r]"); if (b) setRank(+b.dataset.r); });
  PLAY.bind($("#lt-play"), { n: R.length, ms: 2600, step: k => setRank(R[k]) });

  // ------------------------------------------------------------ recorded: unchanged answers against rank
  function curve() {
    const [g, W] = canvas($("#lt-curve"), 240), pl = 44, pr = 12, pt = 14, pb = 30, Hh = 240, lo = 0, hi = 64;
    const X = r => pl + ((r - lo) / (hi - lo)) * (W - pl - pr), Y = v => Hh - pb - v * (Hh - pt - pb);
    g.font = `11px ${css("--mono")}`; g.fillStyle = css("--ink-2"); g.strokeStyle = css("--line"); g.lineWidth = 1;
    [0, 0.25, 0.5, 0.75, 1].forEach(v => { g.beginPath(); g.moveTo(pl, Y(v)); g.lineTo(W - pr, Y(v)); g.stroke(); g.textAlign = "right"; g.textBaseline = "middle"; g.fillText(pct(v), pl - 6, Y(v)); });
    g.textAlign = "center"; g.textBaseline = "top"; R.forEach(r => g.fillText(String(r), X(r), Hh - pb + 6));
    const lines = [{ pts: R.map(r => D.same[r] / D.n), col: "--ink", dash: [] }, { pts: D.kept.map(k => k[0]), col: "--accent", dash: [5, 3] }, { pts: D.kept.map(k => k[1]), col: "--neg", dash: [2, 3] }];
    lines.forEach(l => {
      g.strokeStyle = g.fillStyle = css(l.col); g.lineWidth = 2.2; g.setLineDash(l.dash); g.beginPath();
      R.forEach((r, i) => (i ? g.lineTo(X(r), Y(l.pts[i])) : g.moveTo(X(r), Y(l.pts[i])))); g.stroke(); g.setLineDash([]);
      R.forEach((r, i) => { g.beginPath(); g.arc(X(r), Y(l.pts[i]), 2.6, 0, 7); g.fill(); });
    });
    g.textAlign = "left"; g.textBaseline = "top"; g.font = `11px ${css("--sans")}`;
    [["answers unchanged", "--ink"], ["size kept, block 0", "--accent"], ["size kept, block 1", "--neg"]].forEach(([s, c], i) => { g.fillStyle = css(c); g.fillRect(pl + 8, Y(0.5) + i * 16, 10, 3); g.fillStyle = css("--ink-2"); g.fillText(s, pl + 24, Y(0.5) - 5 + i * 16); });
  }

  // ------------------------------------------------------------ try it: the reader's own question
  let tyR = 16, tyJob = 0;
  function tryIt() {
    const q = $("#ty-q").value.trim();
    if (!q) { $("#ty-note").textContent = "Type a question first."; return; }
    $("#ty-note").textContent = "Answering twice in your browser…";
    const me = ++tyJob, box = $("#ty-ans");
    box.innerHTML = `<li><span class="rs-text">writing…</span></li>`;
    setTimeout(() => {
      if (me !== tyJob) return;
      const f = answer(q, null), l = answer(q, tyR), same = f === l;
      box.innerHTML = `<li><span class="rs-text"><span class="rs-q">full keys and values (${D.kv} per block)</span><br>${esc(f)}</span></li>` +
        `<li class="${same ? "good" : "bad"}"><span class="rs-text"><span class="rs-q">latent, r = ${tyR}</span><br>${esc(l)}</span><span class="tk-mark">${same ? "same" : "changed"}</span></li>`;
      $("#ty-note").textContent = `The latent cache holds ${tyR * D.L} numbers per token across both blocks instead of ${D.kv * D.L}.`;
    }, 30);
  }
  $("#ty-form").addEventListener("submit", e => { e.preventDefault(); tryIt(); });
  $("#ty-r").addEventListener("click", e => { const b = e.target.closest("button[data-r]"); if (!b) return; $$("#ty-r button").forEach(x => x.setAttribute("aria-pressed", String(x === b))); tyR = +b.dataset.r; tryIt(); });

  const redraw = () => { sv(); curve(); };
  if (TB.onTheme) TB.onTheme(redraw);
  addEventListener("resize", redraw);
  sv(); curve(); pic();
  setTimeout(tryIt, 600);
})();
