/* Track A, stage 1: vectors. The picture draws two token rows and their products; the try angle finds a word's
   nearest tokens by cosine similarity (Engine.neighbours). All from the lesson model's weights. */
(function () {
  "use strict";
  const $ = s => document.querySelector(s), $$ = s => Array.from(document.querySelectorAll(s));
  const TB = window.TB, E = window.Engine, css = k => getComputedStyle(document.documentElement).getPropertyValue(k).trim();
  const Wt = E.weights("aligned")["embed.tok"], D = E.config.d_model;
  const vec = w => { const r = E.encode(w); return r.length === 1 ? Array.from(Wt.subarray(r[0] * D, r[0] * D + D)) : null; };
  const esc = s => s.replace(/[&<>]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" })[c]);
  const dot = (u, v) => u.reduce((s, a, i) => s + a * v[i], 0), len = u => Math.sqrt(dot(u, u)), f = (v, d = 3) => v.toFixed(d);
  function fit(cv, ratio) {
    const r = devicePixelRatio || 1, Wd = cv.clientWidth || cv.width, H = Math.round(Wd * ratio);
    cv.width = Wd * r; cv.height = H * r; cv.style.height = H + "px";
    const g = cv.getContext("2d"); g.setTransform(r, 0, 0, r, 0, 0); g.clearRect(0, 0, Wd, H); return { g, W: Wd, H };
  }
  const sunny = vec(" sunny");
  let other = " cloudy", upto = D;
  function picture() {
    const v = vec(other), p = sunny.map((a, i) => a * v[i]), { g, W, H } = fit($("#vec"), 0.42), L = 70, bw = (W - L - 8) / D, rh = H / 3;
    const rows = [["sunny", sunny], [other.trim(), v], ["products", p]], mx = Math.max(...sunny.map(Math.abs), ...v.map(Math.abs));
    g.font = `12px ${css("--mono")}`;
    rows.forEach(([name, r], k) => {
      const y0 = k * rh + rh / 2, sc = (rh / 2 - 6) / (k === 2 ? Math.max(...p.map(Math.abs)) : mx);
      g.strokeStyle = css("--line"); g.beginPath(); g.moveTo(L, y0); g.lineTo(W - 8, y0); g.stroke();
      g.fillStyle = css("--ink-2"); g.fillText(name, 4, y0 + 4);
      r.forEach((x, i) => { g.globalAlpha = k === 2 && i >= upto ? 0.18 : 1; g.fillStyle = css(x >= 0 ? "--accent" : "--a-hand"); const h = x * sc; g.fillRect(L + i * bw + 1, h >= 0 ? y0 - h : y0, Math.max(1, bw - 2), Math.abs(h)); });
    });
    g.globalAlpha = 1;
    if (upto < D) { const run = p.slice(0, upto).reduce((a, b) => a + b, 0); g.fillStyle = css("--ink"); g.fillText(`running sum ${f(run)}`, Math.min(W - 150, L + upto * bw + 4), 2 * rh + 16); $("#vec-cap").textContent = `Adding the products one by one: the first ${upto} of ${D} add to ${f(run)}.`; return; }
    const d = dot(sunny, v);
    $("#vec-cap").textContent = `sunny · ${other.trim()} = ${f(d)} (sum of the ${D} products). Lengths ${f(len(sunny))} and ${f(len(v))}; cosine similarity ${f(d / (len(sunny) * len(v)))}.`;
  }
  $$("[data-w]").forEach(b => b.addEventListener("click", () => { other = b.dataset.w; $$("[data-w]").forEach(o => o.setAttribute("aria-pressed", o === b)); picture(); }));
  PLAY.bind($("#vec-play"), { n: D, ms: 70, step: k => { upto = k + 1; picture(); }, end: () => { upto = D; picture(); } });
  const c = vec(" cloudy");
  $("#hand-ok").innerHTML = `${TB.tick}<span>Recomputed in your browser: sunny · cloudy = ${dot(sunny, c).toFixed(9)}.</span>`;

  function neighbours(e) {
    if (e) e.preventDefault();
    const w = $("#nb-in").value, r = E.neighbours(w, 8);
    if (!r.list.length) { $("#nb-cap").textContent = `"${w}" is ${r.ids.length} tokens for this model (${r.pieces.map(p => JSON.stringify(p)).join(" + ")}), so it has no single row. Try another word, with a space in front.`; $("#nb-bars").innerHTML = ""; return; }
    const u = vec(w), cs = dot(u, sunny) / (len(u) * len(sunny));
    $("#nb-cap").textContent = `"${w}" is token ${r.ids[0]}. Its cosine similarity with " sunny" is ${f(cs)}. Nearest tokens:`;
    TB.bars($("#nb-bars"), r.list.map(n => ({ label: esc(JSON.stringify(n.piece)), v: n.sim, text: f(n.sim) })), { max: 1 });
  }
  $("#nb-form").addEventListener("submit", neighbours);
  TB.onTheme(picture); addEventListener("resize", picture); picture(); neighbours();
})();
