/* Track E, stop 1: scale. The size ladder grown model by model (docs/concepts/models.js), RoPE's turning pairs for
   SmolLM2-360M (base 100,000, head width 64), RoPE's relative-position property checked here, and a model designer whose
   count is the same formula as OpenConfig.n_params for LLaMA-style models. */
(function () {
  "use strict";
  const $ = s => document.querySelector(s), $$ = s => Array.from(document.querySelectorAll(s));
  const TB = window.TB, MS = window.MODELS.slice().sort((a, b) => a.params - b.params);
  const css = k => getComputedStyle(document.documentElement).getPropertyValue(k).trim();
  const n = v => Math.round(v).toLocaleString("en");
  const big = v => v >= 1e9 ? (v / 1e9).toFixed(2) + " billion" : v >= 1e6 ? (v / 1e6).toFixed(1) + " million" : n(v);
  const PARTS = [["embedding", "token table", "--sc-emb"], ["attention", "attention", "--sc-att"], ["mlp", "MLP", "--sc-mlp"], ["norms", "norms", "--sc-norm"]];
  const short = m => m.name.replace("-Instruct", "").replace(" Instruct", "");
  const LESSON = window.MODELS.find(m => m.key === "lesson");

  // ------------------------------------------------------------ picture 1: grow the model
  let shown = MS.length;
  function ladder(k) {
    shown = k;
    const cv = $("#sc-ladder"), r = devicePixelRatio || 1, W = cv.clientWidth || 720, narrow = W < 520, lab = narrow ? 0 : 150, rh = narrow ? 52 : 38, top = 22, Hh = top + MS.length * rh + 4;
    cv.width = W * r; cv.height = Hh * r; cv.style.height = Hh + "px";
    const g = cv.getContext("2d"); g.setTransform(r, 0, 0, r, 0, 0); g.clearRect(0, 0, W, Hh);
    const lo = 5, hi = 10, X = v => lab + (W - lab - 8) * (Math.log10(v) - lo) / (hi - lo);
    g.font = `11px ${css("--mono")}`; g.strokeStyle = css("--line"); g.fillStyle = css("--ink-2");
    for (let e = lo; e <= hi; e++) { const xx = X(10 ** e); g.beginPath(); g.moveTo(xx, top - 4); g.lineTo(xx, Hh); g.stroke(); g.fillText(["100K", "1M", "10M", "100M", "1B", "10B"][e - lo], Math.min(xx + 3, W - 30), 12); }
    MS.forEach((m, i) => {
      const y = top + i * rh, on = i < k;
      g.font = `600 12px ${css("--sans")}`; g.fillStyle = on ? css("--ink") : css("--ink-2");
      if (lab) g.fillText(short(m), 0, y + 13); else g.fillText(short(m), lab + 2, y + 10);
      const by = narrow ? y + 16 : y + 2;
      if (!on) { g.fillStyle = css("--surface-2"); g.fillRect(lab, by, W - lab - 8, 14); return; }
      g.fillStyle = css("--sc-bar"); g.fillRect(lab, by, X(m.params) - lab, 14);
      g.font = `11px ${css("--mono")}`; const t = big(m.params), tw = g.measureText(t).width, inside = X(m.params) - lab > tw + 12;
      g.fillStyle = inside ? css("--on-sc-bar") : css("--ink"); g.fillText(t, inside ? X(m.params) - tw - 6 : X(m.params) + 6, by + 11);
      if (m.parts) {                                               // where its parameters live, as shares of the strip
        let x0 = lab; const w = X(m.params) - lab;
        for (const [key, , tok] of PARTS) { const s = (m.parts[key] || 0) / m.params * w; g.fillStyle = css(tok); g.fillRect(x0, by + 16, s, 6); x0 += s; }
      }
    });
    const m = MS[Math.max(0, k - 1)];
    $("#sc-cap").textContent = !k ? "Press Play to grow the model, from the lesson model up."
      : `${m.name}: ${n(m.params)} parameters, ${m.key === "lesson" ? "the model you have followed through Track D" : `${n(m.params / LESSON.params)} times the lesson model`}.`
        + (m.parts ? ` Token table ${(100 * m.parts.embedding / m.params).toFixed(0)}%, attention ${(100 * m.parts.attention / m.params).toFixed(0)}%, MLP ${(100 * m.parts.mlp / m.params).toFixed(0)}%.` : " Trained in this course (attention and recurrent blocks mixed).");
  }
  $("#sc-key").innerHTML = PARTS.map(([, label, tok]) => `<li><i style="background: var(${tok})"></i>${label}</li>`).join("");
  const grow = PLAY.bind($("#sc-play"), { n: MS.length + 1, ms: 900, step: k => ladder(k), end: () => ladder(MS.length) });

  // ------------------------------------------------------------ picture 2: RoPE's turning pairs
  const HD = 64, BASE = 100000, PAIRS = [0, 8, 16, 31], speed = i => BASE ** (-2 * i / HD);
  let at = 12;
  function dials(m) {
    at = m;
    const cv = $("#rp"), r = devicePixelRatio || 1, W = cv.clientWidth || 720, cols = W < 520 ? 2 : 4, cell = W / cols, R = Math.min(cell / 2 - 18, 62), rowH = 2 * R + 46, Hh = Math.ceil(4 / cols) * rowH;
    cv.width = W * r; cv.height = Hh * r; cv.style.height = Hh + "px";
    const g = cv.getContext("2d"); g.setTransform(r, 0, 0, r, 0, 0); g.clearRect(0, 0, W, Hh);
    PAIRS.forEach((i, k) => {
      const cx = (k % cols + 0.5) * cell, cy = Math.floor(k / cols) * rowH + R + 8, a = m * speed(i);
      g.strokeStyle = css("--line-strong"); g.lineWidth = 1; g.beginPath(); g.arc(cx, cy, R, 0, 2 * Math.PI); g.stroke();
      g.strokeStyle = css("--a-picture"); g.lineWidth = 3; g.lineCap = "round"; g.beginPath(); g.moveTo(cx, cy); g.lineTo(cx + R * Math.cos(-a), cy + R * Math.sin(-a)); g.stroke();
      g.fillStyle = css("--ink"); g.font = `600 12px ${css("--sans")}`; g.textAlign = "center";
      g.fillText(`pair ${i}`, cx, cy + R + 18);
      g.font = `11px ${css("--mono")}`; g.fillStyle = css("--ink-2");
      g.fillText(`${(speed(i) * 180 / Math.PI).toPrecision(3)}° per position`, cx, cy + R + 32); g.textAlign = "left";
    });
    const deg = i => (m * speed(i) * 180 / Math.PI);
    $("#rp-cap").textContent = `Position ${m}: pair 0 has turned ${deg(0).toFixed(0)}° (${(deg(0) / 360).toFixed(1)} full turns), pair 31 only ${deg(31).toFixed(3)}°. A word ${m} places later looks different to every pair, and the slow pairs still tell apart words thousands of places apart.`;
  }
  PLAY.bind($("#rp-play"), { n: 49, ms: 220, step: k => dials(k), end: () => dials(48) });

  // ------------------------------------------------------------ hand: RoPE scores depend only on distance, checked here
  {
    const rot = (x, pos) => { const h = HD / 2, y = x.slice(); for (let i = 0; i < h; i++) { const a = pos * speed(i), c = Math.cos(a), s = Math.sin(a); y[i] = x[i] * c - x[i + h] * s; y[i + h] = x[i + h] * c + x[i] * s; } return y; };
    let seed = 7; const rnd = () => { seed = (seed * 1103515245 + 12345) % 2147483648; return seed / 2147483648 - 0.5; };
    const q = Array.from({ length: HD }, rnd), k = Array.from({ length: HD }, rnd), dot = (a, b) => a.reduce((s, v, i) => s + v * b[i], 0);
    const s = [[5, 2], [105, 102], [5005, 5002]].map(([m, nn]) => dot(rot(q, m), rot(k, nn)));
    $("#hand-ok").innerHTML = `${TB.tick}<span>RoPE checked in your browser on a random query and key: positions (5, 2), (105, 102) and (5005, 5002) all score ${s[0].toFixed(9)}; the largest gap is ${Math.max(...s.map(v => Math.abs(v - s[0]))).toExponential(1)}.</span>`;
  }

  // ------------------------------------------------------------ try: design your own model
  const F = [["d", "width d", 64, 4096, 32], ["layers", "blocks", 1, 64, 1], ["heads", "query heads H", 1, 64, 1], ["kv_heads", "key/value heads", 1, 64, 1],
             ["head_dim", "head width d_h", 16, 256, 16], ["d_ff", "MLP width d_ff", 128, 16384, 32], ["vocab", "vocabulary V", 1000, 160000, 1]];
  $("#sz").innerHTML = F.map(([k, label, lo, hi, st]) => `<label class="lbl" for="sz-${k}"><span>${label} = <b id="v-sz-${k}"></b></span><input type="range" id="sz-${k}" min="${lo}" max="${hi}" step="${st}"></label>`).join("");
  let preset = null;
  function count(m) {
    const { d, layers: L, heads: H, kv_heads: Hk, head_dim: hd, d_ff: f, vocab: V } = m;
    const attn = d * H * hd + 2 * d * Hk * hd + H * hd * d, mlp = 3 * d * f, norms = 2 * d;
    return { embedding: V * d, attention: L * attn, mlp: L * mlp, norms: L * norms + d, total: V * d + L * (attn + mlp + norms) + d };
  }
  function design() {
    const m = {}; F.forEach(([k]) => { m[k] = +$(`#sz-${k}`).value; $(`#v-sz-${k}`).textContent = n(m[k]); });
    const c = count(m), kv = 2 * m.layers * m.kv_heads * m.head_dim * 2 * 1000, ok = m.heads % m.kv_heads === 0;
    TB.bars($("#sz-bars"), PARTS.map(([k, label]) => ({ label, v: c[k], text: big(c[k]) })), { max: c.total });
    const same = preset && F.every(([k]) => m[k] === preset[k]);
    $("#sz-cap").textContent = `${n(c.total)} parameters: ${(c.total * 2 / 1e9).toFixed(2)} GB in 16-bit numbers, ${(c.total * 4 / 1e9).toFixed(2)} GB in 32-bit. Its key/value cache grows by ${(kv / 1e6).toFixed(1)} MB every 1,000 tokens.`
      + (same ? ` That is ${preset.name}'s published count, ${n(preset.params)}.` : "")
      + (ok ? "" : ` (The query heads should be a multiple of the key/value heads: ${m.heads} is not a multiple of ${m.kv_heads}.)`);
  }
  function pick(key) {
    preset = window.MODELS.find(m => m.key === key);
    F.forEach(([k]) => { $(`#sz-${k}`).value = preset[k]; });
    $$("#sz-pre [data-k]").forEach(b => b.setAttribute("aria-pressed", String(b.dataset.k === key)));
    design();
  }
  F.forEach(([k]) => $(`#sz-${k}`).addEventListener("input", design));
  $$("#sz-pre [data-k]").forEach(b => b.addEventListener("click", () => pick(b.dataset.k)));

  const redraw = () => { if (!grow.on) ladder(shown); dials(at); };
  addEventListener("resize", redraw); TB.onTheme(redraw);
  ladder(MS.length); dials(12); pick("smollm2-360m");
})();
