/* Track E: state-space hybrids. Four-block models from the hybrid race (hybrid_record.js, trained with grad.js) read a
   recall list one token at a time with hybrid.js: each state-space block's fixed grid changes in place, each
   attention block's cache grows a row per token. Then the recorded race, live recall, and memory at any length. */
(function () {
  "use strict";
  const $ = s => document.querySelector(s), $$ = s => Array.from(document.querySelectorAll(s));
  const G = window.Grad, REC = window.HYBRID_RECORD, HY = window.HYBRID, TB = window.TB, X = JSON.parse($("#hy-data").textContent);
  Object.assign(G.SPECIES, REC.stacks);
  const css = k => getComputedStyle(document.documentElement).getPropertyValue(k).trim();
  const pc = v => Math.round(100 * v) + "%", fmt = v => Math.round(v).toLocaleString("en");
  const b64 = s => { const bin = atob(s), u = new Uint8Array(bin.length); for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i); return new Float32Array(u.buffer); };
  const run0 = k => REC.runs.find(r => r.kind === k && r.seed === 0), nets = {};
  const net = k => { if (!nets[k]) { const n = new G.Net(k, Object.assign({ seed: 1 }, REC.cfg)); run0(k).weights.map(b64).forEach((w, i) => n.params[i].data.set(w)); nets[k] = n; } return nets[k]; };
  const { d, N, V } = REC.cfg;
  const argmax = r => r.reduce((b, v, i) => (v > r[b] ? i : b), 0);

  // ------------------------------------------------------------ picture: one list read token by token
  let kind = X.shipped.includes("last") ? "last" : X.shipped[0], ex = 0, frames = null;
  function replay() {                     // every frame: what each block holds after reading token t
    const e = X.examples[ex], R = HY.runner(net(kind), G), out = [];
    e.keys.forEach((k, t) => {
      const lg = R.feed(k, e.vals[t]);
      out.push({ t, pred: argmax(lg), mem: R.mem.map(m => (m.kind === "ssm" ? Float32Array.from(m.h) : m.K.length)), size: R.size() });
    });
    out.cache = R.mem.map(m => (m.kind === "ssm" ? null : m.K.map((k, j) => [...k, ...m.V[j]])));   // keys then values, one row per token
    return out;
  }
  function grid(cv, h, scale) {          // a d x N state as a heatmap, pink for positive, blue for negative
    const r = devicePixelRatio || 1, cw = 6, W = N * cw, H = d * 4;
    cv.width = W * r; cv.height = H * r; cv.style.width = W + "px"; cv.style.height = H + "px";
    const g = cv.getContext("2d"); g.setTransform(r, 0, 0, r, 0, 0);
    const pos = css("--pos"), neg = css("--neg"); g.fillStyle = css("--surface"); g.fillRect(0, 0, W, H);
    for (let c = 0; c < d; c++) for (let n = 0; n < N; n++) {
      const v = h ? h[c * N + n] / scale : 0; g.globalAlpha = Math.min(1, Math.sqrt(Math.abs(v))); g.fillStyle = v >= 0 ? pos : neg; g.fillRect(n * cw, c * 4, cw - 1, 3);
    }
    g.globalAlpha = 1;
  }
  function strip(cv, rows, T, cache, from) {   // an attention cache: one row of 2d numbers (keys, then values) per token read so far
    const r = devicePixelRatio || 1, cw = 1.5, rh = 3, W = 2 * d * cw, H = T * rh;
    cv.width = W * r; cv.height = H * r; cv.style.width = W + "px"; cv.style.height = H + "px";
    const g = cv.getContext("2d"); g.setTransform(r, 0, 0, r, 0, 0);
    g.fillStyle = css("--surface"); g.fillRect(0, 0, W, H);
    const pos = css("--pos"), neg = css("--neg"), s = Math.max(1e-6, ...cache.flat().map(Math.abs)) / 1.5;
    for (let j = from; j < rows; j++) cache[j].forEach((v, c) => { g.globalAlpha = Math.min(1, Math.sqrt(Math.abs(v / s))); g.fillStyle = v >= 0 ? pos : neg; g.fillRect(c * cw, j * rh, cw, rh - 1); });
    g.globalAlpha = 1;
  }
  function pic(k) {
    if (!frames) frames = replay();
    const e = X.examples[ex], T = e.keys.length, u = Math.max(1, Math.min(k, T)), f = frames[u - 1], blocks = REC.stacks[kind].blocks;
    const scale = blocks.map((b, l) => (b === "ssm" ? Math.max(1e-6, ...frames.map(fr => Math.max(...Array.from(fr.mem[l], Math.abs)))) / 1.5 : 0));
    $("#hy-blocks").innerHTML = blocks.map((b, l) => `<figure class="hy-block"><figcaption>${l + 1}. ${b === "ssm" ? "State space" : b === "window" ? "Window attention" : "Attention"}</figcaption><canvas aria-hidden="true"></canvas><span class="hy-size">${fmt(f.size[l])} numbers</span></figure>`).join("");
    $$("#hy-blocks canvas").forEach((cv, l) => (blocks[l] === "ssm" ? grid(cv, f.mem[l], scale[l]) : strip(cv, f.mem[l], T, frames.cache[l], blocks[l] === "window" ? Math.max(0, f.mem[l] - G.WINDOW) : 0)));
    const P = e.pairs;
    $("#hy-text").innerHTML = e.keys.map((key, t) => {
      const cls = t >= u ? " later" : t === u - 1 ? " now" : "";
      if (t < P) return `<span class="hy-tok${cls}">${key}:${e.vals[t]}</span>`;
      const ok = t < u ? frames[t].pred === e.tgt[t] : null;
      return `<span class="hy-tok q${cls}${ok === null ? "" : ok ? " ok" : " no"}">${key}→${t < u ? frames[t].pred + 1 : "?"}</span>`;
    }).join(" ");
    const total = f.size.reduce((a, b) => a + b, 0), right = frames.slice(P, u).filter((fr, i) => fr.pred === e.tgt[P + i]).length, asked = Math.max(0, u - P);
    $("#hy-cap").textContent = u < T ? `Token ${u} of ${T}. The model holds ${fmt(total)} numbers in all. ${u <= P ? "Pairs are still coming in: the state-space grids change in place, the attention cache grows a row." : `${right} of ${asked} questions answered right so far.`}`
      : `After ${T} tokens: ${fmt(total)} numbers held (${f.size.map(fmt).join(" + ")}). ${right} of ${asked} questions answered right.`;
  }
  const T0 = () => X.examples[ex].keys.length;
  PLAY.bind($("#hy-play"), { get n() { return T0() + 1; }, ms: 230, step: k => pic(k), end: () => pic(1e9) });
  const seg = (sel, attr, set) => $(sel).addEventListener("click", ev => { const b = ev.target.closest(`button[${attr}]`); if (!b) return; $$(`${sel} button`).forEach(x => x.setAttribute("aria-pressed", String(x === b))); set(b.getAttribute(attr)); frames = null; pic(1e9); });
  seg("#hy-kind", "data-k", v => (kind = v));
  seg("#hy-ex", "data-i", v => (ex = +v));

  // ------------------------------------------------------------ recorded: right answers by stack and list length
  function chart() {
    const cv = $("#hy-acc"), r = devicePixelRatio || 1, W = cv.clientWidth || 720, Hh = 270, pl = 44, pr = W < 560 ? 12 : 190, pt = 12, pb = 30;
    cv.width = W * r; cv.height = Hh * r; cv.style.height = Hh + "px";
    const g = cv.getContext("2d"); g.setTransform(r, 0, 0, r, 0, 0);
    const P = REC.test_pairs, Xp = i => pl + (i / (P.length - 1)) * (W - pl - pr), Y = v => Hh - pb - v * (Hh - pt - pb);
    g.font = `11px ${css("--mono")}`; g.fillStyle = css("--ink-2"); g.strokeStyle = css("--line"); g.lineWidth = 1;
    [0, 0.25, 0.5, 0.75, 1].forEach(v => { g.beginPath(); g.moveTo(pl, Y(v)); g.lineTo(W - pr, Y(v)); g.stroke(); g.textAlign = "right"; g.textBaseline = "middle"; g.fillText(pc(v), pl - 6, Y(v)); });
    g.textAlign = "center"; g.textBaseline = "top"; P.forEach((p, i) => g.fillText(String(p), Xp(i), Hh - pb + 7));
    const ends = X.lines.map(L => ({ k: L.kind, y: Y(L.mean[P.length - 1]) })).sort((a, b) => a.y - b.y);
    for (let i = 1; i < ends.length; i++) ends[i].y = Math.max(ends[i].y, ends[i - 1].y + 13);
    X.lines.forEach(L => {
      g.strokeStyle = g.fillStyle = css(L.colour); g.lineWidth = 2.2; g.setLineDash(L.dash); g.beginPath();
      L.mean.forEach((v, i) => (i ? g.lineTo(Xp(i), Y(v)) : g.moveTo(Xp(i), Y(v)))); g.stroke(); g.setLineDash([]);
      L.mean.forEach((v, i) => { g.beginPath(); g.arc(Xp(i), Y(v), 2.6, 0, 7); g.fill(); });
      if (pr > 100) { g.textAlign = "left"; g.textBaseline = "middle"; g.font = `11px ${css("--sans")}`; g.fillText(L.short, W - pr + 8, ends.find(e => e.k === L.kind).y); g.font = `11px ${css("--mono")}`; }
    });
  }

  // ------------------------------------------------------------ try it: fresh lists, and memory at any length
  let tok = 0;
  function live() {
    const p = +$("#ty-p").value, me = ++tok; $("#v-p").textContent = p;
    $("#ty-note").textContent = "Your browser is asking each model…";
    setTimeout(() => {
      if (me !== tok) return;
      const seed = 1000 + Math.floor(Math.random() * 1e6), rows = X.shipped.map(k => ({ label: X.lines.find(l => l.kind === k).short, v: G.accuracy(net(k), G.rng(seed), 32, p, REC.queries) }));
      if (me !== tok) return;
      TB.bars($("#ty-bars"), rows.map(r => ({ label: r.label, v: r.v, text: pc(r.v) })), { max: 1 });
      $("#ty-note").textContent = `32 new lists of ${p} pairs, ${REC.queries} questions each, made just now (seed ${seed}). Chance is ${pc(1 / V)}.`;
    }, 30);
  }
  $("#ty-p").addEventListener("change", live); $("#ty-p").addEventListener("input", () => ($("#v-p").textContent = $("#ty-p").value));
  const size = b => (b >= 2 ** 30 ? `${(b / 2 ** 30).toFixed(b >= 10 * 2 ** 30 ? 0 : 1)} GiB` : `${(b / 2 ** 20).toFixed(b >= 10 * 2 ** 20 ? 0 : 1)} MiB`);
  function memory() {
    const L = Math.round(2 ** +$("#ty-len").value), bytes = 2;
    $("#v-len").textContent = L.toLocaleString("en");
    TB.bars($("#ty-mem"), X.real.map(m => ({ label: m.name, v: m.perToken * L * bytes, text: size(m.perToken * L * bytes) })), { max: X.real[0].perToken * L * bytes });
  }
  $("#ty-len").addEventListener("input", memory);

  if (TB.onTheme) TB.onTheme(() => { chart(); pic(1e9); });
  addEventListener("resize", chart);
  pic(1e9); chart(); memory(); setTimeout(live, 400);
})();
