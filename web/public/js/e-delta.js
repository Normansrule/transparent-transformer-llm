/* Track E: Gated DeltaNet. Four-block models from the memory-rule race (delta_record.js) and the hybrid race
   (hybrid_record.js), all trained with grad.js, read a recall list one token at a time with hybrid.js: each
   delta-rule head's 16 x 16 memory is rewritten in place, and the write strength it chose is shown per token.
   Then the recorded race, live recall, and add against overwrite in one small memory. */
(function () {
  "use strict";
  const $ = s => document.querySelector(s), $$ = s => Array.from(document.querySelectorAll(s));
  const G = window.Grad, DR = window.DELTA_RECORD, HR = window.HYBRID_RECORD, HY = window.HYBRID, TB = window.TB, X = JSON.parse($("#dn-data").textContent);
  Object.assign(G.SPECIES, HR.stacks, DR.stacks);
  const css = k => getComputedStyle(document.documentElement).getPropertyValue(k).trim();
  const pc = v => Math.round(100 * v) + "%", fmt = v => Math.round(v).toLocaleString("en");
  const b64 = s => { const bin = atob(s), u = new Uint8Array(bin.length); for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i); return new Float32Array(u.buffer); };
  const recOf = k => (DR.stacks[k] ? DR : HR), nets = {};
  const net = k => { if (!nets[k]) { const R = recOf(k), n = new G.Net(k, Object.assign({ seed: 1 }, R.cfg)); R.runs.find(r => r.kind === k && r.seed === 0).weights.map(b64).forEach((w, i) => n.params[i].data.set(w)); nets[k] = n; } return nets[k]; };
  const { d, N, H, V } = DR.cfg, dh = d / H;
  const argmax = r => r.reduce((b, v, i) => (v > r[b] ? i : b), 0);
  const NAME = { ssm: "State space", gdn: "Gated DeltaNet", delta: "DeltaNet", attention: "Attention" };

  // ------------------------------------------------------------ picture: one list read token by token
  let kind = X.picture[0], ex = 1, frames = null;
  function replay() {
    const e = X.examples[ex], R = HY.runner(net(kind), G), out = [];
    e.keys.forEach((k, t) => {
      const lg = R.feed(k, e.vals[t]);
      out.push({ pred: argmax(lg), mem: R.mem.map(m => (m.S ? Float32Array.from(m.S) : m.h ? Float32Array.from(m.h) : m.K.length)), size: R.size() });
    });
    out.beta = R.mem.map(m => m.b || null); out.fade = R.mem.map(m => m.a || null);
    out.cache = R.mem.map(m => (m.K ? m.K.map((k, j) => [...k, ...m.V[j]]) : null));
    return out;
  }
  function heat(g, v, x, y, w, h) { g.globalAlpha = Math.min(1, Math.sqrt(Math.abs(v))); g.fillStyle = v >= 0 ? css("--pos") : css("--neg"); g.fillRect(x, y, w, h); }
  function grid(cv, m, scale, kindB) {   // delta rule: H heads of dh x dh side by side; state space: d x N
    const r = devicePixelRatio || 1, heads = kindB === "ssm" ? 1 : H, rows = kindB === "ssm" ? d : dh, cols = kindB === "ssm" ? N : dh, c = 6, gap = 8;
    const W = heads * cols * c + (heads - 1) * gap, Ht = rows * (kindB === "ssm" ? 4 : 6);
    cv.width = W * r; cv.height = Ht * r; cv.style.width = W + "px"; cv.style.height = Ht + "px";
    const g = cv.getContext("2d"); g.setTransform(r, 0, 0, r, 0, 0); g.fillStyle = css("--surface"); g.fillRect(0, 0, W, Ht);
    const rh = Ht / rows;
    for (let h = 0; h < heads; h++) for (let i = 0; i < rows; i++) for (let j = 0; j < cols; j++) heat(g, m[h * rows * cols + i * cols + j] / scale, h * (cols * c + gap) + j * c, i * rh, c - 1, rh - 1);
    g.globalAlpha = 1;
  }
  function strip(cv, rows, T, cache) {
    const r = devicePixelRatio || 1, cw = 1.5, rh = 3, W = 2 * d * cw, Ht = T * rh;
    cv.width = W * r; cv.height = Ht * r; cv.style.width = W + "px"; cv.style.height = Ht + "px";
    const g = cv.getContext("2d"); g.setTransform(r, 0, 0, r, 0, 0); g.fillStyle = css("--surface"); g.fillRect(0, 0, W, Ht);
    const s = Math.max(1e-6, ...cache.flat().map(Math.abs)) / 1.5;
    for (let j = 0; j < rows; j++) cache[j].forEach((v, c) => heat(g, v / s, c * cw, j * rh, cw, rh - 1));
    g.globalAlpha = 1;
  }
  function writes(cv, beta, u, T) {       // write strength beta per token (columns), one row per head
    const r = devicePixelRatio || 1, cw = Math.max(2, Math.min(5, 230 / T)), rh = 8, W = T * cw, Ht = H * (rh + 2);
    cv.width = W * r; cv.height = Ht * r; cv.style.width = W + "px"; cv.style.height = Ht + "px";
    const g = cv.getContext("2d"); g.setTransform(r, 0, 0, r, 0, 0); g.fillStyle = css("--surface"); g.fillRect(0, 0, W, Ht);
    g.fillStyle = css("--ink");
    for (let t = 0; t < u; t++) for (let h = 0; h < H; h++) { g.globalAlpha = 0.12 + 0.88 * beta[t][h]; g.fillRect(t * cw, h * (rh + 2), cw - 0.5, rh); }
    g.globalAlpha = 1;
  }
  function pic(k) {
    if (!frames) frames = replay();
    const e = X.examples[ex], T = e.keys.length, u = Math.max(1, Math.min(k, T)), f = frames[u - 1], blocks = recOf(kind).stacks[kind].blocks;
    const scale = blocks.map((b, l) => (typeof f.mem[l] === "number" ? 0 : Math.max(1e-6, ...frames.map(fr => Math.max(...Array.from(fr.mem[l], Math.abs)))) / 1.5));
    $("#dn-blocks").innerHTML = blocks.map((b, l) => {
      const fade = frames.fade[l] ? frames.fade[l].slice(0, u).flat() : null, bt = frames.beta[l] ? frames.beta[l].slice(0, u).flat() : null, avg = a => a.reduce((p, v) => p + v, 0) / a.length;
      const extra = bt ? `<canvas class="dn-w" aria-hidden="true"></canvas><span class="hy-size">β mean ${avg(bt).toFixed(2)}${fade ? `, α mean ${avg(fade).toFixed(2)}` : ""}</span>` : "";
      return `<figure class="hy-block"><figcaption>${l + 1}. ${NAME[b]}</figcaption><canvas class="dn-m" aria-hidden="true"></canvas><span class="hy-size">${fmt(f.size[l])} numbers</span>${extra}</figure>`;
    }).join("");
    const fig = $$("#dn-blocks figure");
    blocks.forEach((b, l) => {
      const cv = fig[l].querySelector(".dn-m");
      if (b === "attention") strip(cv, f.mem[l], T, frames.cache[l]); else grid(cv, f.mem[l], scale[l], b);
      const w = fig[l].querySelector(".dn-w"); if (w) writes(w, frames.beta[l], u, T);
    });
    const P = e.pairs;
    $("#dn-text").innerHTML = e.keys.map((key, t) => {
      const cls = t >= u ? " later" : t === u - 1 ? " now" : "";
      if (t < P) return `<span class="hy-tok${cls}">${key}:${e.vals[t]}</span>`;
      const ok = t < u ? frames[t].pred === e.tgt[t] : null;
      return `<span class="hy-tok q${cls}${ok === null ? "" : ok ? " ok" : " no"}">${key}→${t < u ? frames[t].pred + 1 : "?"}</span>`;
    }).join(" ");
    const total = f.size.reduce((a, b) => a + b, 0), right = frames.slice(P, u).filter((fr, i) => fr.pred === e.tgt[P + i]).length, asked = Math.max(0, u - P);
    $("#dn-cap").textContent = u < T ? `Token ${u} of ${T}. ${fmt(total)} numbers held. ${u <= P ? "Pairs are coming in: each delta-rule head rewrites its 16 × 16 memory in place." : `${right} of ${asked} questions answered right so far.`}`
      : `After ${T} tokens: ${fmt(total)} numbers held. ${right} of ${asked} questions answered right.`;
  }
  const T0 = () => X.examples[ex].keys.length;
  PLAY.bind($("#dn-play"), { get n() { return T0() + 1; }, ms: 230, step: k => pic(k), end: () => pic(1e9) });
  const seg = (sel, attr, set) => $(sel).addEventListener("click", ev => { const b = ev.target.closest(`button[${attr}]`); if (!b) return; $$(`${sel} button`).forEach(x => x.setAttribute("aria-pressed", String(x === b))); set(b.getAttribute(attr)); frames = null; pic(1e9); });
  seg("#dn-kind", "data-k", v => (kind = v));
  seg("#dn-ex", "data-i", v => (ex = +v));

  // ------------------------------------------------------------ recorded: right answers by rule and list length
  function chart() {
    const cv = $("#dn-acc"), r = devicePixelRatio || 1, W = cv.clientWidth || 720, Hh = 270, pl = 44, pr = W < 560 ? 12 : 200, pt = 12, pb = 30;
    cv.width = W * r; cv.height = Hh * r; cv.style.height = Hh + "px";
    const g = cv.getContext("2d"); g.setTransform(r, 0, 0, r, 0, 0);
    const P = DR.test_pairs, Xp = i => pl + (i / (P.length - 1)) * (W - pl - pr), Y = v => Hh - pb - v * (Hh - pt - pb);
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

  // ------------------------------------------------------------ try it: fresh lists, and add against overwrite
  let tok = 0;
  function live() {
    const p = +$("#ty-p").value, me = ++tok; $("#v-p").textContent = p;
    $("#ty-note").textContent = "Your browser is asking each model…";
    setTimeout(() => {
      if (me !== tok) return;
      const seed = 1000 + Math.floor(Math.random() * 1e6), BAR = { gdn4: "Gated DeltaNet", delta4: "DeltaNet", gdn_last: "+ attention", ssm4: "state space" }, rows = X.picture.map(k => ({ label: BAR[k] || k, v: G.accuracy(net(k), G.rng(seed), 32, p, DR.queries) }));
      if (me !== tok) return;
      TB.bars($("#ty-bars"), rows.map(r => ({ label: r.label, v: r.v, text: pc(r.v) })), { max: 1 });
      $("#ty-note").textContent = `32 new lists of ${p} pairs, ${DR.queries} questions each, made just now (seed ${seed}). Chance is ${pc(1 / V)}.`;
    }, 30);
  }
  $("#ty-p").addEventListener("change", live); $("#ty-p").addEventListener("input", () => ($("#v-p").textContent = $("#ty-p").value));

  let mode = "new";
  function memory() {
    const n = +$("#ty-n").value; $("#v-n").textContent = n;
    const res = window.DELTA_TOY.race(n, mode === "new" ? 0 : 8, 200, 7 + n);
    TB.bars($("#ty-toy"), [{ label: "adding", v: res.add, text: pc(res.add) }, { label: "delta rule", v: res.delta, text: pc(res.delta) }], { max: 1 });
    $("#ty-toy-note").textContent = mode === "new"
      ? `${n} pairs with ${n} different random keys of length 1, written into one 16 × 16 memory, 200 times over. Share of keys whose value comes back closest to the right one.`
      : `${n} writes using only 8 random keys, so values change: each key is asked for its latest value. 200 runs.`;
  }
  $("#ty-n").addEventListener("input", memory);
  $("#ty-mode").addEventListener("click", ev => { const b = ev.target.closest("button[data-m]"); if (!b) return; $$("#ty-mode button").forEach(x => x.setAttribute("aria-pressed", String(x === b))); mode = b.dataset.m; memory(); });

  if (TB.onTheme) TB.onTheme(() => { chart(); pic(1e9); });
  addEventListener("resize", chart);
  pic(1e9); chart(); memory(); setTimeout(live, 400);
})();
