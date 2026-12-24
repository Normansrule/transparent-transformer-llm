/* Track E: keys that change. Two models from the update race (update_record.js, trained with grad.js) read the same
   list one token at a time with hybrid.js. A ledger keeps each key's values as they are written, older ones struck
   through; every question shows both models' answers as latest, stale (an older value of that key) or other. Then the
   recorded race as stacked bars, and live scoring on new lists made by updates.js. */
(function () {
  "use strict";
  const $ = s => document.querySelector(s), $$ = s => Array.from(document.querySelectorAll(s));
  const G = window.Grad, R = window.UPDATE_RECORD, HY = window.HYBRID, UP = window.UPDATES, TB = window.TB, X = JSON.parse($("#up-data").textContent);
  Object.assign(G.SPECIES, R.stacks);
  const css = k => getComputedStyle(document.documentElement).getPropertyValue(k).trim();
  const pc = v => Math.round(100 * v) + "%", fmt = v => Math.round(v).toLocaleString("en");
  const b64 = s => { const bin = atob(s), u = new Uint8Array(bin.length); for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i); return new Float32Array(u.buffer); };
  const nets = {};
  const net = k => { if (!nets[k]) { const n = new G.Net(k, Object.assign({ seed: 1 }, R.cfg)); R.runs.find(r => r.kind === k && r.seed === 0).weights.map(b64).forEach((w, i) => n.params[i].data.set(w)); nets[k] = n; } return nets[k]; };
  const { d, N, H } = R.cfg, dh = d / H;
  const argmax = r => r.reduce((b, v, i) => (v > r[b] ? i : b), 0);
  const SHORT = Object.fromEntries(X.bars.map(b => [b.kind, b.short]));
  const NAME = { ssm: "state space", gdn: "Gated DeltaNet", delta: "DeltaNet", linear: "linear attention", attention: "attention" };

  // ------------------------------------------------------------ picture: two models, one list, token by token
  let A = "lin4", B = "delta4", ex = 2, runs = null;
  function replay(k) {
    const e = X.examples[ex], Rn = HY.runner(net(k), G), out = [];
    e.k.forEach((key, t) => { const lg = Rn.feed(key, e.v[t]); out.push({ pred: argmax(lg), mem: Rn.mem.map(m => (m.S ? Float32Array.from(m.S) : m.h ? Float32Array.from(m.h) : null)) }); });
    return out;
  }
  const verdict = (e, t, p) => (p === e.tgt[t] ? "ok" : e.old[t] && e.old[t].includes(p) ? "stale" : "no");
  function heat(g, v, x, y, w, h) { g.globalAlpha = Math.min(1, Math.sqrt(Math.abs(v))); g.fillStyle = v >= 0 ? css("--pos") : css("--neg"); g.fillRect(x, y, w, h); }
  function grid(cv, m, scale, kind) {   // delta rule and linear attention: H heads of dh x dh; state space: d x N
    const r = devicePixelRatio || 1, ssm = kind === "ssm", heads = ssm ? 1 : H, rows = ssm ? d : dh, cols = ssm ? N : dh, c = 4, gap = 5;
    const W = heads * cols * c + (heads - 1) * gap, Ht = rows * (ssm ? 2 : 4);
    cv.width = W * r; cv.height = Ht * r; cv.style.width = W + "px"; cv.style.height = Ht + "px";
    const g = cv.getContext("2d"); g.setTransform(r, 0, 0, r, 0, 0); g.fillStyle = css("--surface"); g.fillRect(0, 0, W, Ht);
    const rh = Ht / rows;
    if (m) for (let h = 0; h < heads; h++) for (let i = 0; i < rows; i++) for (let j = 0; j < cols; j++) heat(g, m[h * rows * cols + i * cols + j] / scale, h * (cols * c + gap) + j * c, i * rh, c - 0.6, rh - 0.6);
    g.globalAlpha = 1;
  }
  function pic(k) {
    if (!runs) runs = { A: replay(A), B: replay(B) };
    const e = X.examples[ex], T = e.k.length, W = e.writes, u = Math.max(1, Math.min(k, T));
    // the ledger: one row per key in order of first write
    const order = [], rows = {};
    for (let t = 0; t < W; t++) { const key = e.k[t]; if (!rows[key]) { rows[key] = []; order.push(key); } if (t < u) rows[key].push(t); }
    const asked = {};
    for (let t = W; t < u; t++) (asked[e.k[t]] = asked[e.k[t]] || []).push(t);
    const chip = (t, last) => `<span class="up-v${last ? " cur" : " old"}${t === u - 1 ? " now" : ""}">${e.v[t]}</span>`;
    const ans = (who, t) => { const p = runs[who][t].pred; return `<span class="up-a ${verdict(e, t, p)}" title="${who}">${who} ${p + 1}</span>`; };
    $("#up-ledger").innerHTML = order.filter(key => rows[key].length || (asked[key] || []).length).map(key => {
      const ts = rows[key], qs = asked[key] || [];
      return `<div class="up-row"><span class="up-k">key ${key}</span><span class="up-vals">${ts.map((t, i) => chip(t, i === ts.length - 1)).join("")}</span>${qs.length ? `<span class="up-ans">${qs.map(t => `<span class="up-q${t === u - 1 ? " now" : ""}">?${ans("A", t)}${ans("B", t)}</span>`).join("")}</span>` : ""}</div>`;
    }).join("");
    // the text itself, in order
    $("#up-qs").innerHTML = e.k.map((key, t) => {
      const cls = t >= u ? " later" : t === u - 1 ? " now" : "";
      return t < W ? `<span class="hy-tok${cls}">${key}:${e.v[t]}</span>` : `<span class="hy-tok q${cls}">${key}?</span>`;
    }).join(" ");
    // each model's memory now
    $("#up-mems").innerHTML = ["A", "B"].map(who => {
      const kind = who === "A" ? A : B, blocks = R.stacks[kind].blocks;
      return `<figure class="up-mem"><figcaption>${who}: ${SHORT[kind]}</figcaption><div class="hy-blocks">${blocks.map((b, l) => `<span class="hy-block"><canvas aria-hidden="true" data-w="${who}" data-l="${l}"></canvas><span class="hy-size">${l + 1}. ${NAME[b]}</span></span>`).join("")}</div></figure>`;
    }).join("");
    ["A", "B"].forEach(who => {
      const kind = who === "A" ? A : B, fr = runs[who];
      R.stacks[kind].blocks.forEach((b, l) => {
        const sc = Math.max(1e-6, ...fr.map(f => (f.mem[l] ? Math.max(...Array.from(f.mem[l], Math.abs)) : 0))) / 1.5;
        grid($(`#up-mems canvas[data-w="${who}"][data-l="${l}"]`), fr[u - 1].mem[l], sc, b);
      });
    });
    const tally = who => { const c = { ok: 0, stale: 0, no: 0 }; for (let t = W; t < u; t++) c[verdict(e, t, runs[who][t].pred)]++; return c; };
    const a = tally("A"), b = tally("B"), q = Math.max(0, u - W);
    $("#up-cap").textContent = u <= W
      ? `Token ${u} of ${T}: writing. ${order.filter(key => rows[key].length > 1).length} of ${e.keys} keys have been written more than once so far.`
      : `${q} of ${X.Q} questions. A (${SHORT[A]}): ${a.ok} latest, ${a.stale} stale, ${a.no} other. B (${SHORT[B]}): ${b.ok} latest, ${b.stale} stale, ${b.no} other.`;
  }
  const T0 = () => X.examples[ex].k.length;
  PLAY.bind($("#up-play"), { get n() { return T0() + 1; }, ms: 220, step: k => pic(k), end: () => pic(1e9) });
  const seg = (sel, set) => $(sel).addEventListener("click", ev => { const b = ev.target.closest("button[data-k], button[data-i]"); if (!b) return; $$(`${sel} button`).forEach(x => x.setAttribute("aria-pressed", String(x === b))); set(b.dataset.k || b.dataset.i); runs = null; pic(1e9); });
  seg("#up-a", v => (A = v)); seg("#up-b", v => (B = v)); seg("#up-ex", v => (ex = +v));

  // ------------------------------------------------------------ recorded: latest (solid) and stale (pale) per test
  function chart() {
    const cv = $("#up-acc"), r = devicePixelRatio || 1, Wd = cv.clientWidth || 720, narrow = Wd < 560, Hh = narrow ? 340 : 300, pl = 40, pr = narrow ? 8 : 180, pt = 10, pb = narrow ? 44 : 34;
    cv.width = Wd * r; cv.height = Hh * r; cv.style.height = Hh + "px";
    const g = cv.getContext("2d"); g.setTransform(r, 0, 0, r, 0, 0);
    const nT = X.tests.length, nS = X.bars.length, gw = (Wd - pl - pr) / nT, bw = Math.min(22, (gw - 14) / nS), Y = v => Hh - pb - v * (Hh - pt - pb);
    g.font = `11px ${css("--mono")}`; g.fillStyle = css("--ink-2"); g.strokeStyle = css("--line"); g.lineWidth = 1;
    [0, 0.25, 0.5, 0.75, 1].forEach(v => { g.beginPath(); g.moveTo(pl, Y(v)); g.lineTo(Wd - pr, Y(v)); g.stroke(); g.textAlign = "right"; g.textBaseline = "middle"; g.fillText(pc(v), pl - 6, Y(v)); });
    X.tests.forEach((name, i) => {
      const x0 = pl + i * gw + (gw - bw * nS) / 2;
      X.bars.forEach((b, s) => {
        const x = x0 + s * bw, col = css(b.colour);
        g.fillStyle = col; g.globalAlpha = 1; g.fillRect(x, Y(b.latest[i]), bw - 2, Y(0) - Y(b.latest[i]));
        g.globalAlpha = 0.35; g.fillRect(x, Y(b.latest[i] + b.stale[i]), bw - 2, Y(b.latest[i]) - Y(b.latest[i] + b.stale[i]));
        g.globalAlpha = 1;
      });
      g.fillStyle = css("--ink-2"); g.textAlign = "center"; g.textBaseline = "top"; g.font = `11px ${css("--sans")}`;
      const words = name.replace(", every key new", ", all new").split(" over "), cx = pl + (i + 0.5) * gw;
      if (words.length > 1) { g.fillText(words[0], cx, Hh - pb + 6); g.fillText("over " + words[1], cx, Hh - pb + 19); } else { const [a, b] = words[0].split(", "); g.fillText(a, cx, Hh - pb + 6); g.fillText(b || "", cx, Hh - pb + 19); }
    });
    if (!narrow) {
      g.textAlign = "left"; g.textBaseline = "middle"; g.font = `11px ${css("--sans")}`;
      X.bars.forEach((b, s) => { const y = pt + 10 + s * 18; g.fillStyle = css(b.colour); g.fillRect(Wd - pr + 12, y - 5, 10, 10); g.fillStyle = css("--ink"); g.fillText(b.short, Wd - pr + 28, y); });
      const y = pt + 14 + nS * 18; g.fillStyle = css("--ink-2"); g.fillText("pale: stale answers", Wd - pr + 12, y);
    }
  }

  // ------------------------------------------------------------ try it: new lists, latest and stale per model
  let tok = 0;
  function live() {
    const wr = +$("#ty-w").value, kmax = Math.min(wr, 48); let nk = Math.min(+$("#ty-k").value, kmax);
    $("#ty-k").max = String(kmax); if (+$("#ty-k").value > kmax) $("#ty-k").value = String(kmax); nk = +$("#ty-k").value;
    $("#v-w").textContent = wr; $("#v-k").textContent = nk;
    const me = ++tok; $("#ty-note").textContent = "Your browser is asking each model…";
    setTimeout(() => {
      if (me !== tok) return;
      const seed = 1000 + Math.floor(Math.random() * 1e6), rows = [], BAR = { lin4: "linear", delta4: "DeltaNet", gdn4: "Gated DeltaNet", gdn_last: "+ attention" };
      X.picture.forEach(k => { const s = UP.score(net(k), G.rng(seed), 32, wr, nk, X.Q); rows.push({ label: BAR[k] || k, v: s.latest, text: pc(s.latest), stale: s.stale }); });
      if (me !== tok) return;
      TB.bars($("#ty-bars"), rows, { max: 1 });
      $("#ty-note").textContent = `32 new lists of ${wr} writes over ${nk} keys (each key about ${(wr / nk).toFixed(1)} times), ${X.Q} questions each, made just now (seed ${seed}). Bars: latest answers. Stale: ${rows.map(r => `${r.label} ${pc(r.stale)}`).join(", ")}. (+ attention: three Gated DeltaNet blocks, then attention.)`;
    }, 30);
  }
  ["#ty-w", "#ty-k"].forEach(s => { $(s).addEventListener("change", live); $(s).addEventListener("input", () => { $("#v-w").textContent = $("#ty-w").value; $("#v-k").textContent = $("#ty-k").value; }); });

  if (TB.onTheme) TB.onTheme(() => { chart(); pic(1e9); });
  addEventListener("resize", chart);
  pic(1e9); chart(); setTimeout(live, 400);
})();
