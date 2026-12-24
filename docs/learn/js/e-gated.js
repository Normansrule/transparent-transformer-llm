/* Track E: gated attention. The trained gated model (gate_record.js, trained with grad.js) reads a list one token at a
   time with hybrid.js. For the chosen block the canvas shows where each head looks, then the head's numbers before the
   gate, the gate itself and the numbers after it. Then the gate values per block, the recorded race with each seed as
   a dot, and live scoring on new lists made by updates.js, including the gated model with every gate fixed at 0.5. */
(function () {
  "use strict";
  const $ = s => document.querySelector(s), $$ = s => Array.from(document.querySelectorAll(s));
  const G = window.Grad, R = window.GATE_RECORD, U = window.UPDATE_RECORD, HY = window.HYBRID, UP = window.UPDATES, TB = window.TB, X = JSON.parse($("#ga-data").textContent);
  Object.assign(G.SPECIES, U.stacks, R.stacks);
  const css = k => getComputedStyle(document.documentElement).getPropertyValue(k).trim();
  const pc = v => Math.round(100 * v) + "%";
  const b64 = s => { const bin = atob(s), u = new Uint8Array(bin.length); for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i); return new Float32Array(u.buffer); };
  const { d, H } = R.cfg, dh = d / H;
  const load = k => { const n = new G.Net(k, Object.assign({ seed: 1 }, R.cfg)); R.runs.find(r => r.kind === k && r.seed === 0).weights.map(b64).forEach((w, i) => n.params[i].data.set(w)); return n; };
  const nets = {};
  const net = k => {
    if (!nets[k]) {
      if (k === "half") {   // the gated model with every gate's weights set to 0: sigmoid(0) = 0.5 everywhere
        const n = load("gatt4");
        for (const b of n.blocks) for (let i = 0; i < d; i++) for (let j = 3 * d; j < 4 * d; j++) b.qkv.data[i * 4 * d + j] = 0;
        nets[k] = n;
      } else nets[k] = load(k);
    }
    return nets[k];
  };
  const argmax = r => r.reduce((b, v, i) => (v > r[b] ? i : b), 0);

  // ------------------------------------------------------------ picture: one block of the gated model, token by token
  let block = 3, ex = 0, frames = null;
  function replay() {
    const e = X.examples[ex], Rn = HY.runner(net("gatt4"), G), out = [];
    e.k.forEach((key, t) => {
      const lg = Rn.feed(key, e.v[t]);
      out.push({ pred: argmax(lg), m: Rn.mem.map(m => ({ last: m.last.map(a => a.slice()), gate: Float64Array.from(m.gate), y: Float64Array.from(m.ungated) })) });
    });
    return out;
  }
  const verdict = (e, t, p) => (p === e.tgt[t] ? "ok" : e.old[t] && e.old[t].includes(p) ? "stale" : "no");
  const WORD = { ok: "the latest value, right", stale: "an older value of that key, stale", no: "a value that was never written for it, wrong" };
  function draw(u) {
    const e = X.examples[ex], T = e.k.length, t = u - 1, f = frames[t].m[block];
    const cv = $("#ga-cv"), r = devicePixelRatio || 1, Wd = cv.clientWidth || 720, narrow = Wd < 560;
    const pl = narrow ? 56 : 92, pr = 8, rowH = narrow ? 34 : 44, gapH = 16, stripH = narrow ? 18 : 22, Hh = H * rowH + gapH + 3 * stripH + 2 * 22 + 34;
    cv.width = Wd * r; cv.height = Hh * r; cv.style.height = Hh + "px";
    const g = cv.getContext("2d"); g.setTransform(r, 0, 0, r, 0, 0); g.clearRect(0, 0, Wd, Hh);
    const ink = css("--ink"), ink2 = css("--ink-2"), line = css("--line"), pos = css("--pos"), neg = css("--neg"), acc = css("--rc-window");
    g.font = `11px ${css("--sans")}`; g.textBaseline = "middle";
    // attention: one row per head, one bar per token it can see
    const cw = (Wd - pl - pr) / T;
    for (let h = 0; h < H; h++) {
      const y0 = h * rowH, a = f.last[h], mx = Math.max(...a);
      g.fillStyle = ink2; g.textAlign = "right"; g.fillText(narrow ? `head ${h + 1}` : `head ${h + 1} looks`, pl - 8, y0 + rowH / 2);
      g.strokeStyle = line; g.lineWidth = 1; g.beginPath(); g.moveTo(pl, y0 + rowH - 4); g.lineTo(Wd - pr, y0 + rowH - 4); g.stroke();
      a.forEach((w, j) => {
        const bh = (rowH - 14) * w / mx;   // scaled to this head's peak, which is labelled
        g.fillStyle = j < e.writes ? pos : ink2; g.globalAlpha = w === mx ? 1 : 0.7;
        g.fillRect(pl + j * cw + 0.5, y0 + rowH - 4 - bh, Math.max(1, cw - 1), bh);
      });
      g.globalAlpha = 1;
      const jm = a.indexOf(mx);
      { g.fillStyle = ink; g.textAlign = jm > T * 0.7 ? "right" : "left"; g.fillText(`peak ${pc(mx)} on token ${jm + 1}`, pl + (jm + (jm > T * 0.7 ? 0 : 1)) * cw + (jm > T * 0.7 ? -4 : 4), y0 + 9); }
    }
    // the reading token's place
    g.strokeStyle = acc; g.lineWidth = 2; g.strokeRect(pl + t * cw + 0.5, 1, Math.max(2, cw - 1), H * rowH - 4);
    // three strips of d numbers: before the gate, the gate, after
    const top = H * rowH + gapH, sw = (Wd - pl - pr) / d, sc = Math.max(1e-6, ...Array.from(f.y, Math.abs));
    const strips = [["before", f.y, "v"], ["gate", f.gate, "g"], ["after", f.y.map((v, c) => v * f.gate[c]), "v"]];
    strips.forEach(([name, vals, kind], s) => {
      const y0 = top + s * (stripH + 22);
      g.fillStyle = ink2; g.textAlign = "right"; g.fillText(name, pl - 8, y0 + stripH / 2);
      g.fillStyle = css("--surface"); g.fillRect(pl, y0, Wd - pl - pr, stripH);
      for (let c = 0; c < d; c++) {
        const v = vals[c];
        if (kind === "g") { g.fillStyle = acc; g.globalAlpha = 0.08 + 0.92 * v; }
        else { g.fillStyle = v >= 0 ? pos : neg; g.globalAlpha = Math.min(1, Math.sqrt(Math.abs(v) / sc)); }
        g.fillRect(pl + c * sw + 0.5, y0, sw - 1, stripH);
      }
      g.globalAlpha = 1;
      if (s === 1) { g.fillStyle = ink2; g.textAlign = "center"; for (let h = 0; h < H; h++) { const m = f.gate.slice(h * dh, (h + 1) * dh).reduce((a, b) => a + b, 0) / dh; g.fillText(`head ${h + 1}: mean gate ${m.toFixed(2)}`, pl + (h + 0.5) * dh * sw, y0 + stripH + 11); } }
    });
    g.strokeStyle = line; g.lineWidth = 1; g.beginPath(); g.moveTo(pl + dh * sw, top - 4); g.lineTo(pl + dh * sw, top + 3 * stripH + 2 * 22 + 4); g.stroke();
    g.fillStyle = ink2; g.textAlign = "left"; g.fillText(narrow ? "coloured: writes · grey: questions · ring: now" : "attention bars: coloured on written tokens, grey on questions · ring: the token being read", pl, Hh - 10);
  }
  function pic(k) {
    if (!frames) frames = replay();
    const e = X.examples[ex], T = e.k.length, u = Math.max(1, Math.min(k, T)), t = u - 1;
    $("#ga-text").innerHTML = e.k.map((key, j) => {
      const cls = j >= u ? " later" : j === t ? " now" : "";
      return j < e.writes ? `<span class="hy-tok${cls}">${key}:${e.v[j]}</span>` : `<span class="hy-tok q${cls}">${key}?</span>`;
    }).join(" ");
    draw(u);
    const f = frames[t].m[block], gm = f.gate.reduce((a, b) => a + b, 0) / d, lo = f.gate.filter(g => g < 0.5).length;
    let qs = "";
    if (t >= e.writes) {
      const p = frames[t].pred, v = verdict(e, t, p);
      let ok = 0; for (let j = e.writes; j <= t; j++) ok += verdict(e, j, frames[j].pred) === "ok" ? 1 : 0;
      qs = ` The model answers ${p + 1}: ${WORD[v]}. ${ok} of ${t - e.writes + 1} questions right so far.`;
    }
    $("#ga-cap").textContent = `Token ${u} of ${T} (${t < e.writes ? `writing key ${e.k[t]} = ${e.v[t]}` : `asking for key ${e.k[t]}`}). Block ${block + 1}: gates average ${gm.toFixed(2)}, ${lo} of ${d} below 0.5.${qs}`;
  }
  const T0 = () => X.examples[ex].k.length;
  PLAY.bind($("#ga-play"), { get n() { return T0() + 1; }, ms: 200, step: k => pic(k), end: () => pic(1e9) });
  const seg = (sel, set) => $(sel).addEventListener("click", ev => { const b = ev.target.closest("button[data-v]"); if (!b) return; $$(`${sel} button`).forEach(x => x.setAttribute("aria-pressed", String(x === b))); set(+b.dataset.v); pic(1e9); });
  seg("#ga-block", v => (block = v)); seg("#ga-ex", v => { ex = v; frames = null; });

  // ------------------------------------------------------------ gate values per block (recorded at build time)
  function hist() {
    const cv = $("#ga-hist"), r = devicePixelRatio || 1, Wd = cv.clientWidth || 720, narrow = Wd < 560, L = X.inG.length;
    const cols = narrow ? 2 : L, rows = Math.ceil(L / cols), ph = 120, gap = 16, pw = (Wd - gap * (cols - 1)) / cols, Hh = rows * (ph + 40);
    cv.width = Wd * r; cv.height = Hh * r; cv.style.height = Hh + "px";
    const g = cv.getContext("2d"); g.setTransform(r, 0, 0, r, 0, 0); g.clearRect(0, 0, Wd, Hh);
    const acc = css("--rc-window");
    X.inG.forEach((h, l) => {
      const x0 = (l % cols) * (pw + gap), y0 = Math.floor(l / cols) * (ph + 40), tot = h.reduce((a, b) => a + b, 0), mx = Math.max(...h) / tot, bw = pw / h.length;
      g.strokeStyle = css("--line"); g.lineWidth = 1; g.beginPath(); g.moveTo(x0, y0 + ph); g.lineTo(x0 + pw, y0 + ph); g.stroke();
      h.forEach((c, i) => { const bh = (ph - 18) * (c / tot) / mx; g.fillStyle = acc; g.globalAlpha = 0.2 + 0.8 * ((i + 0.5) / h.length); g.fillRect(x0 + i * bw + 0.5, y0 + ph - bh, bw - 1, bh); });
      g.globalAlpha = 1;
      const m = X.gateMean[l], xm = x0 + m * pw;
      g.strokeStyle = css("--ink"); g.lineWidth = 1.5; g.setLineDash([4, 3]); g.beginPath(); g.moveTo(xm, y0 + 14); g.lineTo(xm, y0 + ph); g.stroke(); g.setLineDash([]);
      g.font = `11px ${css("--sans")}`; g.fillStyle = css("--ink"); g.textBaseline = "middle"; g.textAlign = m > 0.6 ? "right" : "left";
      g.fillText(`mean ${m.toFixed(2)}`, xm + (m > 0.6 ? -4 : 4), y0 + 8);
      g.fillStyle = css("--ink-2"); g.font = `11px ${css("--mono")}`; g.textBaseline = "top";
      g.textAlign = "left"; g.fillText("0", x0, y0 + ph + 4); g.textAlign = "right"; g.fillText("1", x0 + pw, y0 + ph + 4);
      g.textAlign = "center"; g.font = `12px ${css("--sans")}`; g.fillStyle = css("--ink"); g.fillText(`block ${l + 1}`, x0 + pw / 2, y0 + ph + 20);
    });
  }

  // ------------------------------------------------------------ the race: mean bars, a dot per seed
  function chart() {
    const cv = $("#ga-acc"), r = devicePixelRatio || 1, Wd = cv.clientWidth || 720, narrow = Wd < 560, Hh = narrow ? 320 : 300, pl = 40, pr = 8, pt = 10, pb = 44;
    cv.width = Wd * r; cv.height = Hh * r; cv.style.height = Hh + "px";
    const g = cv.getContext("2d"); g.setTransform(r, 0, 0, r, 0, 0); g.clearRect(0, 0, Wd, Hh);
    const nT = X.tests.length, nS = X.bars.length, gw = (Wd - pl - pr) / nT, bw = Math.min(26, (gw - 14) / nS), Y = v => Hh - pb - v * (Hh - pt - pb);
    g.font = `11px ${css("--mono")}`; g.fillStyle = css("--ink-2"); g.strokeStyle = css("--line"); g.lineWidth = 1;
    [0, 0.25, 0.5, 0.75, 1].forEach(v => { g.beginPath(); g.moveTo(pl, Y(v)); g.lineTo(Wd - pr, Y(v)); g.stroke(); g.textAlign = "right"; g.textBaseline = "middle"; g.fillText(pc(v), pl - 6, Y(v)); });
    X.tests.forEach((name, i) => {
      const x0 = pl + i * gw + (gw - bw * nS) / 2;
      X.bars.forEach((b, s) => {
        const x = x0 + s * bw;
        g.fillStyle = css(b.colour); g.fillRect(x, Y(b.latest[i]), bw - 3, Y(0) - Y(b.latest[i]));
        b.seeds.forEach(sd => { g.beginPath(); g.arc(x + (bw - 3) / 2, Y(sd[i]), 3, 0, 7); g.fillStyle = css("--surface"); g.fill(); g.strokeStyle = css("--ink"); g.lineWidth = 1.2; g.stroke(); });
      });
      g.fillStyle = css("--ink-2"); g.textAlign = "center"; g.textBaseline = "top"; g.font = `11px ${css("--sans")}`;
      const cx = pl + (i + 0.5) * gw, parts = name.replace(", every key new", ", all new").split(" over ");
      if (parts.length > 1) { g.fillText(parts[0], cx, Hh - pb + 6); g.fillText("over " + parts[1], cx, Hh - pb + 19); }
      else { const [a, b] = parts[0].split(", "); g.fillText(a, cx, Hh - pb + 6); g.fillText(b || "", cx, Hh - pb + 19); }
    });
  }
  $("#ga-key").innerHTML = X.bars.map(b => `<li><i style="background:var(${b.colour})"></i>${b.short}</li>`).join("") + `<li>○ each seed</li>`;

  // ------------------------------------------------------------ try it
  let tok = 0;
  const TRY = [["att4", "attention"], ["gatt4", "gated"], ["gdn_gatt", "3 GDN + gated"], ["half", "gates at 0.5"]];
  function live() {
    const wr = +$("#ty-w").value, kmax = Math.min(wr, 48);
    $("#ty-k").max = String(kmax); if (+$("#ty-k").value > kmax) $("#ty-k").value = String(kmax);
    const nk = +$("#ty-k").value;
    $("#v-w").textContent = wr; $("#v-k").textContent = nk;
    const me = ++tok; $("#ty-note").textContent = "Your browser is asking each model…";
    setTimeout(() => {
      if (me !== tok) return;
      const seed = 1000 + Math.floor(Math.random() * 1e6), rows = [];
      TRY.forEach(([k, label]) => { const s = UP.score(net(k), G.rng(seed), 32, wr, nk, X.Q); rows.push({ label, v: s.latest, text: pc(s.latest), stale: s.stale }); });
      if (me !== tok) return;
      TB.bars($("#ty-bars"), rows, { max: 1 });
      $("#ty-note").textContent = `32 new lists of ${wr} writes over ${nk} keys, ${X.Q} questions each, made just now (seed ${seed}). Bars: latest answers. Stale: ${rows.map(r => `${r.label} ${pc(r.stale)}`).join(", ")}. (3 GDN + gated: three Gated DeltaNet blocks, then gated attention.)`;
    }, 30);
  }
  ["#ty-w", "#ty-k"].forEach(s => { $(s).addEventListener("change", live); $(s).addEventListener("input", () => { $("#v-w").textContent = $("#ty-w").value; $("#v-k").textContent = $("#ty-k").value; }); });

  const all = () => { hist(); chart(); pic(1e9); };
  if (TB.onTheme) TB.onTheme(all);
  addEventListener("resize", () => { hist(); chart(); if (frames) pic(1e9); });
  all(); setTimeout(live, 400);
})();
