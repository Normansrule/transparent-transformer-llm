/* The journey page: ten stations, a gantry claw that carries the question's current form from one to the next,
   and each station's picture drawn from the real lesson model (js/journey-core.js). Arriving at a station plays
   its picture; Play the journey rides them all. With reduced motion asked for, everything jumps to its end. */
(function () {
  "use strict";
  const doc = document, $ = s => doc.querySelector(s), $$ = s => Array.from(doc.querySelectorAll(s));
  const TB = window.TB, E = window.Engine, J = window.JOURNEY, C = window.COUNT;
  const data = JSON.parse($("#jr-data").textContent), cfg = E.config, D = cfg.d_model, V = cfg.vocab_size, H = cfg.n_heads, FF = cfg.d_ff;
  const reduce = () => matchMedia("(prefers-reduced-motion: reduce)").matches;
  const css = k => getComputedStyle(doc.documentElement).getPropertyValue(k).trim();
  const esc = TB.esc, pct = p => (p * 100).toFixed(1) + "%", n = v => v.toLocaleString("en");
  const vis = s => s.replace(/^ /, "␣").replace(/\n/g, "⏎");
  const clean = t => String(t).replace(/[\x00-\x08\x0b-\x1f\x7f]/g, "·");
  const sts = $$(".jr-st"), N = sts.length, rail = $$("#jr-rail button");
  let Q = data.Q, cur = 0, run = 0, playing = false;
  const alive = k => k === run;
  const wait = (ms, k) => new Promise(r => setTimeout(r, reduce() ? 0 : ms)).then(() => alive(k));

  function fit(cv, ratio, min = 0) {
    const r = devicePixelRatio || 1, W = cv.clientWidth || cv.width, Hh = Math.max(min, Math.round(W * ratio));
    cv.width = W * r; cv.height = Hh * r; cv.style.height = Hh + "px";
    const g = cv.getContext("2d"); g.setTransform(r, 0, 0, r, 0, 0); g.clearRect(0, 0, W, Hh); return { g, W, H: Hh };
  }
  // a value as ink: pink for positive, blue for negative, paper for zero
  function inkOf(v, mx) { const a = Math.min(1, Math.sqrt(Math.abs(v) / mx)); return [v >= 0 ? css("--pos") : css("--neg"), a]; }

  // ------------------------------------------------------------------ what each station computes, kept per question
  let memo = {};
  const get = (k, f) => (k in memo ? memo[k] : (memo[k] = f()));
  const toks = () => get("toks", () => J.tokens(Q));
  const packet = i => {
    const T = toks().length, s = data.stations[i];
    return [`${new TextEncoder().encode(Q).length} bytes`, `${T} token ids`, `${T} × ${D} numbers`, `${T} × ${D} → ${n(V)} scores`, `${H} maps of ${T} × ${T}`,
      s.packet, s.packet, s.packet, `${n(V)} chances`, memo.turn ? `“${memo.turn.answer}”` : s.packet][i];
  };

  // ------------------------------------------------------------------ the gantry: lift, carry, set down
  const trolley = $("#jr-trolley"), cable = $("#jr-cable"), pk = $("#jr-packet"), pkT = $("#jr-packet-t"), lamp = $("#jr-lamp"), rig = $(".jr-rig");
  const LOW = () => (matchMedia("(max-width: 700px)").matches ? 34 : 46), HIGH = 10;
  const xOf = i => { const b = rail[i].getBoundingClientRect(), r = rig.getBoundingClientRect(); return b.left - r.left + b.width / 2; };
  function park(i) { trolley.style.transform = `translateX(${xOf(i)}px)`; cable.style.height = LOW() + "px"; }
  function clampPacket() {                                              // keep the packet inside the rig at the ends
    pk.style.transform = ""; const p = pk.getBoundingClientRect(), r = rig.getBoundingClientRect();
    const dx = p.left < r.left + 4 ? r.left + 4 - p.left : p.right > r.right - 4 ? r.right - 4 - p.right : 0;
    pk.style.transform = dx ? `translateX(${dx}px)` : "";
  }
  // one anime.js timeline (js/motion.js): lift on a quick ease, carry with the packet swinging on a spring, set down
  // with a bounce. A newer ride cancels the old timeline, so the claw never fights itself.
  let riding = null;
  async function carry(from, to, k) {
    const label = packet(to), MO = window.MO;
    if (riding) { riding.cancel(); riding = null; }
    if (reduce() || from === to || !MO || !MO.on()) { park(to); pkT.textContent = label; clampPacket(); return; }
    const A = MO.anime, x0 = xOf(from), x1 = xOf(to), dir = to > from ? 1 : -1, dur = Math.min(900, 320 + 70 * Math.abs(to - from));
    pk.classList.add("held"); pk.style.transform = "";
    trolley.style.transform = `translateX(${x0}px)`;
    const tl = riding = A.createTimeline({ autoplay: true })
      .add(cable, { height: [LOW() + "px", HIGH + "px"], duration: 260, ease: "inOutCubic" })
      .label("go")
      .add(trolley, { translateX: [x0, x1], duration: dur, ease: "inOutQuart" }, "go")
      .add(pk, { rotate: [{ to: -7 * dir, duration: dur * 0.3, ease: "outQuad" }, { to: 0, ease: MO.spring({ bounce: 0.55, duration: 700 }) }] }, "go")
      .add(cable, { height: [HIGH + "px", LOW() + "px"], ease: MO.spring({ bounce: 0.4, duration: 560 }) }, `go+=${dur}`);
    await tl.then(() => {});
    if (riding !== tl || !alive(k)) return;
    riding = null; park(to); pk.style.rotate = ""; pk.style.transform = "";
    pk.classList.remove("held"); pk.classList.add("open"); lamp.classList.add("on"); setTimeout(() => pk.classList.remove("open"), 520);
    const claw = $("#jr-claw"); A.animate(claw, { scale: [1.12, 1], ease: MO.spring({ bounce: 0.5, duration: 600 }), onComplete: () => claw.style.removeProperty("transform") });
    A.animate(pkT, { opacity: [1, 0], duration: 140, ease: "outQuad", onComplete: () => { pkT.textContent = label; clampPacket(); A.animate(pkT, { opacity: [0, 1], duration: 220, ease: "outQuad", onComplete: () => pkT.style.removeProperty("opacity") }); } });
    setTimeout(() => lamp.classList.remove("on"), 500);
  }

  // ------------------------------------------------------------------ moving between stations
  const live = doc.createElement("p"); live.className = "sr-only"; live.setAttribute("aria-live", "polite"); $("#journey").appendChild(live);
  async function go(i, o = {}) {
    if (i < 0 || i >= N) return;
    const k = ++run, from = cur, dir = Math.sign(i - from) || 1, old = sts[from], nu = sts[i];
    cur = i;
    rail.forEach((b, j) => { b.toggleAttribute("aria-current", false); if (j === i) b.setAttribute("aria-current", "step"); b.classList.toggle("past", j < i); });
    $("#jr-back").disabled = i === 0; $("#jr-next").disabled = i === N - 1;
    try { history.replaceState(null, "", "#station-" + (i + 1)); } catch (e) {}
    const moving = carry(from, i, k);
    if (old !== nu) {
      if (!reduce()) await old.animate([{ opacity: 1, transform: "none" }, { opacity: 0, transform: `translateX(${-dir * 56}px)` }], { duration: 200, easing: "ease-in" }).finished;
      old.hidden = true; nu.hidden = false;
      if (!reduce()) {
        const zoom = from === 3 && i === 4, back = from === 4 && i === 3;
        nu.animate(zoom ? [{ opacity: 0, transform: "scale(.82)", transformOrigin: "30% 0" }, { opacity: 1, transform: "none", transformOrigin: "30% 0" }]
          : back ? [{ opacity: 0, transform: "scale(1.12)", transformOrigin: "30% 0" }, { opacity: 1, transform: "none", transformOrigin: "30% 0" }]
          : [{ opacity: 0, transform: `translateX(${dir * 56}px)` }, { opacity: 1, transform: "none" }], { duration: 380, easing: "cubic-bezier(.2,.8,.2,1)" });
        if (window.MO) {                                                 // the station's parts arrive one after another
          window.MO.words(nu.querySelector("h2"), { gap: 34, start: 120 });
          window.MO.reveal(Array.from(nu.querySelectorAll(".jr-st-body > *, .jr-links a")), { start: 160, gap: 45, y: 16 });
          const b = rail[i] && rail[i].querySelector("b");
          if (b && window.MO.on()) window.MO.anime.animate(b, { scale: [1.5, 1], ease: window.MO.spring({ bounce: 0.55, duration: 650 }) });
        }
      }
    }
    live.textContent = `Station ${i + 1} of ${N}: ${data.stations[i].name}. Carrying ${packet(i)}.`;
    if (o.focus) nu.querySelector("h2").focus({ preventScroll: true });
    const top = rig.getBoundingClientRect().top;                         // keep the rig in sight while riding
    if (top < -40 || top > innerHeight * 0.6) rig.scrollIntoView({ behavior: reduce() ? "auto" : "smooth", block: "start" });
    await moving;
    if (!alive(k)) return;
    await STATION[i](k, o.instant || reduce());
    if (i === 9 && memo.turn) { pkT.textContent = packet(9); clampPacket(); }
  }

  // ------------------------------------------------------------------ 1 input
  async function sInput(k, now) {
    const typed = $("#in-typed"), tpl = $("#in-templ"), box = $("#in-bytes"), bytes = J.input(Q).bytes;
    $("#in-nb").textContent = bytes.length;
    tpl.innerHTML = ""; box.innerHTML = "";
    const glyph = i => { let s = 0; for (const ch of Q) { const L = new TextEncoder().encode(ch).length; if (i < s + L) return i === s ? ch : "·"; s += L; } return ""; };
    if (now) typed.textContent = Q;
    else { typed.textContent = ""; for (const ch of Q) { typed.textContent += ch; if (!(await wait(28, k))) return; } }
    tpl.innerHTML = `<span class="mk">&lt;|user|&gt;</span><span class="q">${esc(Q)}</span><span class="mk">&lt;|assistant|&gt;</span>`;
    if (!now) { tpl.animate([{ transform: "translateY(-10px) scale(.96)" }, { transform: "none" }], 320); if (!(await wait(380, k))) return; }
    for (let i = 0; i < bytes.length; i++) {
      box.insertAdjacentHTML("beforeend", `<span class="b"><i>${bytes[i].toString(16).padStart(2, "0")}</i><small>${esc(glyph(i) === " " ? "␣" : glyph(i))}</small></span>`);
      if (!now && !(await wait(22, k))) return;
    }
  }
  // ------------------------------------------------------------------ 2 tokens
  async function sTokens(k, now) {
    const list = $("#tk-list"), t = toks(); $("#tk-n").textContent = t.length; list.innerHTML = "";
    for (const x of t) {
      const sp = x.piece.startsWith("<|");
      list.insertAdjacentHTML("beforeend", `<li class="${sp ? "sp" : ""}"><span class="p">${esc(vis(x.piece))}</span><span class="id">${x.id}</span></li>`);
      if (!now) { if (window.MO) window.MO.reveal(list.lastElementChild, { y: -14, scale: 0.85, spring: { bounce: 0.5, duration: 500 } }); if (!(await wait(110, k))) return; }
    }
  }
  // ------------------------------------------------------------------ 3 embedding
  async function sEmbed(k, now) {
    const t = toks(), ids = t.map(x => x.id), w = E.weights("aligned"), T = ids.length;
    const X = Array.from({ length: T }, (_, r) => Array.from({ length: D }, (_, i) => w["embed.tok"][ids[r] * D + i] + w["embed.pos"][r * D + i]));
    let mx = 0; X.forEach(r => r.forEach(v => (mx = Math.max(mx, Math.abs(v)))));
    const cv = $("#em-grid"), draw = upto => {
      const { g, W } = fit(cv, 0, 26 + T * 22); g.font = `12px ${css("--mono")}`; g.textBaseline = "middle"; g.textAlign = "right";
      const left = Math.min(120, Math.ceil(Math.max(...t.map(x => g.measureText(vis(x.piece)).width))) + 12), cw = (W - left - 4) / D, ch = 20;
      for (let r = 0; r < upto; r++) {
        g.fillStyle = css("--ink-2"); g.fillText(vis(t[r].piece), left - 8, 10 + r * 22);
        for (let i = 0; i < D; i++) { const [c, a] = inkOf(X[r][i], mx); g.fillStyle = css("--zero"); g.fillRect(left + i * cw, r * 22, cw - 0.6, ch); g.globalAlpha = a; g.fillStyle = c; g.fillRect(left + i * cw, r * 22, cw - 0.6, ch); g.globalAlpha = 1; }
      }
      g.textAlign = "left"; g.fillStyle = css("--ink-2"); g.fillText(`${D} numbers per token →`, left, T * 22 + 12);
    };
    for (let r = 1; r <= T; r++) {
      if (!now || r === T) draw(r);
      if (!now) { $("#em-cap").textContent = `Row ${r}: token ${t[r - 1].id}'s row of the token table plus position ${r - 1}'s row of the position table.`; if (!(await wait(140, k))) return; }
    }
    $("#em-cap").textContent = `${T} × ${D} = ${n(T * D)} numbers. The largest is ${mx.toFixed(3)} away from zero.`;
  }
  // ------------------------------------------------------------------ 4 the transformer you can rebuild
  const set = { blocks: [0, 1], off: new Set(), act: "gelu", residual: true, norm: true };
  const opts = () => ({ blocks: set.blocks, offHeads: [...set.off], act: set.act, residual: set.residual, norm: set.norm });
  let shape = "lesson";
  function tower() {
    const ord = set.blocks.slice().reverse(), actName = { gelu: "GELU", relu: "ReLU", none: "no bend" }[set.act];
    const out = [`<li class="cap" data-row="out"><b>Final norm, then the token table</b><span>${n(V)} scores for the next token</span></li>`];
    ord.forEach((l, j) => {
      const pos = set.blocks.length - j;
      out.push(`<li class="blk" data-row="b${pos}"><b>Block ${l}${set.blocks.indexOf(l) !== set.blocks.lastIndexOf(l) ? ` <small>pass ${pos}</small>` : ""}</b>
        <span class="lyr">MLP · ${FF} neurons · ${actName}${set.residual ? " · added" : " · replaces"}</span>
        <span class="lyr">Attention · <span class="heads">${Array.from({ length: H }, (_, h) => `<button type="button" class="hd" data-h="${l}.${h}" aria-pressed="${!set.off.has(`${l}.${h}`)}" aria-label="Block ${l} head ${h}">${h}</button>`).join("")}</span>${set.norm ? "" : " · no norm"}</span></li>`);
    });
    if (!set.blocks.length) out.push(`<li class="blk none"><b>No blocks</b><span class="lyr">the stream goes straight to the end</span></li>`);
    out.push(`<li class="cap" data-row="emb"><b>Embedding</b><span>${toks().length} × ${D} numbers in</span></li>`);
    $("#mc-tower").innerHTML = out.join("");
  }
  function machine(k, now) {
    tower();
    const m = J.machine(Q, opts()); memo.machine = m;
    TB.bars($("#mc-top"), m.top.slice(0, 5).map(x => ({ label: `<code>${esc(vis(x.piece))}</code>`, v: x.p, text: pct(x.p) })), { max: 1 });
    return m;
  }
  async function sMachine(k, now) {
    $("#mc-ans").textContent = "…";
    await new Promise(r => setTimeout(r, 0));
    const m = machine(k, now);
    if (!now) {
      const rows = $$("#mc-tower li").reverse();
      for (const r of rows) { r.classList.add("lit"); if (!(await wait(170, k))) return; r.classList.remove("lit"); }
    }
    await type($("#mc-ans"), m.answer || "(the model ends at once)", k, now);
    sky();
  }
  async function type(el, text, k, now, ms = 14) {
    if (now) { el.textContent = text; return true; }
    el.textContent = "";
    for (let i = 0; i < text.length; i += 2) { el.textContent = text.slice(0, i + 2); if (!(await wait(ms, k))) return false; }
    return true;
  }
  const rebuild = () => { const k = ++run; memo.machine = null; sMachine(k, true); };
  $("#mc-stack").addEventListener("click", e => { const b = e.target.closest("button[data-b]"); if (!b) return;
    $$("#mc-stack button").forEach(x => x.setAttribute("aria-pressed", x === b)); set.blocks = b.dataset.b ? b.dataset.b.split(",").map(Number) : []; rebuild(); });
  $("#mc-act").addEventListener("click", e => { const b = e.target.closest("button[data-a]"); if (!b) return;
    $$("#mc-act button").forEach(x => x.setAttribute("aria-pressed", x === b)); set.act = b.dataset.a; rebuild(); });
  $("#mc-sw").addEventListener("click", e => { const b = e.target.closest("button[data-s]"); if (!b) return;
    set[b.dataset.s] = !set[b.dataset.s]; b.setAttribute("aria-pressed", set[b.dataset.s]); rebuild(); });
  $("#mc-tower").addEventListener("click", e => { const b = e.target.closest("button.hd"); if (!b) return;
    const h = b.dataset.h; set.off.has(h) ? set.off.delete(h) : set.off.add(h); rebuild();
    requestAnimationFrame(() => { const nb = $(`#mc-tower button.hd[data-h="${h}"]`); if (nb) nb.focus(); }); });
  // real models' shapes: the same plan, more blocks, heads and width (shape only; weights not in this page)
  const SHAPES = ["lesson", "gpt2", "smollm2-360m", "llama-3-8b", "llama-3-70b", "gpt3"].map(k => C.PRESETS.find(p => p.key === k));
  $("#mc-real").insertAdjacentHTML("beforeend", SHAPES.map(p => `<button type="button" data-p="${p.key}" aria-pressed="${p.key === shape}">${esc(p.name.replace(" model", ""))}</button>`).join(""));
  $("#mc-real").addEventListener("click", e => { const b = e.target.closest("button[data-p]"); if (!b) return; shape = b.dataset.p; $$("#mc-real button").forEach(x => x.setAttribute("aria-pressed", x === b)); sky(); });
  function sky() {
    const p = SHAPES.find(x => x.key === shape), box = $("#mc-sky"), Lmax = 96, cols = p.L;
    const tall = Math.round(26 + 86 * Math.sqrt(p.d / 12288)), cellW = Math.max(3, Math.min(26, Math.floor(260 / Math.min(cols, Lmax))));
    box.innerHTML = `<div class="sky" style="--w:${cellW}px;--h:${tall}px">${Array.from({ length: cols }, (_, l) => "<i></i>").join("")}</div>`;
    $("#mc-sky-cap").textContent = `${p.name}: ${p.L} blocks, ${p.H} heads each, ${n(p.d)} numbers per token, ${n(p.vocab)} tokens${p.published ? `, ${n(p.published)} weights` : ""}. Column height grows with the width; shape only, these weights are not in this page.`;
    box.setAttribute("aria-label", `${p.name} drawn as ${p.L} blocks`);
  }

  // ------------------------------------------------------------------ 5 look inside a block
  let zoom = 0;
  async function sInside(k, now) {
    const m = memo.machine || machine(k, true), t = toks(), T = t.length;
    const seg = $("#in-blk");
    seg.querySelectorAll("button").forEach(b => b.remove());
    if (!set.blocks.length) { $("#in-maps").innerHTML = `<p class="small">No blocks in the stack: go back one station and put some in.</p>`; $("#in-mlp-cap").textContent = ""; fit($("#in-mlp"), 0, 10); return; }
    zoom = Math.min(zoom, set.blocks.length - 1);
    seg.insertAdjacentHTML("beforeend", set.blocks.map((l, j) => `<button type="button" data-z="${j}" aria-pressed="${j === zoom}">pass ${j + 1}: block ${l}</button>`).join(""));
    const l = set.blocks[zoom], A = m.att[zoom], acts = m.acts[zoom];
    const box = $("#in-maps"); box.innerHTML = A.map((_, h) => `<figure><canvas width="160" height="160" data-h="${h}" role="img" aria-label="Block ${l} head ${h} attention map"></canvas><figcaption>head ${h}${set.off.has(`${l}.${h}`) ? " · off" : ""}</figcaption></figure>`).join("");
    const cvs = $$("#in-maps canvas");
    const paint = upto => cvs.forEach((cv, h) => {
      const { g, W } = fit(cv, 1), c = W / T, rows = A[h];
      g.fillStyle = css("--zero"); g.fillRect(0, 0, W, W);
      if (!rows.length) { g.fillStyle = css("--ink-2"); g.font = `12px ${css("--mono")}`; g.textAlign = "center"; g.fillText("switched off", W / 2, W / 2); return; }
      for (let i = 0; i < upto; i++) for (let j = 0; j <= i; j++) { g.globalAlpha = Math.sqrt(rows[i][j]); g.fillStyle = css("--a-picture"); g.fillRect(j * c, i * c, c - 0.8, c - 0.8); }
      g.globalAlpha = 1; g.strokeStyle = css("--line-strong"); g.lineWidth = 1; g.strokeRect(0.5, 0.5, W - 1, W - 1);
    });
    for (let r = 1; r <= T; r++) { if (!now || r === T) paint(r); if (!now && !(await wait(90, k))) return; }
    const last = T - 1, reads = A.map((rows, h) => rows.length ? { h, j: rows[last].indexOf(Math.max(...rows[last])), p: Math.max(...rows[last]) } : null).filter(Boolean);
    $("#in-cap").textContent = reads.length ? `At the last token (${vis(t[last].piece)}), block ${l}: ` + reads.map(x => `head ${x.h} reads ${vis(t[x.j].piece)} most (${pct(x.p)})`).join("; ") + "." : `Every head of block ${l} is switched off.`;
    const g0 = acts.subarray(last * FF, (last + 1) * FF), mx = Math.max(1e-9, ...Array.from(g0, Math.abs)), on = Array.from(g0).filter(v => v > 0.1 * mx).length;
    const grow = s => { const { g, W, H: Hh } = fit($("#in-mlp"), 0, 90), bw = W / FF, mid = Hh / 2;
      for (let j = 0; j < FF; j++) { const v = g0[j] * s, h = (Math.abs(v) / mx) * (mid - 4); g.fillStyle = v >= 0 ? css("--pos") : css("--neg"); g.fillRect(j * bw, v >= 0 ? mid - h : mid, Math.max(1, bw - 0.5), h); }
      g.fillStyle = css("--line-strong"); g.fillRect(0, mid, W, 1); };
    if (now) grow(1); else for (let s = 1; s <= 8; s++) { grow(s / 8); if (!(await wait(40, k))) return; }
    $("#in-mlp-cap").textContent = `Block ${l}, last token: ${on} of ${FF} neurons above a tenth of the strongest (${mx.toFixed(2)}).`;
  }
  $("#in-blk").addEventListener("click", e => { const b = e.target.closest("button[data-z]"); if (!b) return; zoom = +b.dataset.z; const k = ++run; sInside(k, false); });

  // ------------------------------------------------------------------ 6 pretraining (the recorded run)
  async function sPretrain(k, now) {
    const L = data.log, cv = $("#pt-curve"), top = Math.max(...L.train) * 1.02, last = L.steps[L.steps.length - 1];
    const draw = upto => {
      const { g, W, H: Hh } = fit(cv, 0.42, 220), l = 40, r = 22, t = 10, b = 26, X = s => l + (s / last) * (W - l - r), Y = v => t + (1 - v / top) * (Hh - t - b);
      g.strokeStyle = css("--line"); g.fillStyle = css("--ink-2"); g.font = `11.5px ${css("--mono")}`; g.lineWidth = 1;
      for (let v = 0; v <= top; v += 2) { g.beginPath(); g.moveTo(l, Y(v)); g.lineTo(W - r, Y(v)); g.stroke(); g.textAlign = "right"; g.fillText(v, l - 6, Y(v) + 4); }
      g.textAlign = "center"; [0, 500, 1000, 1500].forEach(s => g.fillText(s, X(Math.min(s, last)), Hh - 8));
      g.strokeStyle = css("--a-picture"); g.lineWidth = 2; g.beginPath();
      L.steps.forEach((s, i) => { if (s > upto) return; i ? g.lineTo(X(s), Y(L.train[i])) : g.moveTo(X(s), Y(L.train[i])); }); g.stroke();
      g.fillStyle = css("--accent"); L.vsteps.forEach((s, i) => { if (s <= upto) { g.beginPath(); g.arc(X(s), Y(L.val[i]), 3.2, 0, 7); g.fill(); } });
      L.samples.forEach(s => { if (s.step <= upto) { g.strokeStyle = css("--ink-2"); g.setLineDash([3, 3]); g.beginPath(); g.moveTo(X(s.step), t); g.lineTo(X(s.step), Hh - b); g.stroke(); g.setLineDash([]); } });
    };
    const say = upto => { const s = L.samples.filter(x => x.step <= upto).pop(); if (s) $("#pt-sample").innerHTML = `<b>step ${s.step}</b> ${esc(clean(s.text))}`; };
    const F = 40;
    for (let f = 1; f <= F; f++) { const upto = (f / F) * last; if (!now || f === F) { draw(upto); say(upto); } if (!now && !(await wait(55, k))) return; }
    $("#pt-cap").textContent = `Training loss (line) from ${L.train[0].toFixed(2)} to ${L.train[L.train.length - 1].toFixed(2)}; held-out loss (dots) ends at ${L.val[L.val.length - 1].toFixed(2)}. Dashed lines: when the run wrote a sample. Recorded, not rerun here.`;
  }

  // ------------------------------------------------------------------ 7 backpropagation, live
  async function sBackprop(k, now) {
    const logBox = $("#bp-log"), gbox = $("#bp-grad"); logBox.innerHTML = ""; $("#bp-cap").textContent = "Loading the base model…";
    await new Promise(r => setTimeout(r, 30)); if (!alive(k)) return;
    const tch = J.teacher(Q), rows = J.ROWS.slice().reverse(); let first = null, hit = -1;
    const grad = (rec, lit) => {
      const g = rec.grads.slice().reverse(), mx = first ? Math.max(...first) : Math.max(...g);
      gbox.innerHTML = `<p class="gh">gradient arriving, end → start</p>` + rows.map((r, j) => `<div class="gr${j === lit ? " lit" : ""}"><span>${r}</span><span class="t"><i style="transform:scaleX(${Math.min(1, Math.sqrt(g[j] / mx)).toFixed(4)})"></i></span><span class="v">${g[j].toFixed(3)}</span></div>`).join("");
    };
    for (let s = 0; s <= 8; s++) {
      const rec = tch.next(); if (!first) first = rec.grads.slice().reverse();
      if (!alive(k)) return;
      if (now) grad(rec, -1); else for (let j = 0; j < rows.length; j++) { grad(rec, j); if (!(await wait(60, k))) return; }
      logBox.insertAdjacentHTML("beforeend", `<li${rec.hit ? ' class="hit"' : ""}><span class="n">step ${rec.step}</span><span class="l"><i style="transform:scaleX(${Math.min(1, rec.loss / 5).toFixed(3)})"></i>${rec.loss.toFixed(3)}</span><span class="a">${esc(clean(rec.said)).slice(0, 90)}</span></li>`);
      if (rec.hit && hit < 0) hit = rec.step;
      $("#bp-cap").textContent = `Step ${rec.step}: loss ${rec.loss.toFixed(3)} on the ${tch.answerTokens} answer tokens.` + (hit >= 0 ? ` Word for word since step ${hit}.` : "");
      if (!now && !(await wait(260, k))) return;
      await new Promise(r => setTimeout(r, 0));
    }
    $("#bp-cap").textContent = `Target: "${tch.goal}". ` + (hit >= 0 ? `The base model says it word for word from step ${hit}, step size ${tch.lr}.` : `Not reached in 8 steps at step size ${tch.lr}.`);
  }

  // ------------------------------------------------------------------ 8 alignment: three versions
  async function sAlign(k, now) {
    const box = $("#al-vers");
    if (!memo.vers) { box.innerHTML = `<li class="small">Running three models…</li>`; await new Promise(r => setTimeout(r, 30)); if (!alive(k)) return; }
    const v = get("vers", () => J.versions(Q));
    const NAMES = [["base", "Base", "pretraining only"], ["sft", "SFT", "+ supervised fine-tuning on conversations"], ["aligned", "Aligned", "+ DPO, self-improvement and distillation"]];
    box.innerHTML = NAMES.map(([key, name, how]) => `<li data-v="${key}"><h3>${name} <small>${how}</small></h3><div class="bars mini">${v[key].first.map(x => `<div class="r"><span><code>${esc(vis(x.piece))}</code></span><span class="t"><i style="transform:scaleX(${x.p.toFixed(4)})"></i></span><span class="v">${pct(x.p)}</span></div>`).join("")}</div><p class="jr-answer"></p></li>`).join("");
    for (const [key] of NAMES) { const el = box.querySelector(`[data-v="${key}"] .jr-answer`); if (!(await type(el, clean(v[key].text), k, now, 10))) return; if (!now && !(await wait(250, k))) return; }
  }

  // ------------------------------------------------------------------ 9 sampling
  let logits = null;
  function bars(tau) {
    if (!logits || logits.q !== Q) logits = { q: Q, z: E.logitsFor("aligned", E.encode(E.formatPrompt(Q))) };
    const top = TB.top(TB.softmax(logits.z, tau), 8);
    $("#sa-tau-v").textContent = tau.toFixed(1);
    TB.bars($("#sa-top"), top.map(x => ({ label: `<code>${esc(vis(x.piece))}</code>`, v: x.p, text: pct(x.p) })), { max: 1 });
  }
  function draws() {
    const tau = +$("#sa-tau").value, d = J.draw(Q, tau, 4);
    $("#sa-draws").innerHTML = d.answers.map(a => `<li><span class="seed">seed ${a.seed}</span><span>${esc(clean(a.text)) || "(ended at once)"}</span></li>`).join("");
  }
  $("#sa-tau").addEventListener("input", () => bars(+$("#sa-tau").value));
  $("#sa-draw").addEventListener("click", draws);
  async function sSample(k, now) {
    if (!now) for (const t of [0.2, 0.4, 0.6, 0.9, 1.2, 1.6, 2, 1.6, 1.2, 1]) { $("#sa-tau").value = t; bars(t); if (!(await wait(160, k))) return; }
    $("#sa-tau").value = 1; bars(1); draws();
  }

  // ------------------------------------------------------------------ 10 final output: the harness
  async function sOutput(k, now) {
    const box = $("#ou-turn"), fin = $("#ou-final"); box.innerHTML = ""; fin.textContent = "";
    const t = get("turn", () => J.turn(Q)), rows = [];
    t.steps.forEach((s, i) => {
      rows.push({ who: "model", html: `The model writes <code>${esc(s.reply)}</code>` });
      if (s.tool) rows.push({ who: "harness", html: `The harness runs the <b>${esc(s.tool)}</b> tool for <b>${esc(s.arg || "")}</b> and gets <q>${esc(s.result || "")}</q>` });
    });
    for (const r of rows) { box.insertAdjacentHTML("beforeend", `<li class="${r.who}"><span class="who">${r.who}</span><span>${r.html}</span></li>`); if (!now) { box.lastElementChild.animate([{ opacity: 0, transform: "translateX(-16px)" }, { opacity: 1, transform: "none" }], 300); if (!(await wait(700, k))) return; } }
    await type(fin, t.answer, k, now, 22);
    if (!now) fin.animate([{ transform: "scale(.96)" }, { transform: "scale(1.02)" }, { transform: "none" }], 420);
  }
  $("#ou-again").addEventListener("click", () => go(0, { focus: true }));

  const STATION = [sInput, sTokens, sEmbed, sMachine, sInside, sPretrain, sBackprop, sAlign, sSample, sOutput];

  // ------------------------------------------------------------------ controls
  const playBtn = $("#jr-play");
  async function ride() {
    if (playing) { playing = false; run++; playBtn.textContent = "Play the journey"; return; }
    if (reduce()) { for (let i = 0; i < N; i++) await STATION[i](++run, true); go(N - 1, { instant: true }); return; }
    playing = true; playBtn.textContent = "Stop";
    for (let i = cur === N - 1 ? 0 : cur; i < N && playing; i++) {
      await go(i); if (!playing) break;
      await new Promise(r => setTimeout(r, 1400));
    }
    playing = false; playBtn.textContent = "Play the journey";
  }
  const stop = () => { if (playing) { playing = false; playBtn.textContent = "Play the journey"; } };
  playBtn.addEventListener("click", ride);
  $("#jr-next").addEventListener("click", () => { stop(); go(cur + 1); });
  $("#jr-back").addEventListener("click", () => { stop(); go(cur - 1); });
  rail.forEach((b, i) => b.addEventListener("click", () => { stop(); go(i); }));
  doc.addEventListener("keydown", e => {
    if (e.altKey || e.ctrlKey || e.metaKey || /^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName)) return;
    if (e.key === "ArrowRight") { stop(); go(cur + 1); e.preventDefault(); } else if (e.key === "ArrowLeft") { stop(); go(cur - 1); e.preventDefault(); }
  });
  $("#jr-ask").addEventListener("submit", e => {
    e.preventDefault(); const q = $("#jr-q").value.trim();
    if (!q) { $("#jr-ask-note").textContent = "Type a question first."; return; }
    const ids = E.encode(E.formatPrompt(q));
    if (ids.length > cfg.context_length - 24) { $("#jr-ask-note").textContent = `That is ${ids.length} tokens; keep it under ${cfg.context_length - 24} so the answer fits in the ${cfg.context_length}-token window.`; return; }
    Q = q; memo = {}; logits = null; stop();
    $("#jr-ask-note").textContent = `${ids.length} tokens. The ride starts again with your question.`;
    pkT.textContent = packet(0);
    if (cur === 0) { run++; sInput(run, false); } else go(0);
  });
  addEventListener("resize", () => { park(cur); clampPacket(); });
  addEventListener("hashchange", () => { const h = /^#station-(\d+)$/.exec(location.hash); if (h && +h[1] - 1 !== cur) { stop(); go(Math.min(N, Math.max(1, +h[1])) - 1); } });
  if (TB.onTheme) TB.onTheme(() => { const k = ++run; STATION[cur](k, true); });

  // start at the station in the address (#station-4), parked, with its picture drawn
  const m = /^#station-(\d+)$/.exec(location.hash), start = m ? Math.min(N, Math.max(1, +m[1])) - 1 : 0;
  if (start) { sts[0].hidden = true; sts[start].hidden = false; cur = start; }
  rail.forEach((b, j) => { b.toggleAttribute("aria-current", false); if (j === cur) b.setAttribute("aria-current", "step"); b.classList.toggle("past", j < cur); });
  $("#jr-back").disabled = cur === 0; $("#jr-next").disabled = cur === N - 1;
  park(cur); pkT.textContent = packet(cur); clampPacket();
  STATION[cur](++run, !!start || reduce());
})();
