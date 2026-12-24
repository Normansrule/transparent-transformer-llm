/* Track E: finish my sentence. The picture plays the lesson model's answer token by token (TB.forward in your
   browser, real chances and real attention); the try angle streams from the real open model(s) on 127.0.0.1:8765
   when they run (transparent_transformer/complete.py), else from the lesson model, and says which. For every new
   token, lines run back to the earlier tokens it looked at most: its attention row, averaged over every head of
   every block, with the first token (where models of this kind park spare attention) reported apart. */
(function () {
  "use strict";
  const $ = s => document.querySelector(s), $$ = s => Array.from(document.querySelectorAll(s));
  const TB = window.TB, E = window.Engine, Q = "What is the weather in Los Angeles?", END = E.encode("<|end|>")[0];
  const URL = "http://127.0.0.1:8765", reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
  const show = s => esc(JSON.stringify(s));
  const pc = v => (v < 0.001 ? "<0.1" : (100 * v).toFixed(1)) + "%";
  const css = k => getComputedStyle(document.documentElement).getPropertyValue(k).trim();
  const wait = ms => new Promise(r => setTimeout(r, reduce ? 0 : ms));

  // one greedy or sampled step of the lesson model, with its real chances and where it looked
  function lessonStep(ids, temp) {
    const keep = ids.slice(-(E.config.context_length - 1)), off = ids.length - keep.length, att = [];
    const r = TB.forward(keep, { att }), p = r.probs, T = keep.length;
    let k = r.top[0].id;
    if (temp > 0) { const q = TB.softmax(r.logits, temp); let u = Math.random(), a = 0; for (k = 0; k < q.length - 1; k++) { a += q[k]; if (u < a) break; } }
    const row = new Float64Array(T);
    for (const layer of att) for (const head of layer) for (let j = 0; j < T; j++) row[j] += head[T - 1][j] / (att.length * layer.length);
    const order = Array.from({ length: T - 1 }, (_, j) => j + 1).sort((a, b) => row[b] - row[a]).slice(0, 4);
    const H = -p.reduce((s, v) => s + (v > 0 ? v * Math.log(v) : 0), 0);
    return { id: k, piece: E.piece(k), p: p[k], top: r.top.slice(0, 5).map(t => [t.piece, t.p]), entropy: H, stop: k === END,
             att: order.map(j => [j + off, row[j]]), first: row[0] };
  }
  // the same rule as complete.py's sentence_done: . ! or ? at the end (not a decimal point), or words then a line break
  function sentenceDone(said) {
    const t = said.replace(/ +$/, "");
    if (said.trim() && said.endsWith("\n")) return true;
    const m = /[.!?]["')\]]*\s*$/.exec(t);
    if (!m || !/\p{L}/u.test(t)) return false;
    return !(t[m.index] === "." && m.index > 0 && /\d/.test(t[m.index - 1]));
  }
  const span = (piece, pos) => `<span class="cm-p" data-pos="${pos}">${esc(piece)}</span>`;
  const chip = (rec, i, pos) => `<button type="button" class="cm-tok" data-i="${i}" data-pos="${pos}" style="--c:${Math.min(0.34, 0.05 + 0.29 * rec.p).toFixed(3)}" aria-label="${esc(rec.piece)}, chance ${pc(rec.p)}">${esc(rec.piece)}</button>`;
  const barsFor = (box, rec) => TB.bars(box, rec.top.map(([piece, p]) => ({ label: show(piece), v: p, text: pc(p), bar: piece === rec.piece ? "" : "ghost-b" })), { max: 1 });
  const where = (box, pos) => box.querySelector(`[data-pos="${pos}"]`);
  const looked = (box, rec) => rec.att.filter(([pos]) => where(box, pos)).map(([pos, w]) => `${JSON.stringify(where(box, pos).textContent)} ${pc(w)}`).join(", ");

  // lines from one token back to the tokens it looked at, on a canvas laid over the text
  function lines(box, cv, rec, pos) {
    const r = devicePixelRatio || 1, W = box.clientWidth, H = box.clientHeight;
    cv.width = W * r; cv.height = H * r; cv.style.width = W + "px"; cv.style.height = H + "px";
    const g = cv.getContext("2d"); g.setTransform(r, 0, 0, r, 0, 0); g.clearRect(0, 0, W, H);
    box.querySelectorAll(".cm-look").forEach(e => { e.classList.remove("cm-look"); e.style.removeProperty("--b"); });
    if (!rec || !rec.att) return;
    const at = where(box, pos); if (!at) return;
    const o = box.getBoundingClientRect(), a = at.getBoundingClientRect(), ax = a.left - o.left + a.width / 2, ay = a.top - o.top + 2;
    const top = Math.max(...rec.att.map(x => x[1]), 1e-9);
    g.strokeStyle = css("--a-hand"); g.lineCap = "round";
    for (const [p, w] of rec.att) {
      const el = where(box, p); if (!el) continue;
      el.classList.add("cm-look"); el.style.setProperty("--b", (0.12 + 0.3 * w / top).toFixed(3));
      const b = el.getBoundingClientRect(), bx = b.left - o.left + b.width / 2, by = b.top - o.top + 2, lift = 10 + Math.min(18, Math.abs(ax - bx) * 0.12);
      g.globalAlpha = 0.35 + 0.65 * w / top; g.lineWidth = 1 + 3.5 * w / top;
      g.beginPath(); g.moveTo(ax, ay); g.bezierCurveTo(ax, ay - lift, bx, by - lift, bx, by); g.stroke();
    }
    g.globalAlpha = 1;
  }

  // ---------------------------------------------------------------- picture: the lesson model in motion
  const plOut = $("#pl-out"), plCv = $("#pl-lines"), pl = { ids: null, n0: 0, recs: [], busy: false };
  function plReset() {
    pl.ids = E.encode(E.formatPrompt(Q)); pl.n0 = pl.ids.length; pl.recs = [];
    plOut.innerHTML = pl.ids.map((id, k) => span(E.piece(id), k)).join("") + " ";
    $("#pl-bars").innerHTML = ""; lines(plOut, plCv, null);
    $("#pl-cap").textContent = "Press Play to watch the lesson model answer, one token at a time.";
  }
  function plStep() {
    if (pl.recs.length && pl.recs[pl.recs.length - 1].stop) plReset();
    const rec = lessonStep(pl.ids, 0), pos = pl.ids.length;
    pl.recs.push(rec);
    if (!rec.stop) { pl.ids.push(rec.id); plOut.insertAdjacentHTML("beforeend", chip(rec, pl.recs.length - 1, pos)); lines(plOut, plCv, rec, pos); }
    else lines(plOut, plCv, null);
    barsFor($("#pl-bars"), rec);
    const lp = pl.recs.reduce((a, r) => a + Math.log(r.p), 0);
    $("#pl-cap").textContent = rec.stop
      ? `The end marker wins with ${pc(rec.p)}: the answer is done. ${pl.recs.length} steps, total log chance ${lp.toFixed(3)}.`
      : `Step ${pl.recs.length}: ${JSON.stringify(rec.piece)} with ${pc(rec.p)}, runner-up ${JSON.stringify(rec.top[1][0])} with ${pc(rec.top[1][1])}. It looked most at ${looked(plOut, rec)} (the first token took ${pc(rec.first)}).`;
    return rec;
  }
  $("#pl-step").addEventListener("click", () => { if (!pl.busy) plStep(); });
  $("#pl-go").addEventListener("click", async () => {
    if (pl.busy) return; pl.busy = true; plReset();
    for (let n = 0; n < 40; n++) { const r = plStep(); await wait(520); if (r.stop) break; }
    pl.busy = false;
  });
  plReset();
  const first = lessonStep(E.encode(E.formatPrompt(Q)), 0);
  $("#hand-ok").innerHTML = `${TB.tick}<span>Recomputed in your browser: step 1 is ${esc(JSON.stringify(first.piece))} with chance ${first.p.toFixed(9)}.</span>`;

  // ---------------------------------------------------------------- try: the real model(s), or the lesson model
  const out = $("#cm-out"), cv = $("#cm-lines");
  let mode = "complete", info = null, model = null, ctl = null, recs = [], n0 = 0;
  const status = t => { $("#cm-model").innerHTML = t; };
  const desc = m => `<b>${esc(m.name)}</b>, ${(m.params / 1e6).toFixed(0)} million parameters, ${m.layers} blocks`;
  function pickers() {
    const ms = info ? info.models || [info] : [];
    $("#cm-models").hidden = ms.length < 2;
    $("#cm-models").innerHTML = `<span class="seg-l">Model</span>` + ms.map(m => `<button type="button" data-model="${esc(m.name)}" aria-pressed="${m.name === model.name}">${esc(m.name)}</button>`).join("");
    $$("[data-model]").forEach(b => b.addEventListener("click", () => { model = ms.find(m => m.name === b.dataset.model); pickers(); status(`${TB.tick}<span>Connected: ${desc(model)}, running on your computer.</span>`); }));
  }
  async function check() {
    status("Looking for the real model on your computer…");
    try {
      const r = await fetch(URL + "/api/info", { signal: AbortSignal.timeout(1500) });
      info = await r.json(); model = (info.models || [info])[0];
      status(`${TB.tick}<span>Connected: ${desc(model)}, running on your computer.</span>`);
      $("#cm-setup").open = false;
    } catch (e) {
      info = model = null;
      status("No real model found on this computer, so the lesson model (153,344 parameters, weather chat only) answers instead. Open the box above to run the real one.");
    }
    if (info) pickers(); else $("#cm-models").hidden = true;
  }
  const label = () => (model ? model.name : "the lesson model"), Label = () => (model ? model.name : "The lesson model");
  function addTok(rec) {
    recs.push(rec);
    if (!rec.stop) { const pos = n0 + recs.length - 1; out.insertAdjacentHTML("beforeend", chip(rec, recs.length - 1, pos)); lines(out, cv, rec, pos); }
    spark();
  }
  function spark() {
    const c = $("#cm-spark"), r = devicePixelRatio || 1, W = c.clientWidth || 720, H = 90;
    c.width = W * r; c.height = H * r; c.style.height = H + "px";
    const g = c.getContext("2d"); g.setTransform(r, 0, 0, r, 0, 0); g.clearRect(0, 0, W, H);
    g.strokeStyle = css("--line"); g.beginPath(); g.moveTo(0, H - 14.5); g.lineTo(W, H - 14.5); g.moveTo(0, 6.5); g.lineTo(W, 6.5); g.stroke();
    g.fillStyle = css("--ink-2"); g.font = `11px ${css("--mono")}`; g.fillText("chance 1", 4, 18); g.fillText("0", 4, H - 18);
    const n = Math.max(recs.length, 20), bw = (W - 64) / n;
    recs.forEach((rec, i) => { const h = rec.p * (H - 22); g.fillStyle = css(rec.p >= 0.5 ? "--accent" : "--a-hand"); g.fillRect(60 + i * bw + 1, H - 14 - h, Math.max(1, bw - 2), h); });
  }
  function explain(i) {
    const rec = recs[i]; if (!rec) return;
    $$("#cm-out .cm-tok").forEach(b => b.setAttribute("aria-pressed", b.dataset.i == i));
    barsFor($("#cm-bars"), rec); lines(out, cv, rec, n0 + i);
    const rival = rec.top.find(t => t[0] !== rec.piece);
    $("#cm-cap").textContent = `${JSON.stringify(rec.piece)} won with ${pc(rec.p)}${rival ? `; runner-up ${JSON.stringify(rival[0])} with ${pc(rival[1])}` : ""}. Uncertainty there: ${rec.entropy.toFixed(2)} nats.` +
      (rec.att && rec.att.length ? ` It looked most at ${looked(out, rec)}; the first token took ${pc(rec.first)}.` : "");
  }
  out.addEventListener("click", e => { const b = e.target.closest(".cm-tok"); if (b) explain(+b.dataset.i); });
  out.addEventListener("focusin", e => { const b = e.target.closest(".cm-tok"); if (b) explain(+b.dataset.i); });

  async function run(e) {
    if (e) e.preventDefault();
    if (ctl) ctl.abort();
    const text = $("#cm-in").value.trim(); if (!text) return;
    const temp = +$("#cm-t").value, n = +$("#cm-n").value, until = mode === "complete" && $("#cm-end").checked ? "sentence" : null, t0 = performance.now(), mine = new AbortController(); ctl = mine;
    recs = []; n0 = 0; out.innerHTML = ""; lines(out, cv, null);
    $("#cm-bars").innerHTML = ""; $("#cm-stop").disabled = false; spark();
    $("#cm-cap").textContent = `Asking ${label()}…`;
    try {
      if (model) {
        const r = await fetch(URL + "/api/complete", { method: "POST", headers: { "Content-Type": "application/json" }, signal: mine.signal,
          body: JSON.stringify({ text, mode, model: model.name, max_new: n, temperature: temp, seed: Math.floor(Math.random() * 1e6), until }) });
        if (!r.ok) throw new Error((await r.json()).error || r.status);
        const rd = r.body.getReader(), dec = new TextDecoder(); let buf = "";
        for (;;) {
          const { value, done } = await rd.read(); if (done) break;
          buf += dec.decode(value, { stream: true }); let i;
          while ((i = buf.indexOf("\n")) >= 0) {
            const line = buf.slice(0, i); buf = buf.slice(i + 1); if (!line) continue;
            const rec = JSON.parse(line);
            if ("id" in rec) addTok(rec);
            else if (rec.pieces) { n0 = rec.pieces.length; out.innerHTML = rec.pieces.map((p, k) => span(p, k)).join(""); }
            else if (rec.done) finish(rec.tokens, rec.seconds);
          }
        }
      } else {
        const ids = E.encode(mode === "answer" ? E.formatPrompt(text) : text);
        if (!ids.length) return;
        n0 = ids.length; out.innerHTML = ids.map((id, k) => span(E.piece(id), k)).join("");
        let said = "";
        for (let k = 0; k < n && !mine.signal.aborted; k++) {
          const rec = lessonStep(ids, temp); said += rec.piece;
          if (until && !rec.stop && sentenceDone(said)) rec.end = "sentence";
          addTok(rec); if (rec.stop || rec.end) break; ids.push(rec.id); await wait(70);
        }
        finish(recs.length, (performance.now() - t0) / 1000);
      }
    } catch (err) {
      if (err.name !== "AbortError") { $("#cm-cap").textContent = `The model stopped: ${err.message}. Press Check again.`; info = model = null; }
    }
    if (ctl === mine) { ctl = null; $("#cm-stop").disabled = true; }
  }
  function finish(nTok, secs) {
    const lp = recs.reduce((a, r) => a + Math.log(r.p), 0), ppl = recs.length ? Math.exp(-lp / recs.length) : 0;
    const last = recs[recs.length - 1], why = !last ? "" : last.end === "sentence" ? " Stopped at the end of the sentence." : last.stop ? " Stopped at the end marker." : " Stopped at the token limit.";
    $("#cm-cap").textContent = `${Label()}: ${nTok} tokens in ${secs.toFixed(2)} s (${(nTok / Math.max(secs, 1e-3)).toFixed(1)} per second), perplexity ${ppl.toFixed(2)}.${why} Click any word to see what nearly won and what it looked at.`;
  }
  $$("[data-mode]").forEach(b => b.addEventListener("click", () => {
    mode = b.dataset.mode; $$("[data-mode]").forEach(o => o.setAttribute("aria-pressed", o === b));
    $("#cm-in").value = mode === "answer" ? (model ? "Why is the sky blue?" : Q) : (model ? "The capital of France is" : "The weather in Los Angeles is");
  }));
  $("#cm-form").addEventListener("submit", run);
  $("#cm-stop").addEventListener("click", () => { if (ctl) ctl.abort(); });
  $("#cm-check").addEventListener("click", check);
  const sl = () => { $("#v-cm-t").textContent = (+$("#cm-t").value).toFixed(2); $("#v-cm-n").textContent = $("#cm-n").value; };
  ["#cm-t", "#cm-n"].forEach(s => $(s).addEventListener("input", sl)); sl();
  const redraw = () => {
    spark();
    const sel = $("#cm-out .cm-tok[aria-pressed=true]"), last = recs.length - (recs.length && recs[recs.length - 1].stop ? 2 : 1);
    const i = sel ? +sel.dataset.i : last; lines(out, cv, recs[i], n0 + i);
    const pi = pl.recs.length - (pl.recs.length && pl.recs[pl.recs.length - 1].stop ? 2 : 1); lines(plOut, plCv, pl.recs[pi], pl.n0 + pi);
  };
  TB.onTheme(redraw); addEventListener("resize", redraw);
  check().then(() => { if (!model) $("#cm-in").value = "The weather in Los Angeles is"; run(); });
})();
