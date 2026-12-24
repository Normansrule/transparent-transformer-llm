/* Track E: recall. The recorded race (race_record.js) replayed as accuracy curves, each design's memory, one recorded
   accuracy rerun in the browser, and new lists answered by the five trained models (grad.js, recorded weights). */
(function () {
  "use strict";
  const $ = s => document.querySelector(s), $$ = s => Array.from(document.querySelectorAll(s));
  const G = window.Grad, REC = window.RACE_RECORD, TB = window.TB, KINDS = Object.keys(G.SPECIES);
  const css = k => getComputedStyle(document.documentElement).getPropertyValue(k).trim();
  const pc = v => Math.round(100 * v) + "%";
  const short = k => G.SPECIES[k].name.replace(/ \(.*\)$/, "").replace("Selective state space", "State space").replace("Hybrid: state space, then attention", "Hybrid");
  const DASH = { attention: [], linear: [8, 4], ssm: [2, 3], hybrid: [10, 3, 2, 3], window: [5, 5] };
  const b64 = s => { const bin = atob(s), u = new Uint8Array(bin.length); for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i); return new Float32Array(u.buffer); };
  const nets = {};
  const net = k => { if (!nets[k]) { const n = new G.Net(k, REC.cfg); REC.species[k].weights.map(b64).forEach((w, i) => n.params[i].data.set(w)); nets[k] = n; } return nets[k]; };

  // ------------------------------------------------------------ picture: the race replayed
  const n = REC.species.attention.curve.length;
  let pi = REC.test_pairs.length - 1, shown = n;
  function race(upto) {
    shown = upto;
    const cv = $("#rc-race"), r = devicePixelRatio || 1, W = cv.clientWidth || 720, H = 300, L = 40, R = 12, Tp = 12, B = 34;
    cv.width = W * r; cv.height = H * r; cv.style.height = H + "px";
    const g = cv.getContext("2d"); g.setTransform(r, 0, 0, r, 0, 0); g.clearRect(0, 0, W, H);
    const x = s => L + (W - L - R) * s / REC.steps, y = a => Tp + (H - Tp - B) * (1 - a);
    g.font = `12px ${css("--mono")}`; g.fillStyle = css("--ink-2"); g.strokeStyle = css("--line"); g.lineWidth = 1;
    for (const a of [0, 0.25, 0.5, 0.75, 1]) { g.beginPath(); g.moveTo(L, y(a)); g.lineTo(W - R, y(a)); g.stroke(); g.fillText(pc(a), 2, y(a) + 4); }
    for (let s = 0; s <= REC.steps; s += 500) g.fillText(String(s), Math.min(x(s) - 8, W - R - 30), H - B + 16);
    g.fillText("training step", L, H - 4);
    g.setLineDash([2, 4]); g.strokeStyle = css("--ink-2"); g.beginPath(); g.moveTo(L, y(1 / REC.cfg.V)); g.lineTo(W - R, y(1 / REC.cfg.V)); g.stroke(); g.setLineDash([]);
    for (const k of KINDS) {
      const c = REC.species[k].curve.slice(0, upto), col = css(`--rc-${k}`);
      if (!c.length) continue;
      g.strokeStyle = col; g.fillStyle = col; g.lineWidth = 2.5; g.setLineDash(DASH[k]);
      g.beginPath(); g.moveTo(x(0), y(1 / REC.cfg.V));
      c.forEach(([s, acc]) => g.lineTo(x(s), y(acc[pi])));
      g.stroke(); g.setLineDash([]);
      const [s, acc] = c[c.length - 1]; g.beginPath(); g.arc(x(s), y(acc[pi]), 4, 0, 7); g.fill();
      if (upto === n) { g.lineWidth = 2; g.beginPath(); g.arc(x(REC.steps), y(REC.species[k].final[pi]), 7, 0, 7); g.stroke(); }   // the final test, 256 lists
    }
    const p = REC.test_pairs[pi], at = upto ? REC.species.attention.curve[upto - 1][0] : 0;
    const now = KINDS.map(k => { const c = REC.species[k].curve[upto - 1]; return [k, upto === n ? REC.species[k].final[pi] : c ? c[1][pi] : 0]; }).sort((a, b) => b[1] - a[1]);
    $("#rc-key").innerHTML = now.map(([k, a]) => `<li style="--c: var(--rc-${k})"><svg viewBox="0 0 28 8" aria-hidden="true"><line x1="1" y1="4" x2="27" y2="4" stroke-dasharray="${DASH[k].join(" ")}"/></svg>${short(k)} <b>${upto ? pc(a) : "–"}</b></li>`).join("");
    $("#rc-cap").textContent = !upto ? `Lists of ${p} pairs. Press Play to replay the race.`
      : upto < REC.species.attention.curve.length ? `Step ${at} of ${REC.steps}, lists of ${p} pairs: ${now.map(([k, a]) => `${short(k)} ${pc(a)}`).join(", ")}.`
      : `After all ${REC.steps} steps, the final test on 256 new ${p}-pair lists (rings): ${now.map(([k, a]) => `${short(k)} ${pc(a)}`).join(", ")}. Guessing gets ${pc(1 / REC.cfg.V)}.`;
  }
  const play = PLAY.bind($("#rc-play"), { n: n + 1, ms: 420, step: k => race(k), end: () => race(n) });
  $$("#rc-pairs [data-p]").forEach((b, i) => b.addEventListener("click", () => {
    pi = i; $$("#rc-pairs [data-p]").forEach(x => x.setAttribute("aria-pressed", String(x === b))); if (!play.on) race(shown);
  }));
  const tiny = { attention: "Attention", linear: "Linear", ssm: "State space", hybrid: "Hybrid", window: "Window" };
  const tot = k => REC.species[k].state.reduce((x, y) => x + y, 0), grows = k => G.SPECIES[k].blocks.includes("attention");
  TB.bars($("#rc-mem"), KINDS.map(k => ({ label: tiny[k], v: tot(k), text: tot(k).toLocaleString("en") + (grows(k) ? " ↑" : "") })), { max: Math.max(...KINDS.map(tot)) });

  // ------------------------------------------------------------ hand: one recorded number, recomputed here
  setTimeout(() => {
    const p = REC.test_pairs[REC.test_pairs.length - 1], a = G.accuracy(net("ssm"), G.rng(99 + p), 256, p, REC.queries), want = REC.species.ssm.final[REC.test_pairs.length - 1];
    $("#hand-ok").innerHTML = a === want
      ? `${TB.tick}<span>Recomputed in your browser: the state space model on 256 new ${p}-pair lists (the recorded seed) gets ${(100 * a).toFixed(2)}%, exactly the recorded result.</span>`
      : `<span>Your browser got ${(100 * a).toFixed(2)}%, the record says ${(100 * want).toFixed(2)}%.</span>`;
  }, 400);

  // ------------------------------------------------------------ try: a new list for all five
  let seed = 1;
  function probe() {
    const pairs = +$("#rc-n").value, queries = 6; $("#v-rc-n").textContent = pairs;
    const b = G.recallBatch(G.rng(5000 + seed), 1, pairs, queries, REC.cfg.K, REC.cfg.V);
    $("#rc-list").innerHTML = Array.from({ length: b.T }, (_, t) => t < pairs ? `<span>k${b.keys[t]}→v${b.vals[t]}</span>` : `<span class="q">k${b.keys[t]}→?</span>`).join(" ");
    $("#rc-answers").innerHTML = KINDS.map(k => {
      const m = net(k), lg = m.forward(b.keys, b.vals, 1, b.T).data, V = m.cfg.V, got = [];
      for (let t = pairs; t < b.T; t++) { let best = 0; for (let v = 1; v < V; v++) if (lg[t * V + v] > lg[t * V + best]) best = v; got.push([b.keys[t], best + 1, best === b.tgt[t]]); }
      const right = got.filter(x => x[2]).length;
      return `<div class="rc-row" style="--c: var(--rc-${k})"><b>${short(k)}</b><span class="rc-score">${right} of ${queries}</span><span class="rc-got">${got.map(([kk, v, ok]) => `<span class="${ok ? "ok" : "no"}" aria-label="k${kk}, answered v${v}, ${ok ? "right" : "wrong"}">k${kk}→v${v}<i aria-hidden="true">${ok ? "✓" : "✗"}</i></span>`).join("")}</span></div>`;
    }).join("");
  }
  $("#rc-n").addEventListener("input", probe);
  $("#rc-new").addEventListener("click", () => { seed++; probe(); });

  const redraw = () => race(shown);
  addEventListener("resize", redraw); TB.onTheme(redraw);
  race(n); probe();
})();
