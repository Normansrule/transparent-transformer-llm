/* Track C capstone, part three of three: the activation lab (You try). Pick a function and an activation for each
   hidden layer, then watch the network train live: the loss curve draws itself and the decision field changes every
   20 steps. The recorded comparison (artifacts/agent_math.json, from transparent_transformer/agent_math.py) shows which
   activation solves which function over 8 starting points, the median loss curves, and every one of the 343 ways to
   mix activations across the three layers on XOR. "Run all 8 starts" retrains here and checks the record. */
(function () {
  "use strict";
  const $ = s => document.querySelector(s), $$ = s => Array.from(document.querySelectorAll(s));
  const AM = window.AGENTMATH, M = window.MUI, MO = window.MO, AG = window.AG, R = AG.X.rec;
  const { f, esc } = M, TASKS = AG.TASKS, KEYS = Object.keys(TASKS);
  const L = { task: "xor", acts: AM.WALK.slice(), busy: false };
  const colour = a => M.css(`--ac-${a}`);
  const solvedOf = (k, a) => { const r = R.compare[k][a]; return r.loss.filter((l, s) => r.right[s] === TASKS[k].y.length && l < AM.SOLVED).length; };
  const med = v => { const s = v.slice().sort((a, b) => a - b); return (s[3] + s[4]) / 2; };

  function controls() {
    $("#lab-ctl").innerHTML = `<div class="seg wrap" role="group" aria-label="Function to learn"><span class="seg-l">Function</span>${KEYS.map(k => `<button type="button" data-task="${k}" aria-pressed="false">${TASKS[k].name}</button>`).join("")}</div>`
      + [0, 1, 2].map(l => `<div class="seg wrap" role="group" aria-label="Lab: activation of hidden layer ${l + 1}"><span class="seg-l">Hidden ${l + 1}</span>${AM.ACTS.map(a => `<button type="button" data-layer="${l}" data-act="${a}" aria-pressed="false">${AM.NAMES[a]}</button>`).join("")}</div>`).join("");
    $("#lab-ctl").addEventListener("click", e => {
      const b = e.target.closest("button"); if (!b || L.busy) return;
      if (b.dataset.task) L.task = b.dataset.task;
      if (b.dataset.act) L.acts[+b.dataset.layer] = b.dataset.act;
      sync(); idle();
    });
  }
  function sync() {
    $$("#lab-ctl button").forEach(b => b.setAttribute("aria-pressed", String(b.dataset.task ? b.dataset.task === L.task : L.acts[+b.dataset.layer] === b.dataset.act)));
    $("#lab-about").textContent = `${TASKS[L.task].name}: ${TASKS[L.task].about}. ${TASKS[L.task].x.length} points, ${TASKS[L.task].y.filter(Boolean).length} of them 1.`;
    curves(); table();
  }
  // before training: the field from the starting weights
  function idle() {
    const P = AM.init(AM.WALK_SEED);
    AG.field($("#lab-field"), P, "starting weights (seed 1)", { acts: L.acts, task: TASKS[L.task] });
    M.chart($("#lab-loss"), [{ v: [AM.loss(AM.forward(P, TASKS[L.task].x, L.acts), TASKS[L.task].y)], colour: M.css("--accent"), n: AM.EPOCHS / AM.EVERY + 1 }], { min: 0, max: 0.8, xlabel: `step 0 to ${AM.EPOCHS}`, h: 200 });
    $("#lab-cap").textContent = `${L.acts.map(a => AM.NAMES[a]).join(" → ")} on ${TASKS[L.task].name}. Press Train.`;
  }

  // ------------------------------------------------------------------ train live
  function trainLive() {
    if (L.busy) return;
    const task = TASKS[L.task], acts = L.acts.slice(), curve = [];
    let P = AM.init(AM.WALK_SEED), e = 0, first = -1, last = null;
    const btn = $("#lab-run"); L.busy = true; btn.disabled = true;
    const chunk = MO && MO.on() ? 40 : AM.EPOCHS + 1;
    function frame() {
      for (let k = 0; k < chunk && e <= AM.EPOCHS; k++, e++) {
        const F = AM.forward(P, task.x, acts), Lv = AM.loss(F, task.y);
        if (first < 0 && AM.right(F, task.y) === task.y.length && Lv < AM.SOLVED) first = e;
        if (e % AM.EVERY === 0) curve.push(Lv);
        last = { F, Lv };
        if (e < AM.EPOCHS) P = AM.step(P, AM.backward(P, F, task.y, acts).g, AM.LR);
      }
      M.chart($("#lab-loss"), [{ v: curve, colour: M.css("--accent"), n: AM.EPOCHS / AM.EVERY + 1 }], { min: 0, max: Math.max(0.8, ...curve), xlabel: `step 0 to ${AM.EPOCHS}`, h: 200 });
      AG.field($("#lab-field"), P, `after ${Math.min(e, AM.EPOCHS).toLocaleString("en")} steps`, { acts, task });
      if (e <= AM.EPOCHS) { $("#lab-cap").textContent = `Training… step ${e}`; requestAnimationFrame(frame); return; }
      const right = AM.right(last.F, task.y);
      $("#lab-cap").innerHTML = `${acts.map(a => AM.NAMES[a]).join(" → ")} on ${task.name}, seed 1: loss ${f(last.Lv, 5)}, ${right} of ${task.y.length} points right. ${first >= 0 ? `<b>Solved</b> at step ${first}.` : "<b>Not solved</b> in 2,000 steps."}`;
      L.busy = false; btn.disabled = false;
    }
    frame();
  }
  // all eight starts, checked against the record when the record has them
  function runAll() {
    if (L.busy) return;
    const task = TASKS[L.task], acts = L.acts.slice(), out = [];
    for (let s = 1; s <= AM.SEEDS; s++) out.push(AM.train(task, acts, s));
    const solved = out.filter(r => r.right === task.y.length && r.loss < AM.SOLVED).length;
    const same = acts.every(a => a === acts[0]) ? R.compare[L.task][acts[0]] : L.task === "xor" ? R.mix[acts.join("-")] : null;
    const match = same ? out.every((r, s) => r.loss === same.loss[s]) : null;
    $("#lab-cap").innerHTML = `${acts.map(a => AM.NAMES[a]).join(" → ")} on ${task.name}: <b>${solved} of ${AM.SEEDS}</b> starting points solved; final losses ${out.map(r => f(r.loss, 3)).join(", ")}. ${match === null ? "" : match ? "Every final loss equals the Python record bit for bit." : "Differs from the Python record."}`;
    M.chart($("#lab-loss"), out.map((r, s) => ({ v: r.curve, colour: s ? M.css("--ink-2") : M.css("--accent"), w: s ? 1.2 : 2.2 })), { min: 0, max: Math.max(0.8, ...out.flatMap(r => r.curve)), xlabel: `step 0 to ${AM.EPOCHS}, all 8 starts (seed 1 in colour)`, h: 200 });
    AG.field($("#lab-field"), out[0].P, "seed 1 after training", { acts, task });
  }

  // ------------------------------------------------------------------ the recorded comparison
  function table() {
    const head = `<thead><tr><th scope="col">function</th>${AM.ACTS.map(a => `<th scope="col"><i style="background:${colour(a)}"></i>${AM.NAMES[a]}</th>`).join("")}</tr></thead>`;
    const rows = KEYS.map(k => `<tr${k === L.task ? ' class="on"' : ""}><th scope="row">${TASKS[k].name}</th>${AM.ACTS.map(a => {
      const n = solvedOf(k, a), r = R.compare[k][a];
      return `<td><button type="button" class="lab-c" data-task="${k}" data-act="${a}" style="--s:${n / AM.SEEDS}" aria-label="${TASKS[k].name} with ${AM.NAMES[a]} in all three layers: ${n} of 8 solved, median final loss ${f(med(r.loss), 3)}"><b>${n}/8</b><small>${f(med(r.loss), 3)}</small></button></td>`;
    }).join("")}</tr>`).join("");
    $("#lab-table").innerHTML = `<table class="tbl lab-t">${head}<tbody>${rows}</tbody></table>`;
    $$("#lab-table .lab-c").forEach(b => b.addEventListener("click", () => { if (L.busy) return; L.task = b.dataset.task; L.acts = [b.dataset.act, b.dataset.act, b.dataset.act]; sync(); idle(); $("#lab-run").focus(); }));
  }
  function curves() {
    const k = L.task, series = AM.ACTS.map(a => ({ v: R.compare[k][a].curve, colour: colour(a), w: L.acts.every(x => x === a) ? 3.2 : 1.6, dash: a === "linear" ? [5, 4] : [] }));
    const draw = p => M.chart($("#lab-curves"), series, { p, min: 0, max: Math.max(0.75, ...series.flatMap(s => s.v)), xlabel: `${TASKS[k].name}: median loss over 8 starts, step 0 to ${AM.EPOCHS}`, h: 220 });
    if (MO && MO.on()) MO.tween(draw, { duration: 900 }); else draw(1);
    $("#lab-curves").setAttribute("aria-label", `Median training loss of each activation on ${TASKS[k].name}: ` + AM.ACTS.map(a => `${AM.NAMES[a]} ends at ${f(R.compare[k][a].curve.at(-1), 3)}`).join(", "));
  }
  // every mix of three activations on XOR: one 7 x 7 grid per first-layer activation
  function mixes() {
    const box = $("#lab-mix"), n = AM.ACTS.length;
    box.innerHTML = AM.ACTS.map(a1 => `<figure class="lab-g"><figcaption>hidden 1: <b>${AM.NAMES[a1]}</b></figcaption><div class="lab-grid" role="grid" aria-label="XOR solved out of 8, hidden 1 ${AM.NAMES[a1]}: rows hidden 2, columns hidden 3">${AM.ACTS.map(a2 => `<div role="row">${AM.ACTS.map(a3 => {
      const r = R.mix[`${a1}-${a2}-${a3}`];
      return `<button type="button" role="gridcell" class="lab-m" data-k="${a1}-${a2}-${a3}" style="--s:${r.solved / AM.SEEDS}" aria-label="${AM.NAMES[a1]}, ${AM.NAMES[a2]}, ${AM.NAMES[a3]}: ${r.solved} of 8 solved">${r.solved}</button>`;
    }).join("")}</div>`).join("")}</div></figure>`).join("");
    $$("#lab-mix .lab-m").forEach(b => b.addEventListener("click", () => { if (L.busy) return; L.task = "xor"; L.acts = b.dataset.k.split("-"); sync(); idle(); $("#lab-run").focus(); }));
    const all = Object.values(R.mix), full = all.filter(r => r.solved === AM.SEEDS).length;
    $("#lab-mix-cap").textContent = `${full} of ${all.length} mixes solve XOR from all 8 starts. Rows: hidden 2, columns: hidden 3, in the order ${AM.ACTS.map(a => AM.NAMES[a]).join(", ")}.`;
    if (MO && MO.on()) MO.reveal($$("#lab-mix .lab-g"), { gap: 60 });
    void n;
  }
  // the seven activations and their slopes, side by side
  function gallery() {
    const W = 150, H = 110, lo = -4, hi = 4, yl = -1.5, yh = 3;
    const X = z => 4 + (W - 8) * (z - lo) / (hi - lo), Y = v => 4 + (H - 8) * (1 - (Math.max(yl, Math.min(yh, v)) - yl) / (yh - yl));
    const path = fn => Array.from({ length: 81 }, (_, k) => { const z = lo + (hi - lo) * k / 80; return `${k ? "L" : "M"}${X(z).toFixed(1)},${Y(fn(z)).toFixed(1)}`; }).join(" ");
    $("#lab-gallery").innerHTML = AM.ACTS.map(a => `<figure class="lab-act"><svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${AM.NAMES[a]} (solid) and its slope (dashed) from −4 to 4">
      <line x1="${X(lo)}" y1="${Y(0)}" x2="${X(hi)}" y2="${Y(0)}" stroke="${M.css("--line")}"/><line x1="${X(0)}" y1="${Y(yl)}" x2="${X(0)}" y2="${Y(yh)}" stroke="${M.css("--line")}"/>
      <path d="${path(z => AM.act(a, z))}" fill="none" stroke="${colour(a)}" stroke-width="2.4"/><path d="${path(z => AM.slope(a, z, AM.act(a, z)))}" fill="none" stroke="${colour(a)}" stroke-width="1.4" stroke-dasharray="4 3"/></svg>
      <figcaption>${AM.NAMES[a]}</figcaption><div class="lab-tex" tabindex="0" role="group" aria-label="${AM.NAMES[a]} formula" data-tex="${esc(AM.TEX[a][0])}"></div></figure>`).join("");
    $$("#lab-gallery .lab-tex").forEach(el => M.K(el.dataset.tex, el, false));
  }

  AG.labReady = function () {
    controls(); sync(); idle(); mixes(); gallery();
    $("#lab-run").addEventListener("click", trainLive);
    $("#lab-all").addEventListener("click", runAll);
    new MutationObserver(() => { sync(); idle(); mixes(); gallery(); }).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
  };
  AG.ready(); AG.mathReady(); AG.labReady();
})();
