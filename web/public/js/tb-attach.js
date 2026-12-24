/*
 * tb-attach.js - joins an original concept page to the course without changing how it works. Used by the living
 * textbook (docs/concepts/textbook.html), which is Track D's attention lesson as it was built:
 *   - its mock-up sidebar becomes the real course (docs/learn/data/course.js) with real ticks
 *   - each angle that crosses the middle of the screen is recorded as seen (docs/learn/js/progress.js)
 *   - the quiz result is recorded once every question is answered (all right = passed)
 *   - previous and next stage links are added at the end of the lesson
 *   - on a Track D stage, the journey bar (the question, its form at this stage, the ride on) goes at the top
 * Reads <main data-lesson="..."> for the lesson id. Nothing here touches the page's own script.
 */
(function (root) {
  "use strict";
  const doc = document, $ = s => doc.querySelector(s), $$ = s => Array.from(doc.querySelectorAll(s));
  const P = root.Progress, C = root.COURSE, main = $("main[data-lesson]");
  if (!P || !C || !main) return;
  const id = main.dataset.lesson;
  const store = (() => { try { const s = root.localStorage; s.getItem("x"); return s; } catch (e) { return null; } })();
  const progress = store ? P.load(store) : P.empty(), save = () => store && P.save(store, progress);
  const all = C.tracks.flatMap(t => t.lessons.map(l => Object.assign({ track: t }, l)));
  const me = all.find(l => l.id === id); if (!me) return;
  const href = l => "../" + l.href;                                     // this page lives in docs/concepts/
  const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);

  doc.head.insertAdjacentHTML("beforeend", `<style>
    .map .tracks li a{display:contents;color:inherit;text-decoration:none}.map .tracks li a::before{content:none}
    .map li small{margin-left:6px;font:500 10.5px/1 var(--mono);color:var(--ink-2);padding:2px 5px;border:1px solid var(--line);border-radius:5px}
    .map .later{display:grid;grid-template-columns:22px 1fr;gap:8px;align-items:center;padding:6px 8px;color:var(--ink-2)}
    .map .later::before{content:counter(s);display:grid;place-items:center;width:20px;height:20px;border-radius:50%;font-size:11px;font-family:var(--mono);border:1px dashed var(--line-strong)}
    .angles a.seen::after{content:"\\2713";margin-left:2px;font-weight:700}.angles a:not(.on).seen::after{color:var(--ok)}
    .tb-next{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-top:64px}
    .tb-next a{display:grid;gap:4px;padding:16px 18px;border-radius:14px;border:1px solid var(--line);background:var(--surface);text-decoration:none;color:var(--ink);font:600 16px/1.3 var(--sans)}
    .tb-next a:hover{border-color:var(--accent)}.tb-next small{font-weight:500;font-size:12.5px;color:var(--ink-2)}.tb-next a:last-child{text-align:right}
    @media (max-width:600px){.tb-next{grid-template-columns:1fr}.tb-next a:last-child{text-align:left}}</style>`);

  // ------------------------------------------------------------ the real sidebar
  const tracks = $(".map .tracks");
  if (tracks) tracks.innerHTML = C.tracks.map(t => `<li${t.key === me.track.key ? ' class="here"' : ""} style="--tc: ${t.colour}"><a href="../learn/index.html#track-${t.key}"><span class="tl">${t.key}</span><span>${esc(t.name)}</span><span class="n">${t.lessons.length}</span></a></li>`).join("");
  const list = tracks && tracks.nextElementSibling && tracks.nextElementSibling.nextElementSibling;
  if (list && list.tagName === "OL") {
    list.previousElementSibling.textContent = `Track ${me.track.key} · ${me.track.name}`;
    list.innerHTML = me.track.lessons.map(l => `<li data-map-id="${l.id}" data-kind="${l.kind}"${l.id === id ? ' class="here"' : ""}>${
      l.kind === "planned" ? `<span class="later"><span>${esc(l.title)}<small>later</small></span></span>`
        : `<a href="${l.id === id ? "#lesson" : href(l)}"${l.id === id ? ' aria-current="page"' : ""}${l.kind === "lab" ? ` data-visit="${l.id}"` : ""}><span>${esc(l.title)}${l.kind === "lab" ? "<small>lab</small>" : ""}</span></a>`}</li>`).join("");
  }
  const note = $(".map-note");
  if (note) note.textContent = "A tick means every angle seen and the quiz passed, or a lab opened. Progress stays in this browser.";
  function paint() {
    $$("[data-map-id]").forEach(li => { const s = P.status(progress, li.dataset.mapId, 7); li.classList.toggle("done", li.dataset.kind === "lab" ? s.visited : s.done); });
    const seen = (progress.lessons[id] || { seen: [] }).seen;
    $$(".angles a").forEach(a => a.classList.toggle("seen", seen.includes(a.dataset.angle)));
  }
  $$("a[data-visit]").forEach(a => a.addEventListener("click", () => { P.visit(progress, a.dataset.visit); save(); }));

  // ------------------------------------------------------------ angles seen, quiz result
  const io = new IntersectionObserver(es => es.forEach(e => {
    if (!e.isIntersecting) return;
    P.see(progress, id, e.target.dataset.angle); save(); paint();
  }), { rootMargin: "-35% 0px -55% 0px" });
  $$("main section[data-angle]").forEach(s => io.observe(s));
  const quiz = $("#quiz");
  if (quiz) quiz.addEventListener("change", () => setTimeout(() => {          // after the page's own handler marks it
    const n = $$("#quiz fieldset").length, answered = $$("#quiz fieldset input:checked").length;
    if (answered < n) return;
    P.quiz(progress, id, $$("#quiz label.right").length, n); save(); paint();
  }, 0));

  // ------------------------------------------------------------ previous and next
  const i = all.indexOf(me), near = d => { for (let k = i + d; k >= 0 && k < all.length; k += d) if (all[k].kind !== "planned") return all[k]; return null; };
  const prev = near(-1), next = near(1), link = (l, w) => l ? `<a href="${href(l)}"><small>${w}${l.kind === "lab" ? " · lab" : ""}</small>${esc(l.title)}</a>` : "<span></span>";
  // ------------------------------------------------------------ the journey bar (Track D), as Textbook.astro draws it
  const J = C.journey, js = J && me.track.key === "D" ? J.stages.find(s => s.id === id) : null;
  if (js) {
    doc.head.insertAdjacentHTML("beforeend", '<link rel="stylesheet" href="../learn/journey.css">');
    const jn = J.stages.length, nx = js.n < jn ? J.stages[js.n] : null, sh = js.n <= 2 ? 15 : js.n >= jn - 1 ? 85 : 50;
    const dots = J.stages.map(s => `<a href="${href(s)}"${s.n < js.n ? ' class="past"' : ""}${s.id === id ? ' aria-current="step"' : ""} aria-label="Stage ${s.n}: ${esc(s.title)}" title="Stage ${s.n}: ${esc(s.title)}"></a>`).join("");
    const bar = `<nav class="jbar" aria-label="The journey through Track D"><p class="jq"><small>Stage ${js.n} of ${jn} · following</small><q>${esc(J.question)}</q></p>`
      + `<div class="jtrack" style="--n: ${jn}">${dots}<span class="jpk" style="left: ${(((js.n - 0.5) / jn) * 100).toFixed(2)}%; transform: translateX(-${sh}%)">${esc(js.packet)}</span></div>`
      + `<p class="jgo"><a href="../learn/journey.html#station-${js.station}">Ride the journey</a>${nx ? `<a class="next" href="${href(nx)}">Next: ${esc(nx.title)} →</a>` : ""}</p></nav>`;
    main.insertAdjacentHTML("afterbegin", bar);
  }

  main.insertAdjacentHTML("beforeend", `<nav class="tb-next" aria-label="Previous and next stage">${link(prev, "Previous")}${link(next, "Next")}</nav>`);
  paint();
})(window);
