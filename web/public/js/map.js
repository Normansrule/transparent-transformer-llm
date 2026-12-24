/* map.js - the course map's progress: a ring per lesson (angles seen), a check when done, "visited" for labs,
   a Continue button, and saving, loading or clearing the record. Reads and writes through TT.progress (shell.js). */
(function () {
  "use strict";
  const $ = s => document.querySelector(s), $$ = s => Array.from(document.querySelectorAll(s));
  const TT = window.TT, P = window.Progress, C = 2 * Math.PI * 13;
  function paint() {
    const p = TT.progress;
    $$(".stop").forEach(li => {
      const id = li.dataset.lessonId, kind = li.dataset.kind, s = P.status(p, id, +li.dataset.angles), ring = li.querySelector(".ring"), state = li.querySelector(".state");
      li.dataset.done = kind === "lesson" ? s.done : false;
      ring.style.strokeDashoffset = kind === "lesson" ? C * (1 - s.seen / s.total) : C;
      if (!state) return;
      if (kind === "lesson") state.textContent = s.done ? "Done" : s.seen ? `${s.seen} of ${s.total} angles seen${s.passed ? ", quiz passed" : ""}` : "";
      else state.textContent = s.visited ? "Visited" : "";
    });
    const last = p.last && $(`.stop[data-lesson-id="${p.last}"] a`);
    if (last && P.status(p, p.last, 7).seen) { $("#mp-go").textContent = "Continue: " + last.querySelector("h3").textContent; $("#mp-go").href = last.getAttribute("href"); }
    TT.paintProgress();
  }
  paint();
  // motion.js: each lesson's ring fills from empty to the share of angles really seen, track by track, and each
  // track's row of stops rises as it scrolls in
  const MO = window.MO;
  if (MO && MO.on()) {
    const rings = $$(".stop .ring").filter(r => parseFloat(r.style.strokeDashoffset) < C - 0.01);
    rings.forEach(r => { const to = parseFloat(r.style.strokeDashoffset); MO.anime.animate(r, { strokeDashoffset: [C, to], duration: 900, delay: 200 + 25 * rings.indexOf(r), ease: "outExpo" }); });
    MO.scroll($$(".tr"), { y: 30 });
  }
  const out = $("#pg-out");
  $("#pg-save").addEventListener("click", () => {
    const blob = new Blob([JSON.stringify(TT.progress, null, 1)], { type: "application/json" }), a = document.createElement("a");
    a.href = URL.createObjectURL(blob); a.download = "transparent-transformer-progress.json"; a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
    out.textContent = "Saved transparent-transformer-progress.json.";
  });
  $("#pg-load-btn").addEventListener("click", () => $("#pg-load").click());
  $("#pg-load").addEventListener("change", async e => {
    const f = e.target.files[0]; if (!f) return;
    try {
      const other = JSON.parse(await f.text());
      if (!P.valid(other)) throw new Error("not a progress file");
      const merged = P.merge(TT.progress, other);
      Object.keys(TT.progress).forEach(k => delete TT.progress[k]); Object.assign(TT.progress, merged);
      TT.save(); paint(); out.textContent = `Loaded ${f.name}: merged with what was here, nothing lost.`;
    } catch (err) { out.textContent = `Could not load ${f.name}: ${err.message}.`; }
    e.target.value = "";
  });
  $("#pg-reset").addEventListener("click", () => {
    if (!confirm("Clear all progress in this browser? Save it to a file first if you want to keep it.")) return;
    Object.keys(TT.progress).forEach(k => delete TT.progress[k]); Object.assign(TT.progress, P.empty());
    TT.save(); paint(); out.textContent = "Progress cleared.";
  });
})();
