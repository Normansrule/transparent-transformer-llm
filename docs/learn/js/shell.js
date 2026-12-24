/*
 * shell.js - the course shell's behaviour, shared by every page in docs/learn/:
 *   theme      light / dark toggle (remembered), tells canvases and the Inspector to repaint
 *   progress   angles seen (as each section scrolls into view), quiz results, labs visited, the header pill
 *   symbols    any .k[data-sym] explains itself on hover or focus, from design/notation.json
 *   quiz       every form.quiz is graded here, with an explanation per question
 *   inspector  TT.inspect(trace, id, opener): one shared Tensor Inspector (docs/concepts/inspector.js) for the page
 *   offline    registers the site's service worker when served over http(s)
 */
(function (root) {
  "use strict";
  const doc = document, html = doc.documentElement, $ = (s, r = doc) => r.querySelector(s), $$ = (s, r = doc) => Array.from(r.querySelectorAll(s));
  const store = (() => { try { const s = root.localStorage; s.getItem("x"); return s; } catch (e) { return null; } })();
  const P = root.Progress, progress = store ? P.load(store) : P.empty();
  const save = () => store && P.save(store, progress);
  const reduced = root.matchMedia("(prefers-reduced-motion: reduce)");
  const TT = (root.TT = { progress, save, reduced: () => reduced.matches, onTheme: [] });

  // ------------------------------------------------------------------ theme
  const themeBtn = $("#sh-theme");
  function setTheme(t, remember) {
    html.dataset.theme = t;
    if (remember) try { store && store.setItem("tt.theme", t); } catch (e) { /* storage blocked */ }
    if (themeBtn) themeBtn.setAttribute("aria-label", t === "dark" ? "Switch to light mode" : "Switch to dark mode");
    if (root.Inspector) root.Inspector.resetPalette();
    TT.onTheme.forEach(f => f(t));
  }
  if (themeBtn) themeBtn.addEventListener("click", () => setTheme(html.dataset.theme === "dark" ? "light" : "dark", true));
  setTheme(html.dataset.theme || "light", false);
  /** a CSS colour token of the current theme, e.g. TT.token("--accent") */
  TT.token = k => getComputedStyle(html).getPropertyValue(k).trim();

  // ------------------------------------------------------------------ lesson progress
  const lesson = $("[data-lesson]"), lessonId = lesson && lesson.dataset.lesson;
  const pill = $("#sh-progress");
  function paintProgress() {
    if (!pill) return;
    if (lessonId) {
      const n = $$("[data-angle-section]").length, s = P.status(progress, lessonId, n);
      pill.textContent = s.done ? "Lesson complete" : `${s.seen} of ${n} angles${s.passed ? " · quiz passed" : ""}`;
      pill.dataset.done = s.done;
      $$(".ls-angles a, .angles a").forEach(a => a.classList.toggle("seen", (progress.lessons[lessonId] || { seen: [] }).seen.includes(a.dataset.angle)));
    } else {
      const ids = $$("[data-lesson-id][data-kind='lesson']").map(e => e.dataset.lessonId);
      const done = ids.filter(id => P.status(progress, id, +($(`[data-lesson-id="${id}"]`).dataset.angles || 7)).done).length;
      pill.textContent = `${done} of ${ids.length} lessons done`;
    }
  }
  // the textbook sidebar (docs/learn lessons in the original format): a tick on every stage that is done or visited
  function paintMap() {
    $$("[data-map-id]").forEach(li => {
      const id = li.dataset.mapId, s = P.status(progress, id, 7);
      li.classList.toggle("done", li.dataset.kind === "lab" ? s.visited : s.done);
    });
  }
  const paintAll = () => { paintProgress(); paintMap(); };
  TT.paintProgress = paintAll;
  if (lessonId) {
    const sections = $$("[data-angle-section]"), links = $$(".ls-angles a, .angles a");
    const io = new IntersectionObserver(es => es.forEach(e => {
      if (!e.isIntersecting) return;
      const a = e.target.dataset.angleSection;
      P.see(progress, lessonId, a); save(); paintAll();
      links.forEach(l => { l.toggleAttribute("aria-current", l.dataset.angle === a); l.classList.toggle("on", l.dataset.angle === a); });
    }), { rootMargin: "-35% 0px -55% 0px" });           // "seen" = the section crossed the middle of the screen
    sections.forEach(s => io.observe(s));
  }
  // labs opened from the course map count as visited (not as done: they are older pages without a quiz)
  $$("a[data-visit]").forEach(a => a.addEventListener("click", () => { P.visit(progress, a.dataset.visit); save(); }));
  paintAll();

  // ------------------------------------------------------------------ quizzes
  $$("form.quiz").forEach(form => {
    form.addEventListener("submit", e => {
      e.preventDefault();
      const qs = $$("fieldset", form);
      let right = 0, answered = 0;
      qs.forEach(q => {
        const pick = $("input:checked", q), why = $(".q-why", q);
        q.dataset.state = pick ? (pick.value === q.dataset.answer ? "right" : "wrong") : "open";
        if (pick) answered++;
        if (pick && pick.value === q.dataset.answer) right++;
        why.hidden = !pick;
        $(".q-verdict", q).textContent = !pick ? "" : pick.value === q.dataset.answer ? "Right." : "Not quite.";
      });
      const out = $(".quiz-out", form);
      if (answered < qs.length) { out.textContent = `Answer all ${qs.length} questions first (${answered} answered).`; return; }
      out.textContent = right === qs.length ? `All ${right} right. Quiz passed.` : `${right} of ${qs.length} right. Read the notes and try again.`;
      if (lessonId) { P.quiz(progress, lessonId, right, qs.length); save(); paintAll(); }
    });
  });

  // ------------------------------------------------------------------ symbol tooltips
  const N = root.NOTATION || {};
  const tip = doc.createElement("div");
  tip.className = "sh-tip"; tip.setAttribute("role", "tooltip"); tip.id = "sh-tip"; tip.hidden = true;
  doc.body.appendChild(tip);
  const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
  function showTip(el) {
    const s = N[el.dataset.sym]; if (!s) return;
    tip.innerHTML = `<b>${esc(s.meaning)}</b>${s.code ? `<span>in code: <code>${esc(s.code)}</code></span>` : ""}`;
    tip.hidden = false;
    const r = el.getBoundingClientRect(), w = Math.min(320, innerWidth - 24);
    tip.style.maxWidth = w + "px";
    tip.style.left = Math.max(12, Math.min(innerWidth - w - 12, r.left)) + "px";
    tip.style.top = (r.bottom + 8 + scrollY) + "px";
    el.setAttribute("aria-describedby", "sh-tip");
  }
  const hideTip = () => { tip.hidden = true; };
  $$(".k[data-sym]").forEach(el => {
    if (!el.hasAttribute("tabindex")) el.tabIndex = 0;
    el.addEventListener("mouseenter", () => showTip(el)); el.addEventListener("mouseleave", hideTip);
    el.addEventListener("focus", () => showTip(el)); el.addEventListener("blur", hideTip);
  });
  doc.addEventListener("keydown", e => { if (e.key === "Escape") hideTip(); });

  // ------------------------------------------------------------------ the shared Tensor Inspector
  // One panel per page. A page may inspect several traces (one per network); the panel is rebuilt for the new
  // trace, so there is never more than one on screen.
  let ins = null, insTrace = null;
  TT.inspect = function (trace, id, opener, opts = {}) {
    if (!root.Inspector) return;
    if (insTrace !== trace) {
      if (ins) ins.el.remove();
      ins = root.Inspector.create(trace, Object.assign({ steps: false, katex: root.katex }, opts));
      insTrace = trace;
    }
    ins.open(id, opener);
  };
  TT.closeInspector = () => ins && ins.close();

  // ------------------------------------------------------------------ offline
  if ("serviceWorker" in navigator && /^https?:/.test(location.protocol)) {
    root.addEventListener("load", () => navigator.serviceWorker.register("../sw.js", { scope: "../" }).catch(() => {}));
  }
})(window);
