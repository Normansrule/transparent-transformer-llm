/*
 * progress.js - what this reader has done, kept in this browser only (localStorage, key "tt.progress.v1").
 *
 *   const p = Progress.load(localStorage)
 *   Progress.see(p, "gates", "math")        an angle of a lesson came into view
 *   Progress.quiz(p, "gates", 3, 4)         a quiz attempt: best score is kept; all right = passed
 *   Progress.visit(p, "c2")                 an older lab page was opened from the course map
 *   Progress.status(p, "gates", 7)          { seen, total, passed, done }  done = every angle seen and the quiz passed
 *   Progress.merge(a, b)                    import: the union of both, nothing is ever lost
 *   Progress.save(localStorage, p)
 *
 * Storage can be missing or blocked (private windows, file://, the desktop sandbox): every read and write is
 * guarded, and the page works with an empty record.
 */
(function (root) {
  "use strict";
  const KEY = "tt.progress.v1";
  const empty = () => ({ v: 1, lessons: {}, last: null });
  const entry = (p, id) => (p.lessons[id] ||= { seen: [], best: 0, total: 0, passed: false, visited: false, at: 0 });

  function valid(p) {
    return p && p.v === 1 && typeof p.lessons === "object" && p.lessons !== null && !Array.isArray(p.lessons);
  }
  function load(storage) {
    try { const p = JSON.parse(storage.getItem(KEY)); return valid(p) ? p : empty(); } catch (e) { return empty(); }
  }
  function save(storage, p) {
    try { storage.setItem(KEY, JSON.stringify(p)); return true; } catch (e) { return false; }
  }
  function see(p, id, angle, now = Date.now()) {
    const e = entry(p, id);
    if (!e.seen.includes(angle)) e.seen.push(angle);
    e.at = now; p.last = id;
    return p;
  }
  function quiz(p, id, score, total, now = Date.now()) {
    const e = entry(p, id);
    e.best = Math.max(e.best, score); e.total = total;
    if (score === total && total > 0) e.passed = true;
    e.at = now; p.last = id;
    return p;
  }
  function visit(p, id, now = Date.now()) {
    const e = entry(p, id);
    e.visited = true; e.at = now;
    return p;
  }
  function status(p, id, nAngles) {
    const e = p.lessons[id] || { seen: [], passed: false, visited: false, best: 0, total: 0 };
    const seen = Math.min(e.seen.length, nAngles);
    return { seen, total: nAngles, passed: e.passed, visited: e.visited, best: e.best, done: seen >= nAngles && e.passed };
  }
  function merge(a, b) {
    const out = JSON.parse(JSON.stringify(valid(a) ? a : empty()));
    if (!valid(b)) return out;
    for (const [id, e] of Object.entries(b.lessons)) {
      const m = entry(out, id);
      for (const s of e.seen || []) if (!m.seen.includes(s)) m.seen.push(s);
      m.best = Math.max(m.best, e.best || 0); m.total = Math.max(m.total, e.total || 0);
      m.passed = m.passed || !!e.passed; m.visited = m.visited || !!e.visited; m.at = Math.max(m.at, e.at || 0);
    }
    const at = id => (out.lessons[id] ? out.lessons[id].at : 0);
    out.last = [out.last, b.last].filter(Boolean).sort((x, y) => at(y) - at(x))[0] || null;
    return out;
  }
  root.Progress = { KEY, empty, load, save, see, quiz, visit, status, merge, valid };
})(typeof window !== "undefined" ? window : globalThis);
