/* A Play button for a lesson picture: calls step(0..n-1) every ms milliseconds, then end(). Pressing it again
   stops. With reduced motion asked for, it jumps straight to the last frame. */
(function (root) {
  "use strict";
  const reduce = () => matchMedia("(prefers-reduced-motion: reduce)").matches;
  function bind(btn, o) {
    const label = btn.textContent;
    let on = false, k = 0, timer = null;
    const stop = () => { on = false; clearTimeout(timer); btn.textContent = label; if (o.end) o.end(); };
    const tick = () => { if (!on) return; o.step(k++); if (k >= o.n) stop(); else timer = setTimeout(tick, o.ms || 60); };
    btn.addEventListener("click", () => {
      if (on) { stop(); return; }
      if (reduce()) { o.step(o.n - 1); if (o.end) o.end(); return; }
      on = true; k = 0; btn.textContent = "Stop"; tick();
    });
    return { stop, get on() { return on; } };
  }
  root.PLAY = { bind };
})(window);
