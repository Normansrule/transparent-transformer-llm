/* Trace any number: "where does this number come from?". window.WHY.
   A page registers a number's recipe with WHY.add(key, spec), and marks the number itself with
   <button class="why-n" data-why="key">…</button>. Clicking it (or WHY.open(spec)) opens the trace panel:
     spec = { title, value, eq: TeX with the real numbers, shape, from: [{ label, key } or { label, go() }], src, note }
   "from" lists the numbers it was made from; each one opens in turn, and the trail at the top walks back.
   The panel is a non-modal side sheet: Escape closes it and focus goes back to the number that opened it. */
(function (root) {
  "use strict";
  const doc = document, specs = new Map();
  const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
  let panel = null, trail = [], opener = null;

  function build() {
    if (panel) return panel;
    panel = doc.createElement("aside");
    panel.className = "why"; panel.id = "why"; panel.hidden = true;
    panel.setAttribute("role", "dialog"); panel.setAttribute("aria-labelledby", "why-t");
    panel.innerHTML = `<div class="why-top"><p class="why-k">Where this number comes from</p><button type="button" class="why-x" aria-label="Close the trace">×</button></div>
      <nav class="why-trail" aria-label="Trace so far"></nav><div class="why-body" tabindex="-1"></div>`;
    doc.body.appendChild(panel);
    panel.querySelector(".why-x").addEventListener("click", close);
    panel.addEventListener("keydown", e => { if (e.key === "Escape") { e.stopPropagation(); close(); } });
    return panel;
  }
  function close() {
    if (!panel || panel.hidden) return;
    panel.hidden = true; trail = [];
    if (opener && opener.isConnected) opener.focus();
  }
  const resolve = s => (typeof s === "string" ? specs.get(s) : typeof s === "function" ? s() : s);

  function render() {
    const s = trail[trail.length - 1], body = panel.querySelector(".why-body");
    panel.querySelector(".why-trail").innerHTML = trail.length > 1 ? trail.map((t, i) => i < trail.length - 1
      ? `<button type="button" data-back="${i}">${esc(t.title)}</button><span aria-hidden="true">→</span>` : `<b aria-current="step">${esc(t.title)}</b>`).join("") : "";
    body.innerHTML = `<h3 id="why-t">${esc(s.title)}${s.value !== undefined ? ` <span class="why-v">= ${esc(s.value)}</span>` : ""}</h3>
      ${s.eq ? `<div class="why-eq" tabindex="0" role="group" aria-label="Equation with the real numbers; scroll sideways if it is cut off"><span data-tex="${esc(s.eq)}"></span></div>` : ""}
      ${s.shape ? `<p class="why-shape"><span>shape</span> ${esc(s.shape)}</p>` : ""}
      ${s.note ? `<p class="why-note">${s.note}</p>` : ""}
      ${s.from && s.from.length ? `<p class="why-sub">Made from</p><ul class="why-from">${s.from.map((f, i) => `<li>${f.key || f.spec ? `<button type="button" data-from="${i}">${esc(f.label)}</button>` : ""}${f.go ? `<button type="button" class="why-step${f.key || f.spec ? " small" : ""}" data-go="${i}">${f.key || f.spec ? "show the step" : esc(f.label) + ' <span class="why-go">go to step</span>'}</button>` : ""}</li>`).join("")}</ul>`
        : `<p class="why-sub why-root">This is where the trace starts: ${s.root || "a value read from the input, not computed from another number"}.</p>`}
      ${s.src ? `<p class="why-src"><span>computed by</span> <code>${esc(s.src)}</code></p>` : ""}`;
    body.querySelectorAll("[data-tex]").forEach(el => (root.katex ? root.katex.render(el.dataset.tex, el, { throwOnError: false, strict: "ignore", displayMode: true }) : (el.textContent = el.dataset.tex)));
    body.querySelectorAll("[data-from]").forEach(b => b.addEventListener("click", () => {
      const f = s.from[+b.dataset.from], n = resolve(f.key || f.spec); if (n) { trail.push(n); render(); }
    }));
    body.querySelectorAll("[data-go]").forEach(b => b.addEventListener("click", () => { const f = s.from[+b.dataset.go]; close(); f.go(); }));
    panel.querySelectorAll("[data-back]").forEach(b => b.addEventListener("click", () => { trail = trail.slice(0, +b.dataset.back + 1); render(); }));
    if (root.MO && root.MO.on && root.MO.on()) root.MO.reveal(Array.from(body.children), { y: 8, gap: 35 });
    body.focus();
  }

  function open(spec, from) {
    const s = resolve(spec); if (!s) return;
    build(); opener = from || doc.activeElement; trail = [s]; panel.hidden = false; render();
  }
  function add(key, spec) { specs.set(key, spec); }
  doc.addEventListener("click", e => {
    const b = e.target.closest && e.target.closest("[data-why]");
    if (b && specs.has(b.dataset.why)) { e.preventDefault(); open(b.dataset.why, b); }
  });
  root.WHY = { add, open, close, specs };
})(window);
