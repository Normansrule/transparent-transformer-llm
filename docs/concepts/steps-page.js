/* The step-by-step page: pick a model (the live lesson model, or a trace recorded from a 1-2B model), a sentence,
   a block, a head and a token to follow; every step is rebuilt from the real numbers. */
(function () {
  "use strict";
  const $ = s => document.querySelector(s), I = window.Inspector;
  let tr = null, ins = null, state = { pos: null, layer: 0, head: 0 }, source = "lesson";
  const K = (t, el) => window.katex ? katex.render(t, el, { throwOnError: false, strict: "ignore" }) : (el.textContent = t);
  document.querySelectorAll(".k[data-tex]").forEach(el => K(el.dataset.tex, el));

  const size = n => (n >= 1e9 ? `${(n / 1e9).toFixed(2)} billion` : n >= 1e6 ? `${(n / 1e6).toFixed(1)} million` : n.toLocaleString());
  function seg(box, n, current, attr, labels, disabled) {
    box.innerHTML = Array.from({ length: n }, (_, k) => `<button type="button" class="press" data-${attr}="${labels ? labels[k] : k}" aria-pressed="${(labels ? labels[k] : k) === current}"${disabled ? " disabled" : ""}>${labels ? labels[k] : k}</button>`).join("");
  }
  function controls() {
    const layers = tr.recorded ? tr.meta.recorded_layers : Array.from({ length: tr.L }, (_, k) => k);
    seg($("#blocks"), layers.length, state.layer, "layer", layers);
    seg($("#heads"), tr.H, state.head, "head", null, tr.recorded);
    if (tr.recorded) $("#heads").insertAdjacentHTML("beforeend", `<span class="note">recorded for head 0</span>`);
    const pos = state.pos ?? tr.T - 1;
    $("#positions").innerHTML = tr.pieces.map((p, k) => `<button type="button" class="press tokbtn" data-pos="${k}" aria-pressed="${k === pos}"${tr.recorded ? " disabled" : ""}>${I.show(p)}</button>`).join("");
    document.querySelectorAll("[data-layer]").forEach(b => b.addEventListener("click", () => { state.layer = +b.dataset.layer; draw(); }));
    document.querySelectorAll("[data-head]").forEach(b => b.addEventListener("click", () => { state.head = +b.dataset.head; draw(); }));
    document.querySelectorAll("[data-pos]").forEach(b => b.addEventListener("click", () => { state.pos = +b.dataset.pos; draw(); }));
  }
  function draw() {
    const y = scrollY;
    const steps = tr.recorded ? (tr.steps[String(state.layer)] || []) : Steps.build(tr, state);
    const n = Steps.render($("#steps"), steps, tr, ins);
    const groups = [...new Set(steps.map(s => s.group))];
    $("#jump").innerHTML = groups.map(g => `<a href="#g-${g.replace(/\W+/g, "-")}">${g.replace(/^./, c => c.toUpperCase())}</a>`).join("");
    const checked = steps.filter(s => s.model !== null && s.model !== undefined), worst = Math.max(0, ...checked.map(s => Math.abs(s.value - s.model)));
    $("#status").textContent = `${n} steps for ${tr.recorded ? `${tr.model.name} (${size(tr.model.params)} parameters, recorded ${tr.meta.recorded})` : "the lesson model (computed live)"}. `
      + `${checked.length} worked results checked against the model's own tensors; largest gap ${worst.toExponential(1)}.`;
    controls();
    scrollTo(0, y);
  }
  function makeInspector(verify) { if (ins) ins.el.remove(); ins = I.create(tr, { verify, steps: false }); }

  async function run(e) {
    e && e.preventDefault();
    if (source === "lesson") {
      const p = $("#prompt").value.trim();
      if (!p) { $("#status").textContent = "Type a sentence first."; return; }
      tr = Trace.run(p); makeInspector(Trace.verify(tr));
      state.pos = Math.min(state.pos ?? tr.T - 1, tr.T - 1); state.layer = Math.min(state.layer, tr.L - 1);
    } else {
      $("#status").textContent = "Loading the recorded trace…";
      try { tr = await Recorded.load("../traces/" + source + "/"); }
      catch (err) { $("#status").textContent = `Could not load the trace (${err.message}). Open this page through a local web server, e.g. python -m http.server in docs/.`; return; }
      I.resetPalette(); makeInspector(null);
      state = { pos: tr.T - 1, layer: tr.meta.recorded_layers[0], head: 0 };
      $("#prompt").value = tr.prompt;
    }
    $("#prompt").disabled = source !== "lesson";
    draw();
  }

  // recorded traces written by open_model.py trace (docs/traces/index.json)
  async function traces() {
    let list = window.TRACE_INDEX;
    if (!list) try { list = await (await fetch("../traces/index.json")).json(); } catch (e) { list = []; }
    for (const t of list || []) $("#model").insertAdjacentHTML("beforeend", `<option value="${I.esc(t.folder)}">${I.esc(t.model)}: recorded, ${size(t.params)} parameters</option>`);
    if (!list || !list.length) $("#model").insertAdjacentHTML("beforeend", `<option disabled>No recorded 1-2B traces yet: see the Scale page to make one</option>`);
    const want = new URLSearchParams(location.search).get("trace");
    if (want && list.some(t => t.folder === want)) { $("#model").value = want; source = want; run(); }
  }
  $("#model").addEventListener("change", () => { source = $("#model").value; run(); });
  $("#controls").addEventListener("submit", run);

  const themeBtn = $("#theme"), root = document.documentElement;
  const isDark = () => root.dataset.theme === "dark" || (root.dataset.theme !== "light" && matchMedia("(prefers-color-scheme: dark)").matches);
  const label = () => themeBtn.setAttribute("aria-label", isDark() ? "Switch to light mode" : "Switch to dark mode");
  themeBtn.addEventListener("click", () => {
    root.dataset.theme = isDark() ? "light" : "dark"; try { localStorage.setItem("tt-theme", root.dataset.theme); } catch (e) {}
    label(); I.resetPalette(); tr.ops.forEach(o => { delete o._scale; }); draw();
  });
  label();
  // deep links from the other pages: steps.html?prompt=...&layer=1&head=2#s-softmax_attn
  const qs = new URLSearchParams(location.search);
  if (qs.get("prompt")) $("#prompt").value = qs.get("prompt");
  if (qs.has("layer")) state.layer = +qs.get("layer") || 0;
  if (qs.has("head")) state.head = +qs.get("head") || 0;
  if (qs.has("pos")) state.pos = +qs.get("pos");
  run(); traces();
  function hit() {
    document.querySelectorAll(".step.hit").forEach(e => e.classList.remove("hit"));
    const el = location.hash && document.getElementById(decodeURIComponent(location.hash.slice(1)));
    if (el && el.classList.contains("step")) { el.scrollIntoView({ block: "start" }); el.classList.add("hit"); }
  }
  if (!qs.get("trace")) hit();
  addEventListener("hashchange", hit);
  window.__steps = { get tr() { return tr; }, draw, state };
})();
