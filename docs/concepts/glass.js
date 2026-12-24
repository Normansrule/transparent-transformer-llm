/* Concept B - the glass transformer.
   Every tensor of one forward pass becomes a slab of cells (one cell = one number), laid out along the z axis in the
   order they are computed. Cell colour and height both encode the value. One InstancedMesh per tensor (38 draw calls)
   lets the tensors outside the current stop fade to glass; hover picking intersects the ray with each slab's plane
   instead of testing ~30k boxes. Type your own sentence and the whole machine is rebuilt from its real numbers. */
(function () {
  "use strict";
  const THREE = window.THREE, I = window.Inspector, $ = s => document.querySelector(s);
  const still = matchMedia("(prefers-reduced-motion: reduce)");
  const tex = (s, el) => window.katex ? katex.render(s, el, { throwOnError: false, strict: "ignore", displayMode: true }) : (el.textContent = s);
  // one hue per kind of tensor: the label dots, the rail and the glass share them
  const HUE = { embedding: "#ffd23f", block: "#3cf2d0", attention: "#bba2ff", mlp: "#ff9f45", output: "#ff5c8a", sampling: "#c8f05a", input: "#ffd23f", tokens: "#ffd23f" };
  const BLOCK_GLASS = [0x3cf2d0, 0xffc857, 0xbba2ff, 0xff5c8a];

  let tr, check, ins, STOPS = [];
  const short = id => tr.byId[id].label.replace(/ \(block \d\)/, "");

  // ---------------------------------------------------------------- the story: one stop per section
  const stopsFor = tr => [
    { rail: "Overview", ids: [], hue: "#3cf2d0" },
    { rail: "Embedding", hue: HUE.embedding, title: "Tokens become vectors", ids: ["tok_emb", "pos_emb", "x0"], eq: "x^{(0)}_i = W_E[t_i] + W_P[i]",
      text: `Each of the ${tr.T} tokens looks up a row of ${tr.D} numbers, then adds a second row that encodes its position. The result is the residual stream: the running state every block reads and adds to.` },
    { rail: "Q, K, V", hue: HUE.block, title: "Normalise, then ask three questions", ids: ["L0.ln1", "L0.Q", "L0.K", "L0.V"], eq: "Q = \\hat{X} W_Q,\\quad K = \\hat{X} W_K,\\quad V = \\hat{X} W_V",
      text: "Layer norm rescales each row. Then three matrix multiplications turn every token into a query (what am I looking for?), a key (what do I offer?) and a value (what do I hand over?)." },
    { rail: "Attention", hue: HUE.attention, title: "Who looks at whom", ids: ["L0.A0", "L0.A1", "L0.A2", "L0.A3"], eq: "A = \\mathrm{softmax}\\!\\left(\\frac{Q K^{\\top}}{\\sqrt{d_k}} + M\\right)",
      text: `Four heads, each a ${tr.T} by ${tr.T} grid. Row i says how much token i draws from each earlier token. The missing triangle is the causal mask: no token may see the future.` },
    { rail: "Add back", hue: HUE.block, title: "Blend, project, add back", ids: ["L0.heads", "L0.attn_out", "L0.x_mid"], eq: "x' = x + \\big[A^{(1)}V^{(1)} \\,|\\, \\cdots \\,|\\, A^{(4)}V^{(4)}\\big] W_O",
      text: "Each head's weighted average of values is laid side by side, mixed by one more matrix, and added to the stream. Added, not swapped: the original information survives." },
    { rail: "MLP", hue: HUE.mlp, title: "Widen, bend, narrow", ids: ["L0.ln2", "L0.mlp_pre", "L0.mlp_act", "L0.mlp_out", "L0.x_out"], eq: "x^{(1)} = x' + \\mathrm{GELU}(\\hat{x}' W_1 + b_1)\\, W_2 + b_2",
      text: "The multi-layer perceptron (MLP) works on each token alone. It widens 64 numbers to 256, bends them with GELU, and narrows them back. Watch the slab grow four times wider." },
    { rail: "Block 1", hue: "#ffc857", title: "Block 1: same recipe, new weights", ids: ["L1.x_mid", "L1.A0", "L1.A1", "L1.A2", "L1.A3", "L1.mlp_act", "L1.x_out"], eq: "x^{(2)} = \\mathrm{Block}_1\\big(x^{(1)}\\big)",
      text: "The second block repeats the whole procedure with its own weights. Two blocks is tiny; large models stack dozens." },
    { rail: "Output", hue: HUE.output, title: "Read off the last position", ids: ["h_final", "logits", "probs"], eq: "p = \\mathrm{softmax}\\big(\\mathrm{LN}_f(x_T)\\, W_E^{\\top}\\big)",
      text: `Only the last row predicts what comes next. It is scored against all ${tr.V} tokens with the same table that embedded them, then softmax turns scores into probabilities. Top pick: <b class="pick">${I.esc(tr.top[0].piece)}</b> at ${(tr.top[0].p * 100).toFixed(1)}%, then <b class="pick2">${I.esc(tr.top[1].piece)}</b> at ${(tr.top[1].p * 100).toFixed(1)}%.` },
  ];

  const story = $("#story"), rail = $("#rail");
  function buildStory() {
    story.querySelectorAll(".stop:not(.hero)").forEach(s => { io && io.unobserve(s); s.remove(); });
    rail.innerHTML = "";
    STOPS.forEach((s, k) => {
      if (k > 0) {
        const sec = document.createElement("section"); sec.className = "stop"; sec.dataset.stop = k; sec.id = "stop-" + k; sec.setAttribute("aria-labelledby", "t" + k);
        sec.style.setProperty("--hue", s.hue);
        sec.innerHTML = `<div class="card"><p class="step">${k} / ${STOPS.length - 1}</p><h2 id="t${k}">${s.title}</h2><p>${s.text}</p><div class="eq"></div><div class="go" role="group" aria-label="Open in the Tensor Inspector">${s.ids.map(id => `<button type="button" class="press" data-op="${id}"><i style="background:${HUE[tr.byId[id].stage] || "#fff"}"></i>${I.esc(short(id))}</button>`).join("")}</div></div>`;
        tex(s.eq, sec.querySelector(".eq"));
        sec.querySelectorAll("[data-op]").forEach(b => b.addEventListener("click", () => ins.open(b.dataset.op, b)));
        story.append(sec);
        io && io.observe(sec);
      }
      rail.insertAdjacentHTML("beforeend", `<li style="--hue:${s.hue}"><a href="#stop-${k}" data-k="${k}"><span>${s.rail}</span></a></li>`);
    });
    $("#tokens").innerHTML = tr.pieces.map((p, k) => `<span class="${p.startsWith("<|") ? "sp" : ""}" style="animation-delay:${k * 45}ms;--hue:${["#ffd23f", "#3cf2d0", "#bba2ff", "#ff9f45", "#ff5c8a", "#c8f05a", "#38bdf8"][k % 7]}">${I.show(p)}</span>`).join("");
  }

  // ---------------------------------------------------------------- 3D: the parts that never change
  const canvas = $("#gl");
  let renderer;
  try { renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, powerPreference: "high-performance" }); }
  catch (e) { renderer = null; }
  const scene = renderer && new THREE.Scene(), camera = new THREE.PerspectiveCamera(38, 1, 0.5, 1400);
  let world = null, slabs = [], count = 0, io = null;
  const H = 1.7;                                     // tallest cell, in cell widths
  if (scene) {
    scene.fog = new THREE.Fog(new THREE.Color("#22104a"), 90, 420);
    scene.add(new THREE.AmbientLight(0xffffff, 1.7));
    const sun = new THREE.DirectionalLight(0xffffff, 1.3); sun.position.set(0.5, 1, 0.8); scene.add(sun);
  }
  const cursor = scene && new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(1, 1, 1)), new THREE.LineBasicMaterial({ color: 0xffffff }));
  if (cursor) { cursor.visible = false; scene.add(cursor); }
  const labels = $("#labels"), geo = new THREE.BoxGeometry(1, 1, 1);

  function buildWorld() {
    if (world) { world.traverse(o => { if (o.material) o.material.dispose(); if (o.geometry && o.geometry !== geo) o.geometry.dispose(); }); scene.remove(world); }
    world = new THREE.Group(); scene.add(world); labels.innerHTML = ""; slabs = []; count = 0;
    const L = [], Z = { z: 0 };
    const at = (id, x = 0, y = 0, dz = 0) => { Z.z -= dz; L.push({ id, x, y, z: Z.z }); };
    at("tok_emb", -40, 0, 0); at("pos_emb", 40, 0, 0); at("x0", 0, 0, 26);
    const blockSpan = [];
    for (let l = 0; l < tr.L; l++) {
      const p = `L${l}.`, start = Z.z;
      at(p + "ln1", 0, 0, 24); at(p + "Q", -70, 0, 24); at(p + "K", 0, 0, 0); at(p + "V", 70, 0, 0);
      at(p + "A0", -(tr.T + 3) * 1.5, 0, 24); at(p + "A1", -(tr.T + 3) * 0.5, 0, 0); at(p + "A2", (tr.T + 3) * 0.5, 0, 0); at(p + "A3", (tr.T + 3) * 1.5, 0, 0);
      at(p + "heads", 0, 0, 24); at(p + "attn_out", 0, 0, 22); at(p + "x_mid", 0, 0, 22);
      at(p + "ln2", 0, 0, 24); at(p + "mlp_pre", 0, 0, 26); at(p + "mlp_act", 0, 0, 24); at(p + "mlp_out", 0, 0, 26); at(p + "x_out", 0, 0, 22);
      blockSpan.push([start - 12, Z.z + 10]);
    }
    at("h_final", 0, 0, 30); at("logits", 0, 0, 26); at("probs", 0, 0, 26);
    const M = new THREE.Matrix4(), Q = new THREE.Quaternion(), P = new THREE.Vector3(), S = new THREE.Vector3(), C = new THREE.Color();
    L.forEach(s => {
      const op = s.op = tr.byId[s.id], g = s.g = I.grid(op), col = I.colour(op), masked = I.scaleOf(op).masked, cells = [];
      s.left = s.x - g.cols / 2; s.top = s.y + g.rows / 2;
      for (let r = 0; r < g.rows; r++) for (let c = 0; c < g.cols; c++) { const i = r * g.cols + c; if (i < op.data.length && !(masked && c > r)) cells.push([r, c, i]); }
      s.mat = new THREE.MeshLambertMaterial({ color: 0xffffff, transparent: true, opacity: 1 }); s.alpha = 1; s.want = 1;
      const mesh = s.mesh = new THREE.InstancedMesh(geo, s.mat, cells.length);
      cells.forEach(([r, c, i], k) => {
        const v = op.data[i], h = 0.1 + H * Math.abs(I.unit(op, v));
        P.set(s.left + c + 0.5, s.top - r - 0.5, s.z + h / 2); S.set(0.84, 0.84, h);
        M.compose(P, Q, S); mesh.setMatrixAt(k, M);
        const rgb = col(v); C.setRGB(rgb[0] / 255, rgb[1] / 255, rgb[2] / 255, THREE.SRGBColorSpace); mesh.setColorAt(k, C);
      });
      count += cells.length; world.add(mesh); slabs.push(s);
      const d = document.createElement("div"); d.className = "lbl dim";
      d.innerHTML = `<i style="background:${HUE[op.stage] || "#fff"}"></i>${I.esc(short(s.id).replace(/^Attention weights, h/, "H"))}<span class="s">${op.shape.join("×")}</span>`;
      labels.append(d); s.el = d;
    });
    // glass: one tinted enclosure per block, and the residual stream as a lit rail running underneath
    blockSpan.forEach(([z0, z1], l) => {
      const w = 300, h = 46, d = z0 - z1, box = new THREE.BoxGeometry(w, h, d), tint = BLOCK_GLASS[l % BLOCK_GLASS.length];
      const glass = new THREE.Mesh(box, new THREE.MeshBasicMaterial({ color: tint, transparent: true, opacity: 0.05, depthWrite: false, side: THREE.DoubleSide }));
      glass.position.set(0, 2, (z0 + z1) / 2); world.add(glass);
      const edges = new THREE.LineSegments(new THREE.EdgesGeometry(box), new THREE.LineBasicMaterial({ color: tint, transparent: true, opacity: 0.55 }));
      edges.position.copy(glass.position); world.add(edges);
    });
    const spine = ["x0", ...Array.from({ length: tr.L }, (_, l) => [`L${l}.x_mid`, `L${l}.x_out`]).flat(), "h_final"].map(id => new THREE.Vector3(0, -11, slabs.find(q => q.id === id).z));
    world.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(spine), new THREE.LineBasicMaterial({ color: 0x3cf2d0, transparent: true, opacity: 0.8 })));
  }

  // ---------------------------------------------------------------- camera
  const box = ids => { const b = new THREE.Box3(); ids.forEach(id => { const s = slabs.find(q => q.id === id); b.expandByPoint(new THREE.Vector3(s.left, s.top, s.z)); b.expandByPoint(new THREE.Vector3(s.left + s.g.cols, s.top - s.g.rows, s.z + 2)); }); return b; };
  function view(k) {
    const ids = STOPS[k].ids.length ? STOPS[k].ids : slabs.map(s => s.id), b = box(ids), c = b.getCenter(new THREE.Vector3()), sz = b.getSize(new THREE.Vector3());
    // deep stops (three or more tensors one behind another) are seen from the side, flat ones from the front.
    // Distance: fit the bounding sphere into ~58% of the screen width (the text card owns the rest on desktop).
    const zs = new Set(ids.map(id => slabs.find(q => q.id === id).z)), deep = k === 0 || zs.size > 2, r = sz.length() / 2;
    const dir = k === 0 ? new THREE.Vector3(1, 0.5, 0.62) : deep ? new THREE.Vector3(0.85, 0.5, 0.95) : new THREE.Vector3(0.3, 0.25, 1);
    const half = Math.atan(Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)) * Math.max(0.6, camera.aspect)), fill = (innerWidth > 900 ? 0.58 : 0.9) * (k === 0 ? 1.45 : 1);
    const dist = Math.max(30, r / Math.tan(half) / fill);
    return { pos: c.clone().add(dir.normalize().multiplyScalar(dist)), tgt: c };
  }
  let cur = null, from = null, to = null, t0 = 0, dirty = true, active = -1;
  const ease = t => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);
  function go(k, force) {
    if (k === active && !force) return; active = k;
    rail.querySelectorAll("a").forEach(a => +a.dataset.k === k ? a.setAttribute("aria-current", "step") : a.removeAttribute("aria-current"));
    if (!scene) return;
    const on = new Set(STOPS[k].ids);
    slabs.forEach(s => { s.el.classList.toggle("dim", !on.has(s.id)); s.want = k === 0 || on.has(s.id) ? 1 : 0.07; });
    to = view(k); from = cur ? { pos: cur.pos.clone(), tgt: cur.tgt.clone() } : to; t0 = performance.now();
    if (still.matches || !cur) { cur = to; to = null; }
    dirty = true;
  }

  // ---------------------------------------------------------------- build (first load, and every new sentence)
  function build(prompt) {
    tr = Trace.run(prompt); check = Trace.verify(tr);
    if (ins) ins.el.remove();
    ins = I.create(tr, { verify: check });
    STOPS = stopsFor(tr);
    buildStory();
    if (scene) { buildWorld(); cur = null; const k = Math.max(0, active); active = -1; go(k); }
    $("#build-status").textContent = `${tr.T} tokens, ${count.toLocaleString()} numbers on screen. Next token: ${tr.top[0].piece} (${(tr.top[0].p * 100).toFixed(1)}%). Largest gap between the two implementations: ${check.worst.toExponential(1)}.`;
    window.__glass = { count, slabs: slabs.length, go, tr };
  }
  $("#ask").addEventListener("submit", e => {
    e.preventDefault(); const p = $("#prompt").value.trim();
    if (!p) { $("#build-status").textContent = "Type a sentence first."; $("#prompt").focus(); return; }
    build(p);
  });

  if (!scene) {
    $(".hero").insertAdjacentHTML("beforeend", '<p class="fallback">This browser could not start WebGL, so the 3D model is off. Every tensor is still here: scroll on and open any of them in the Tensor Inspector.</p>');
    build($("#prompt").value.trim());
    return;
  }
  renderer.setPixelRatio(Math.min(2, devicePixelRatio));
  io = new IntersectionObserver(es => es.forEach(e => e.isIntersecting && go(+e.target.dataset.stop)), { rootMargin: "-45% 0px -45% 0px" });
  io.observe($(".hero"));

  // pointer: gentle parallax and picking
  const ndc = new THREE.Vector2(), par = new THREE.Vector2(), ray = new THREE.Raycaster(), tip = $("#tip");
  let hover = null, pointerIn = false;
  canvas.addEventListener("pointermove", e => {
    const r = canvas.getBoundingClientRect(); ndc.set((e.clientX - r.left) / r.width * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
    if (!still.matches) par.set(ndc.x, ndc.y);
    pointerIn = true; pick(e.clientX, e.clientY); dirty = true;
  });
  canvas.addEventListener("pointerleave", () => { pointerIn = false; hover = null; tip.hidden = true; cursor.visible = false; dirty = true; });
  canvas.addEventListener("click", () => hover && ins.open(hover.s.id));
  function pick(x, y) {
    ray.setFromCamera(ndc, camera);
    const o = ray.ray.origin, d = ray.ray.direction; let best = null;
    for (const s of slabs) {
      if (Math.abs(d.z) < 1e-6 || s.want < 0.5) continue;
      const t = (s.z + 0.3 - o.z) / d.z; if (t <= 0 || (best && t >= best.t)) continue;
      const hx = o.x + d.x * t, hy = o.y + d.y * t, c = Math.floor(hx - s.left), r = Math.floor(s.top - hy);
      if (c < 0 || r < 0 || c >= s.g.cols || r >= s.g.rows) continue;
      const i = r * s.g.cols + c; if (i >= s.op.data.length || (s.op._scale.masked && c > r)) continue;
      best = { s, r, c, i, t };
    }
    hover = best;
    if (!best) { tip.hidden = true; cursor.visible = false; canvas.style.cursor = "crosshair"; return; }
    const s = best.s, op = s.op, v = op.data[best.i];
    const where = s.g.wrapped ? `token ${I.show(tr.vocab[best.i])}` : op.shape.length === 1 ? `feature ${best.c}` : op.shape[1] === tr.T ? `${I.show(tr.pieces[best.r])} → ${I.show(tr.pieces[best.c])}` : `${I.show(tr.pieces[best.r])} · feature ${best.c}`;
    tip.innerHTML = `<span class="k"><i style="background:${HUE[op.stage] || "#fff"}"></i>${I.esc(short(s.id))}</span><br>${where}<br>value <b>${Trace.fmt(v, 5)}</b>`;
    tip.hidden = false; tip.style.left = Math.min(innerWidth - 220, x + 16) + "px"; tip.style.top = Math.min(innerHeight - 90, y + 16) + "px";
    canvas.style.cursor = "pointer";
    const h = 0.1 + H * Math.abs(I.unit(op, v));
    cursor.visible = true; cursor.position.set(s.left + best.c + 0.5, s.top - best.r - 0.5, s.z + h / 2); cursor.scale.set(1, 1, h + 0.1);
  }

  function size() {
    const w = innerWidth, h = innerHeight; renderer.setSize(w, h, false); camera.aspect = w / h;
    if (w > 900) camera.setViewOffset(w, h, -w * 0.16, 0, w, h); else camera.clearViewOffset();
    camera.updateProjectionMatrix(); if (active >= 0) { cur = view(active); to = null; } dirty = true;
  }

  const v3 = new THREE.Vector3();
  let frames = 0, fpsT = performance.now(); window.__fps = 0;
  function frame(now) {
    requestAnimationFrame(frame);
    if (!cur) return;
    if (to) {
      const t = Math.min(1, (now - t0) / 1300), e = ease(t);
      cur = { pos: from.pos.clone().lerp(to.pos, e), tgt: from.tgt.clone().lerp(to.tgt, e) };
      if (t >= 1) { cur = to; to = null; }
      dirty = true;
    }
    for (const s of slabs) if (Math.abs(s.alpha - s.want) > 0.004) {
      s.alpha = still.matches ? s.want : s.alpha + (s.want - s.alpha) * 0.12; s.mat.opacity = s.alpha; s.mat.depthWrite = s.alpha > 0.5; dirty = true;
    }
    if (!dirty && !pointerIn) return;
    const dd = cur.pos.distanceTo(cur.tgt); scene.fog.near = dd * 0.7; scene.fog.far = dd * 2.6;
    camera.position.copy(cur.pos).add(v3.set(par.x * 4, par.y * 2.5, 0)); camera.lookAt(cur.tgt);
    renderer.setClearColor(0x000000, 0); renderer.render(scene, camera); dirty = false;
    const w = innerWidth, h = innerHeight;
    for (const s of slabs) {
      if (s.el.classList.contains("dim")) continue;
      v3.set(s.x, s.top + 1.6, s.z).project(camera);
      s.el.style.transform = `translate(${(v3.x * 0.5 + 0.5) * w}px, ${(-v3.y * 0.5 + 0.5) * h}px) translate(-50%, -100%)`;
    }
    frames++; if (now - fpsT > 1000) { window.__fps = frames * 1000 / (now - fpsT); frames = 0; fpsT = now; }
  }

  build($("#prompt").value.trim());
  addEventListener("resize", size); size();
  // ?fps in the address shows frames per second while the camera moves (the 60 fps check on a real laptop)
  if (/[?&]fps/.test(location.search)) {
    const m = document.createElement("div"); m.className = "tip"; m.style.cssText = "left:12px;bottom:12px;top:auto;min-width:0"; document.body.append(m);
    setInterval(() => { m.textContent = `${window.__fps.toFixed(0)} fps · ${count.toLocaleString()} cells · ${slabs.length} draw calls`; }, 500);
    setInterval(() => { go((active + 1) % STOPS.length); }, 2600);             // keep the camera moving so every frame renders
  }
  go(0, true); requestAnimationFrame(frame);
})();
