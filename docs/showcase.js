/*
 * showcase.js - the front of the classroom (docs/index.html): one forward pass, performed by the page.
 *   1. The hero is the lesson model's vocabulary: all 768 tokens, placed in 3D by the top three directions of its
 *      learned embedding matrix (principal components). Ask a question and your tokens light up and join into a
 *      path; the model's answer extends it, one token at a time. Every number is computed here, by engine.js.
 *   2. A pinned scroll story walks the same question through bytes, tokens, vectors, attention and odds.
 *   3. Big numbers, then a sideways walk through the labs, then the classroom.
 * Needs engine.js + model.js (window.Engine) and, for the galaxy, vendor/three (window.THREE). Without WebGL or
 * with reduced motion, everything still reads: the galaxy falls back to a still field, the scenes to a column.
 */
(function () {
  "use strict";
  const root = document.documentElement;
  if (window.self !== window.top) { root.classList.add("embedded"); return; }      // inside the studio app: classroom only
  const sx = document.getElementById("sx");
  if (!sx) return;
  const $ = (s, el = document) => el.querySelector(s), $$ = (s, el = document) => Array.from(el.querySelectorAll(s));
  const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const narrow = () => innerWidth <= 820;
  const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const vis = s => esc(s.replace(/ /g, "·").replace(/\n/g, "↵"));
  const clamp01 = v => Math.max(0, Math.min(1, v));

  // The five chapters of one forward pass: each owns a colour, used for its headline and its whole field.
  // (A design decision worth playing with: these hues and the dark fields under them set the page's mood.)
  const CHAPTERS = [
    { key: "bytes", hue: "#FFC53D", field: "#2A1A00" },
    { key: "tokens", hue: "#FF5D73", field: "#36061A" },
    { key: "vectors", hue: "#29D3FF", field: "#032536" },
    { key: "attention", hue: "#C86BFA", field: "#25093F" },
    { key: "odds", hue: "#5BF2A6", field: "#05291C" }];
  const RAINBOW = CHAPTERS.map(c => c.hue).concat("#FF8A3D");

  // ------------------------------------------------------------------ navigation: solid once scrolled, away while reading down
  const nav = $("#sxNav");
  let lastY = scrollY;
  addEventListener("scroll", () => {
    const y = scrollY;
    nav.classList.toggle("solid", y > 40);
    nav.classList.toggle("away", y > innerHeight * 0.9 && y > lastY + 4);
    if (y < lastY - 4) nav.classList.remove("away");
    lastY = y;
  }, { passive: true });

  // ------------------------------------------------------------------ entrances: heading, then text, then picture
  const rise = new IntersectionObserver(es => es.forEach(e => {
    if (!e.isIntersecting) return;
    const sibs = $$("[data-rise]", e.target.parentElement), i = Math.max(0, sibs.indexOf(e.target));
    e.target.style.transitionDelay = `${Math.min(i, 6) * 75}ms`;
    e.target.classList.add("in");
    rise.unobserve(e.target);
  }), { threshold: 0.15 });
  $$("[data-rise]", sx).forEach(el => rise.observe(el));

  // ------------------------------------------------------------------ the vocabulary, placed by meaning
  const E = window.Engine;
  function placeTokens() {
    const V = E.V, D = E.D, W = E.weights("aligned")["embed.tok"], mean = new Float64Array(D);
    for (let v = 0; v < V; v++) for (let i = 0; i < D; i++) mean[i] += W[v * D + i] / V;
    const X = new Float64Array(V * D);
    for (let v = 0; v < V; v++) for (let i = 0; i < D; i++) X[v * D + i] = W[v * D + i] - mean[i];
    const comps = [];
    for (let c = 0; c < 3; c++) {                                   // power iteration, as engine.js's tokenMap does for 2
      let u = new Float64Array(D).map((_, i) => Math.sin(i * 1.7 + c));
      for (let it = 0; it < 40; it++) {
        const y = new Float64Array(D);
        for (let v = 0; v < V; v++) { let s = 0; for (let i = 0; i < D; i++) s += X[v * D + i] * u[i]; for (let i = 0; i < D; i++) y[i] += s * X[v * D + i]; }
        for (const q of comps) { let d = 0; for (let i = 0; i < D; i++) d += y[i] * q[i]; for (let i = 0; i < D; i++) y[i] -= d * q[i]; }
        const n = Math.hypot(...y) || 1; u = y.map(z => z / n);
      }
      comps.push(u);
    }
    const P = new Float32Array(V * 3);
    for (let v = 0; v < V; v++) for (let c = 0; c < 3; c++) { let s = 0; for (let i = 0; i < D; i++) s += X[v * D + i] * comps[c][i]; P[v * 3 + c] = s; }
    for (let c = 0; c < 3; c++) {                                   // whiten: each direction gets the same spread
      let s = 0; for (let v = 0; v < V; v++) s += P[v * 3 + c] ** 2;
      s = Math.sqrt(s / V) || 1; for (let v = 0; v < V; v++) P[v * 3 + c] /= s;
    }
    const radius = Array.from({ length: V }, (_, v) => Math.hypot(P[v * 3], P[v * 3 + 1], P[v * 3 + 2]));
    const order = radius.map((_, v) => v).sort((a, b) => radius[a] - radius[b]);
    order.forEach((v, rank) => {                                    // keep each token's direction and its rank by distance,
      const to = 6.2 * Math.cbrt((rank + 0.5) / V) / (radius[v] || 1);   // so the cloud fills a ball evenly
      for (let c = 0; c < 3; c++) P[v * 3 + c] *= to;
    });
    return P;
  }
  let HUE = null;
  function tokenColour(P, v) {                                   // hue from the angle in the first two directions,
    if (!HUE) {                                                   // spread evenly round the colour wheel by rank, so
      const V = P.length / 3, ang = Array.from({ length: V }, (_, k) => Math.atan2(P[k * 3 + 1], P[k * 3]));   // neighbours keep
      HUE = new Float32Array(V); ang.map((_, k) => k).sort((a, b) => ang[a] - ang[b]).forEach((k, r) => { HUE[k] = r / V; });  // neighbouring hues
    }
    const z = Math.tanh(P[v * 3 + 2] / 3), l = 0.56 + 0.1 * z;
    return [(HUE[v] * 2 + 0.18 * z + 1) % 1, 0.95, l];           // twice round the wheel: more colour, neighbours still close
  }
  const hsl = ([h, s, l]) => `hsl(${Math.round(h * 360)} ${Math.round(s * 100)}% ${Math.round(l * 100)}%)`;

  // ------------------------------------------------------------------ the galaxy (three.js)
  let galaxy = null;
  const P = E ? placeTokens() : null;
  function makeGalaxy(canvas) {
    const THREE = window.THREE;
    if (!THREE || !P) return null;
    let renderer;
    try { renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, powerPreference: "high-performance" }); }
    catch (e) { return null; }
    const DPR = Math.min(devicePixelRatio || 1, 1.75);
    renderer.setPixelRatio(DPR);
    const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(50, 1, 0.1, 100);
    camera.position.set(0, 0, 15);
    const world = new THREE.Group(); scene.add(world);
    const V = E.V;

    const vert = `attribute float size; attribute float lit; attribute vec3 tint; uniform float uTime; uniform float uDpr;
      varying vec3 vTint; varying float vLit;
      void main(){ vTint = tint; vLit = lit; vec4 mv = modelViewMatrix * vec4(position, 1.0);
        float tw = 0.85 + 0.15 * sin(uTime * 1.3 + position.x * 3.1 + position.y * 2.3);
        gl_PointSize = size * tw * (1.0 + lit * 2.6) * uDpr * (220.0 / -mv.z); gl_Position = projectionMatrix * mv; }`;
    const frag = `varying vec3 vTint; varying float vLit;
      void main(){ vec2 d = gl_PointCoord - 0.5; float r = length(d); if (r > 0.5) discard;
        float glow = smoothstep(0.5, 0.0, r), core = smoothstep(0.14, 0.0, r);
        vec3 c = mix(vTint, vec3(1.0), core * (0.35 + vLit * 0.65));
        gl_FragColor = vec4(c * 1.25, glow * (0.7 + vLit * 0.3)); }`;
    const uniforms = { uTime: { value: 0 }, uDpr: { value: DPR } };
    const mat = new THREE.ShaderMaterial({ vertexShader: vert, fragmentShader: frag, uniforms, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending });

    // the 768 tokens
    const g = new THREE.BufferGeometry(), tint = new Float32Array(V * 3), size = new Float32Array(V), lit = new Float32Array(V), col = new THREE.Color();
    for (let v = 0; v < V; v++) {
      col.setHSL(...tokenColour(P, v)); tint.set([col.r, col.g, col.b], v * 3);
      size[v] = v < 256 ? 0.9 : 1.55;                               // raw bytes smaller than learned pieces
    }
    g.setAttribute("position", new THREE.BufferAttribute(P, 3));
    g.setAttribute("tint", new THREE.BufferAttribute(tint, 3));
    g.setAttribute("size", new THREE.BufferAttribute(size, 1));
    g.setAttribute("lit", new THREE.BufferAttribute(lit, 1));
    world.add(new THREE.Points(g, mat));

    // dust, for depth
    const N = 2400, dp = new Float32Array(N * 3), dt = new Float32Array(N * 3), ds = new Float32Array(N), dl = new Float32Array(N);
    for (let i = 0; i < N; i++) {
      const r = 9 + Math.random() * 22, a = Math.random() * Math.PI * 2, b = Math.acos(2 * Math.random() - 1);
      dp.set([r * Math.sin(b) * Math.cos(a), r * Math.sin(b) * Math.sin(a), r * Math.cos(b)], i * 3);
      col.set(RAINBOW[i % RAINBOW.length]); dt.set([col.r * 0.5, col.g * 0.5, col.b * 0.5], i * 3); ds[i] = 0.25 + Math.random() * 0.35;
    }
    const dg = new THREE.BufferGeometry();
    dg.setAttribute("position", new THREE.BufferAttribute(dp, 3)); dg.setAttribute("tint", new THREE.BufferAttribute(dt, 3));
    dg.setAttribute("size", new THREE.BufferAttribute(ds, 1)); dg.setAttribute("lit", new THREE.BufferAttribute(dl, 1));
    const dust = new THREE.Points(dg, mat); scene.add(dust);

    // the path of a question through meaning: a line plus a spark travelling along it
    const pathMat = new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.9, blending: THREE.AdditiveBlending, depthWrite: false });
    let path = null, curve = null, sparkT = 0;
    const sparkG = new THREE.BufferGeometry();
    sparkG.setAttribute("position", new THREE.BufferAttribute(new Float32Array(3), 3));
    sparkG.setAttribute("tint", new THREE.BufferAttribute(new Float32Array([1, 1, 1]), 3));
    sparkG.setAttribute("size", new THREE.BufferAttribute(new Float32Array([2.4]), 1));
    sparkG.setAttribute("lit", new THREE.BufferAttribute(new Float32Array([1]), 1));
    const spark = new THREE.Points(sparkG, mat); spark.visible = false; world.add(spark);
    function setPath(ids) {
      if (path) { world.remove(path); path.geometry.dispose(); path = null; }
      const pts = ids.map(v => new THREE.Vector3(P[v * 3], P[v * 3 + 1], P[v * 3 + 2]));
      if (pts.length < 2) { spark.visible = false; return; }
      curve = new THREE.CatmullRomCurve3(pts, false, "centripetal");
      const n = Math.max(60, pts.length * 28), pos = curve.getPoints(n), cols = new Float32Array(pos.length * 3), c = new THREE.Color();
      pos.forEach((_, i) => { c.setHSL((i / pos.length * 0.85 + 0.05) % 1, 1, 0.62); cols.set([c.r, c.g, c.b], i * 3); });
      const geo = new THREE.BufferGeometry().setFromPoints(pos);
      geo.setAttribute("color", new THREE.BufferAttribute(cols, 3));
      path = new THREE.Line(geo, pathMat); world.add(path); spark.visible = true; sparkT = 0;
    }

    // light: each token's glow eases towards its target
    const target = new Float32Array(V);
    function light(ids, on = 1) { ids.forEach(v => { if (v < V) target[v] = on; }); }
    function clear() { target.fill(0); setPath([]); }

    // turning: drag to spin with inertia, the pointer tilts the camera a little
    let vx = calm ? 0 : 0.0016, vy = 0, drag = null, tiltX = 0, tiltY = 0, mouse = null;
    canvas.addEventListener("pointerdown", e => { drag = { x: e.clientX, y: e.clientY, t: performance.now() }; canvas.setPointerCapture(e.pointerId); });
    canvas.addEventListener("pointermove", e => {
      const r = canvas.getBoundingClientRect(); mouse = { x: e.clientX - r.left, y: e.clientY - r.top };
      tiltX = (mouse.x / r.width - 0.5); tiltY = (mouse.y / r.height - 0.5);
      if (!drag) return;
      const dx = e.clientX - drag.x, dy = e.clientY - drag.y, dt = Math.max(8, performance.now() - drag.t);
      world.rotation.y += dx * 0.005; world.rotation.x = Math.max(-1.2, Math.min(1.2, world.rotation.x + dy * 0.004));
      vx = dx * 0.005 / dt * 16; vy = dy * 0.004 / dt * 16;          // hand the drag's speed to the spin
      drag = { x: e.clientX, y: e.clientY, t: performance.now() };
    });
    const endDrag = () => { drag = null; };
    canvas.addEventListener("pointerup", endDrag); canvas.addEventListener("pointercancel", endDrag);
    canvas.addEventListener("pointerleave", () => { mouse = null; tip.style.opacity = 0; });

    // hover: the nearest token on screen, named
    const tip = $("#sxTip"), v3 = new THREE.Vector3();
    function hover() {
      if (!mouse || drag) { tip.style.opacity = 0; return; }
      const r = canvas.getBoundingClientRect(); let best = -1, bd = 22 * 22;
      for (let v = 0; v < V; v++) {
        v3.set(P[v * 3], P[v * 3 + 1], P[v * 3 + 2]).applyMatrix4(world.matrixWorld).project(camera);
        const x = (v3.x + 1) / 2 * r.width, y = (1 - v3.y) / 2 * r.height, d = (x - mouse.x) ** 2 + (y - mouse.y) ** 2;
        if (d < bd && v3.z < 1) { bd = d; best = v; tip.style.left = x + "px"; tip.style.top = y + "px"; }
      }
      if (best < 0) { tip.style.opacity = 0; return; }
      tip.textContent = `${E.piece(best).replace(/ /g, "·").replace(/\n/g, "↵")}  · token ${best}`;
      tip.style.background = hsl(tokenColour(P, best)); tip.style.opacity = 1;
    }

    function resize() {
      const w = canvas.clientWidth, h = canvas.clientHeight;
      renderer.setSize(w, h, false); camera.aspect = w / h;
      camera.position.z = w < 700 ? 21 : 15; camera.updateProjectionMatrix();
      world.position.set(w > 900 ? 3.6 : 0, w > 900 ? 0.4 : 2.2, 0);   // beside the headline on wide screens, above it on phones
      dust.position.copy(world.position);
    }
    addEventListener("resize", resize); resize();

    let running = true, t0 = performance.now(), frame = 0;
    new IntersectionObserver(es => { running = es[0].isIntersecting; if (running) loop(); }).observe(canvas);
    document.addEventListener("visibilitychange", () => { if (!document.hidden && running) loop(); });
    let raf = 0;
    function loop() {
      cancelAnimationFrame(raf);
      raf = requestAnimationFrame(function tick(now) {
        if (!running || document.hidden) return;
        const t = (now - t0) / 1000; uniforms.uTime.value = calm ? 0 : t;
        if (!drag) { world.rotation.y += vx; world.rotation.x += vy; vx += ((calm ? 0 : 0.0016) - vx) * 0.02; vy *= 0.94; world.rotation.x *= 0.995; }
        dust.rotation.y -= calm ? 0 : 0.0004;
        camera.position.x += (tiltX * 1.6 - camera.position.x) * 0.04; camera.position.y += (-tiltY * 1.2 - camera.position.y) * 0.04;
        camera.lookAt(world.position.x * 0.55, world.position.y * 0.55, 0);
        let changed = false;
        for (let v = 0; v < V; v++) { const d = target[v] - lit[v]; if (Math.abs(d) > 0.002) { lit[v] += d * 0.08; changed = true; } }
        if (changed) g.attributes.lit.needsUpdate = true;
        if (curve && spark.visible) {
          sparkT = (sparkT + 0.0035) % 1; const p = curve.getPointAt(sparkT);
          sparkG.attributes.position.array.set([p.x, p.y, p.z]); sparkG.attributes.position.needsUpdate = true;
        }
        if (++frame % 3 === 0) hover();
        renderer.render(scene, camera);
        raf = requestAnimationFrame(tick);
      });
    }
    loop();
    return { light, clear, setPath, colourOf: v => hsl(tokenColour(P, v)) };
  }

  // ------------------------------------------------------------------ the live question
  const form = $("#sxAsk"), q = $("#sxQ"), answer = $("#sxAnswer"), words = $$("#sxH1 span");
  const chipTone = v => { const [h, s, l] = tokenColour(P, v); return [h, s, Math.max(l, 0.66)]; };   // chips a little lighter, for reading
  const colourOf = v => P ? hsl(chipTone(v)) : RAINBOW[v % RAINBOW.length];
  function inkOn(v) {                                            // the ink with more contrast against this token's colour
    if (!P) return "#100a1e";
    const [h, s, l] = chipTone(v), a = s * Math.min(l, 1 - l);
    const f = n => { const k = (n + h * 12) % 12; return l - a * Math.max(-1, Math.min(k - 3, 9 - k, 1)); };
    const lin = c => c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
    const Y = 0.2126 * lin(f(0)) + 0.7152 * lin(f(8)) + 0.0722 * lin(f(4));
    return (Y + 0.05) / 0.0573 >= 1.05 / (Y + 0.05) ? "#100a1e" : "#fff";      // contrast with #100a1e (luminance ~0.007) vs white
  }
  let busy = false, seed = 1, current = null;
  function sweepHeadline() {                                     // the headline lights up as the "thinking" passes through it
    words.forEach((w, i) => setTimeout(() => { w.style.color = RAINBOW[i % RAINBOW.length]; w.classList.add("lit"); }, i * 110));
    setTimeout(() => words.forEach((w, i) => setTimeout(() => { w.style.color = ""; w.classList.remove("lit"); }, i * 80)), 2600);
  }
  async function think(prompt, sync = true) {
    if (busy || !E || !prompt.trim()) return;
    busy = true; const btn = $("button", form); btn.classList.add("busy"); btn.textContent = "Thinking";
    const special = new Set([E.V - 3, E.V - 2, E.V - 1]);          // <|user|>, <|assistant|>, <|end|>
    const ids = E.encode(E.formatPrompt(prompt)), mine = ids.filter(v => !special.has(v) && v >= 0);
    answer.innerHTML = ""; sweepHeadline();
    if (galaxy) { galaxy.clear(); galaxy.light(mine, 1); galaxy.setPath(mine); }
    await new Promise(r => setTimeout(r, calm ? 0 : 450));
    const steps = E.generate("aligned", ids, { temperature: 0.7, seed: seed++, maxNew: 40 });
    const out = steps.filter(s => !special.has(s.id));
    const path = mine.slice();
    for (const s of out) {
      const el = document.createElement("span"); el.className = "tk"; el.textContent = s.piece; el.style.background = colourOf(s.id); el.style.color = inkOn(s.id);
      answer.appendChild(el); path.push(s.id);
      if (galaxy) { galaxy.light([s.id], 1); galaxy.setPath(path); }
      await new Promise(r => setTimeout(r, calm ? 0 : 85));
    }
    answer.setAttribute("aria-label", "The model answers: " + E.textOf(steps));
    current = analyse(prompt, ids, steps);
    renderPass(current);
    btn.classList.remove("busy"); btn.textContent = "Think again"; busy = false;
    const classroom = document.getElementById("prompt");           // the classroom below follows the same question
    if (sync && classroom && typeof window.runLive === "function") { classroom.value = prompt; try { window.runLive(); } catch (e) { /* the classroom shows its own errors */ } }
  }
  form.addEventListener("submit", e => { e.preventDefault(); think(q.value); });
  $$(".sx-tries button").forEach(b => b.addEventListener("click", () => { q.value = b.dataset.q; think(q.value); }));

  // ------------------------------------------------------------------ one forward pass, measured
  function analyse(prompt, ids, steps) {
    const bytes = Array.from(new TextEncoder().encode(prompt));
    const toks = E.encode(prompt);
    const w = E.weights("aligned"), D = E.D, emb = toks.map(v => Array.from(w["embed.tok"].subarray(v * D, v * D + D)));
    const ins = E.inspect("aligned", ids.slice(-E.config.context_length));
    const lastLayer = ins.cap.attention[ins.cap.attention.length - 1], T = ins.T;
    const row = new Array(T).fill(0);
    lastLayer.forEach(map => map[T - 1].forEach((a, j) => { row[j] += a / lastLayer.length; }));
    // the odds worth showing: the step of the answer where the model was least sure
    let at = -1, sure = ins.top[0].p;
    steps.forEach((s, i) => {
      const c = s.candidates; if (!c || !c.length || s.id >= E.V - 3) return;
      if (c[0].p_raw < sure) { sure = c[0].p_raw; at = i; }
    });
    const ctx = ids.concat(steps.slice(0, Math.max(0, at)).map(s => s.id)), logits = Array.from(E.logitsFor("aligned", ctx));
    const probs = E.softmax(logits), order = logits.map((_, i) => i).sort((a, b) => logits[b] - logits[a]).slice(0, 6);
    const top = order.map(i => ({ piece: E.piece(i), score: logits[i], p: probs[i] }));
    const after = at > 0 ? E.textOf(steps.slice(0, at)) : prompt;
    return { prompt, bytes, toks, emb, attnIds: ins.ids, attn: row, top, after, nMerges: E.nMerges, V: E.V, D };
  }
  const viz = $("#sxViz"), chapters = $$(".sx-chapter"), dots = $$(".sx-dots i b");
  function heat(v, m) {
    const t = Math.max(-1, Math.min(1, v / m)), a = Math.pow(Math.abs(t), 0.65);
    const lo = [3, 37, 54], hi = t >= 0 ? [41, 211, 255] : [255, 93, 115];
    return `rgb(${lo.map((x, k) => Math.round(x + (hi[k] - x) * a)).join(",")})`;
  }
  let svgCount = 0;
  function attnSvg(d, w, h) {
    const gid = "sxArc" + (svgCount++), n = d.attnIds.length, pad = 30, step = (w - 2 * pad) / Math.max(1, n - 1), base = h * 0.72, last = n - 1;
    const mx = Math.max(...d.attn.slice(0, last), 1e-6);
    let s = `<defs><linearGradient id="${gid}" x1="0" x2="1"><stop offset="0" stop-color="#29D3FF"/><stop offset="1" stop-color="#C86BFA"/></linearGradient></defs>`;
    d.attn.forEach((a, j) => {
      if (j === last) return;
      const x0 = pad + j * step, x1 = pad + last * step, r = (x1 - x0) / 2, wgt = a / mx;
      s += `<path d="M${x0},${base} A${r},${Math.min(r, h * 0.62)} 0 0 1 ${x1},${base}" fill="none" stroke="url(#${gid})" stroke-linecap="round"
        stroke-width="${(1 + wgt * 16).toFixed(1)}" opacity="${(0.25 + wgt * 0.75).toFixed(2)}" pathLength="1" stroke-dasharray="1" stroke-dashoffset="1"
        style="transition:stroke-dashoffset 1.2s cubic-bezier(.22,1,.36,1) ${(j * 40)}ms"/>`;
    });
    d.attnIds.forEach((v, j) => {
      const x = pad + j * step, lab = E.piece(v).replace(/ /g, "·").replace(/\n/g, "↵");
      s += `<circle cx="${x}" cy="${base}" r="${j === last ? 9 : 5}" fill="${j === last ? "#C86BFA" : "#F4F1FF"}"/>`;
      s += `<text x="${x}" y="${base + 26}" text-anchor="end" transform="rotate(-50 ${x} ${base + 26})">${esc(lab.length > 12 ? lab.slice(0, 11) + "…" : lab)}</text>`;
    });
    return `<svg viewBox="0 0 ${w} ${h}" role="img" aria-label="attention from the last token to each earlier token">${s}</svg>`;
  }
  function renderPass(d) {
    if (!d) return;
    const pct = p => p >= 0.9995 ? ">99.9" : p >= 0.1 ? (p * 100).toFixed(1) : p >= 0.0001 ? (p * 100).toFixed(2) : "<0.01";
    $("#sxB").innerHTML = d.bytes.slice(0, 48).map((b, i) => `<span class="sx-byte" style="transition-delay:${i * 18}ms">${esc(String.fromCharCode(b) === " " ? "·" : String.fromCharCode(b))}<small>${b}</small></span>`).join("");
    $("#sxT").innerHTML = d.toks.map((v, i) => `<span class="sx-tok" style="background:${colourOf(v)};color:${inkOn(v)};transition-delay:${i * 45}ms">${vis(E.piece(v))}<small>${v}</small></span>`).join("");
    const m = Math.max(...d.emb.flat().map(Math.abs)) * 0.7;
    $("#sxE").innerHTML = d.emb.map((row, i) => `<span class="sx-col" style="transition-delay:${i * 50}ms">${row.slice(0, 32).map(v => `<i style="background:${heat(v, m)}"></i>`).join("")}</span>`).join("")
      + `<span class="sx-vlab">${d.toks.length} tokens, 32 of the ${d.D} numbers in each (cyan above zero, coral below)</span>`;
    $("#sxA").innerHTML = attnSvg(d, 900, 520);
    const top = d.top, lo = Math.min(...top.map(t => t.score)) - 1, span = top[0].score - lo;
    const w = t => ((t.score - lo) / span).toFixed(3);
    $("#sxO").innerHTML = top.map((t, i) => `<div class="sx-bar"><span>${vis(t.piece)}</span><span style="--w:0;transition-delay:${i * 70}ms" data-w="${w(t)}"></span><span>${t.score.toFixed(1)}<small>${pct(t.p)}%</small></span></div>`).join("")
      + `<span class="sx-vlab">scores before softmax; the odds after it underneath</span>`;
    const fill = (sel, html) => { const el = $(sel); if (el) el.innerHTML = html; };
    fill("#sxNB", d.bytes.length); fill("#sxNT", d.toks.length); fill("#sxNM", d.nMerges.toLocaleString("en")); fill("#sxND", d.D);
    const words = d.after.trim().split(/\s+/), tail = (words.length > 4 ? "…" : "") + words.slice(-4).join(" ");
    fill("#sxNV", d.V); fill("#sxNA", esc(tail)); fill("#sxNP", `“${esc(top[0].piece.trim() || top[0].piece)}”`); fill("#sxNQ", pct(top[0].p));
    fill("#sxN2", top[1] ? `“${esc(top[1].piece.trim() || top[1].piece)}” ${pct(top[1].p)}%` : "");
    fill("#sxNS1", top[0].score.toFixed(1)); fill("#sxNS2", top[1].score.toFixed(1));
    // the same story as a column, for phones and reduced motion
    $("#sxMobile").innerHTML = CHAPTERS.map((c, k) => {
      const ch = chapters[k], row = [
        d.bytes.slice(0, 18).map(b => `<span class="sx-byte" style="--s:1;width:38px;height:44px">${esc(String.fromCharCode(b) === " " ? "·" : String.fromCharCode(b))}<small>${b}</small></span>`).join(""),
        d.toks.map(v => `<span class="sx-tok" style="--s:1;background:${colourOf(v)};color:${inkOn(v)};font-size:18px;padding:8px 10px">${vis(E.piece(v))}</span>`).join(""),
        d.emb.slice(0, 12).map(rw => `<span class="sx-col" style="--s:1;height:160px;width:18px">${rw.slice(0, 32).map(v => `<i style="background:${heat(v, m)}"></i>`).join("")}</span>`).join(""),
        attnSvg(d, 600, 360).replace("<svg ", '<svg style="width:100%;height:auto" '),
        top.slice(0, 5).map(t => `<div class="sx-bar" style="width:100%"><span>${vis(t.piece)}</span><span style="transform:scaleX(${w(t)})"></span><span>${t.score.toFixed(1)}<small>${pct(t.p)}%</small></span></div>`).join("")][k];
      return `<section style="--hue:${c.hue};--field:${c.field}"><h2 style="color:${c.hue}">${$("h2", ch).innerHTML}</h2><p>${$("p", ch).innerHTML}</p><div class="row">${row}</div></section>`;
    }).join("");
    $$("#sxMobile svg path").forEach(p => p.setAttribute("stroke-dashoffset", "0"));
    activate(chapterNow, true);
  }

  // ------------------------------------------------------------------ the pinned story: scroll decides the chapter
  const pass = $("#sxPass"), stage = $("#sxStage");
  let chapterNow = -1;
  function activate(k, force) {
    if (k === chapterNow && !force) return;
    chapterNow = k;
    stage.style.setProperty("--field", CHAPTERS[Math.max(0, k)].field);
    chapters.forEach((c, i) => c.classList.toggle("on", i === k));
    $$(":scope > div", viz).forEach((v, i) => {
      const on = i === k; v.classList.toggle("on", on);
      $$(".sx-byte,.sx-tok,.sx-col", v).forEach(el => el.style.setProperty("--s", on ? 1 : 0));
      $$("path", v).forEach(p => p.setAttribute("stroke-dashoffset", on ? "0" : "1"));
      $$(".sx-bar span[data-w]", v).forEach(b => b.style.setProperty("--w", on ? b.dataset.w : 0));
    });
  }
  function onScroll() {
    if (narrow() || calm) return;
    const r = pass.getBoundingClientRect(), span = pass.offsetHeight - innerHeight;
    const p = clamp01(-r.top / span) * 5, k = Math.min(4, Math.floor(p));
    dots.forEach((d, i) => d.style.setProperty("--fill", clamp01(p - i)));
    activate(k);
  }

  // ------------------------------------------------------------------ numbers: count up once, drift a little
  const nums = $$(".sx-num");
  const counter = new IntersectionObserver(es => es.forEach(e => {
    if (!e.isIntersecting) return;
    counter.unobserve(e.target);
    const b = $("b", e.target), to = parseFloat(b.dataset.to), dec = +(b.dataset.dec || 0), t0 = performance.now(), dur = calm ? 1 : 1400;
    (function step(now) {
      const x = clamp01((now - t0) / dur), v = to * (1 - Math.pow(1 - x, 4));
      b.textContent = v.toLocaleString("en", { minimumFractionDigits: dec, maximumFractionDigits: dec });
      if (x < 1) requestAnimationFrame(step);
    })(t0);
  }), { threshold: 0.4 });
  nums.forEach(n => counter.observe(n));

  // ------------------------------------------------------------------ the rooms: vertical scroll walks sideways
  const rooms = $("#sxRooms"), track = $("#sxTrack");
  function sizeRooms() {
    if (narrow() || calm) { rooms.style.removeProperty("--h"); return; }
    rooms.style.setProperty("--h", `${innerHeight + Math.max(0, track.scrollWidth - innerWidth) + innerHeight * 0.15}px`);
  }
  function walkRooms() {
    if (narrow() || calm) return;
    const r = rooms.getBoundingClientRect(), span = rooms.offsetHeight - innerHeight;
    const p = clamp01((-r.top - innerHeight * 0.05) / (span - innerHeight * 0.1));
    track.style.transform = `translate3d(${-p * Math.max(0, track.scrollWidth - innerWidth)}px,0,0)`;
  }

  let ticking = false;
  addEventListener("scroll", () => {
    if (ticking) return; ticking = true;
    requestAnimationFrame(() => {
      ticking = false; onScroll(); walkRooms();
      nums.forEach(n => { const r = n.getBoundingClientRect(); n.style.setProperty("--y", ((r.top + r.height / 2) / innerHeight - 0.5).toFixed(3)); });
    });
  }, { passive: true });
  addEventListener("resize", () => { sizeRooms(); onScroll(); walkRooms(); });

  // ------------------------------------------------------------------ start
  sx.classList.remove("noscript");
  galaxy = makeGalaxy($("#sxGalaxy"));
  if (!galaxy) $(".sx-hero").classList.add("still");
  sizeRooms(); onScroll(); walkRooms();
  if (E) { const first = q.value; current = analyse(first, E.encode(E.formatPrompt(first)), []); renderPass(current); if (galaxy) setTimeout(() => think(first, false), calm ? 0 : 900); }
})();
