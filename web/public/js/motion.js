/* The course's motion layer, on anime.js (../vendor/anime/anime.umd.min.js, MIT, window.anime): staggered reveals,
   springs, SVG lines that draw themselves along the direction the numbers flow, heat maps that sweep in, a curve that
   bends from a straight line into its activation, and figures that rise with the scroll. window.MO.

   Two rules. Motion never invents a number: a value appears, moves or lights up, but no text ever shows an in-between
   value that the model did not compute. And with prefers-reduced-motion (or without anime.js) every call puts things
   straight in their final state; nothing is left hidden. */
(function (root) {
  "use strict";
  const A = root.anime || null, doc = document;
  const reduce = () => matchMedia("(prefers-reduced-motion: reduce)").matches;
  const on = () => !!A && !reduce();
  const list = t => (!t ? [] : typeof t === "string" ? Array.from(doc.querySelectorAll(t)) : t.length !== undefined && !t.tagName ? Array.from(t) : [t]);
  // one spring for the whole course: quick, a small overshoot, settles in about half a second
  const spring = (o = {}) => (A ? A.spring(Object.assign({ bounce: 0.3, duration: 520 }, o)) : null);
  const tidy = els => els.forEach(el => { el.style.removeProperty("opacity"); el.style.removeProperty("transform"); el.style.removeProperty("translate"); el.style.removeProperty("scale"); });
  const live = new WeakMap();                                         // el -> running animation, so a redraw cancels it
  function stop(els) { els.forEach(el => { const a = live.get(el); if (a) { a.revert ? a.revert() : a.cancel(); live.delete(el); } }); }

  /* Staggered entrance: each element rises a little and fades in, one after another, on a spring. */
  function reveal(target, o = {}) {
    const els = list(target).filter(el => el && el.isConnected);
    if (!els.length) return null;
    stop(els);
    if (!on()) { tidy(els); return null; }
    const a = A.animate(els, {
      opacity: { from: 0, to: 1, duration: o.fade || 240, ease: "outQuad" },
      translateY: { from: o.y ?? 14, to: 0, ease: spring(o.spring) },   // not "y": on SVG text that is the y attribute
      scale: o.scale ? { from: o.scale, to: 1, ease: spring(o.spring) } : undefined,
      delay: A.stagger(o.gap ?? 55, { start: o.start || 0, from: o.from || "first" }),
      onComplete: () => tidy(els),
    });
    els.forEach(el => live.set(el, a));
    return a;
  }

  /* A heading's words, one after another (the words stay plain text for screen readers: inline spans read as one line). */
  function words(el, o = {}) {
    if (!el) return null;
    if (!on()) return null;
    const nodes = [];
    Array.from(el.childNodes).forEach(n => {
      if (n.nodeType !== 3 || !n.textContent.trim()) { if (n.nodeType === 1) nodes.push(n); return; }
      const frag = doc.createElement("span"); frag.className = "mo-ws";
      n.textContent.split(/(\s+)/).forEach(w => {
        if (!w) return;
        if (/^\s+$/.test(w)) { frag.appendChild(doc.createTextNode(w)); return; }
        const s = doc.createElement("span"); s.className = "mo-w"; s.textContent = w; frag.appendChild(s); nodes.push(s);
      });
      n.replaceWith(frag);
    });
    return reveal(nodes, Object.assign({ y: 10, gap: 38, fade: 260 }, o));
  }

  /* SVG lines draw themselves. dir "fwd": from their start point; "back": from their end point, so a backward pass
     visibly runs right to left. Lines keep their own stroke; only the visible stretch is animated. */
  function draw(target, o = {}) {
    const els = list(target);
    if (!els.length) return null;
    if (!on()) return null;
    const d = A.svg.createDrawable(els);
    const a = A.animate(d, {
      draw: o.dir === "back" ? ["1 1", "0 1"] : ["0 0", "0 1"],
      ease: o.ease || "inOutCubic", duration: o.duration || 620,
      delay: o.delay != null ? o.delay : A.stagger(o.gap ?? 9, { start: o.start || 0, from: o.dir === "back" ? "last" : "first" }),
      onComplete: () => els.forEach(el => { ["pathLength", "stroke-dasharray", "stroke-dashoffset", "draw"].forEach(a => el.removeAttribute(a)); el.style.removeProperty("stroke-linecap"); }),
    });
    return a;
  }

  /* SVG circles pop in on a spring, by group (layer) one after another. */
  function pop(target, o = {}) {
    const els = list(target);
    if (!els.length || !on()) return null;
    return A.animate(els, {
      r: { from: o.from ?? 15, ease: spring({ bounce: 0.5, duration: 620 }) },
      delay: typeof o.delay === "function" ? o.delay : A.stagger(o.gap ?? 40, { start: o.start || 0 }),
    });
  }

  /* A plain number from 0 to 1 over time, for canvas pictures that draw themselves (heat maps, curves). frame(p) is
     called with p in [0, 1]; the last call is always frame(1). */
  function tween(frame, o = {}) {
    if (!on()) { frame(1); return null; }
    const s = { p: 0 };
    return A.animate(s, { p: 1, duration: o.duration || 700, ease: o.ease || "outQuad", delay: o.delay || 0, onUpdate: () => frame(s.p), onComplete: () => frame(1) });
  }

  /* Morph an SVG path from one shape to another with the same commands (a straight line into a curve). */
  function morph(path, fromD, toD, o = {}) {
    if (!path) return null;
    path.setAttribute("d", toD);
    if (!on()) return null;
    return A.animate(path, { d: [fromD, toD], duration: o.duration || 900, delay: o.delay || 0, ease: o.ease || spring({ bounce: 0.22, duration: 900 }) });
  }

  /* A marker that springs to a new place (the walker's progress bar, the journey's rail). */
  function slide(el, props, o = {}) {
    if (!el) return null;
    if (!on()) { Object.entries(props).forEach(([k, v]) => (el.style[k] = typeof v === "number" ? v + "px" : v)); return null; }
    return A.animate(el, Object.assign({ ease: spring(o.spring || { bounce: 0.25, duration: 560 }) }, props));
  }

  /* Scroll-linked rise: figures, equations and cards drift up into place as they scroll in, tied to the scroll
     position (anime's onScroll with sync). Opacity never drops, so nothing is ever unreadable or hidden. */
  const seen = new WeakSet();
  function scroll(target, o = {}) {
    if (!on()) return;
    list(target).forEach(el => {
      if (seen.has(el)) return; seen.add(el);
      const r = el.getBoundingClientRect();
      if (r.top < innerHeight * 0.9) return;                          // already on screen at load: leave it still
      A.animate(el, {
        y: [o.y ?? 26, 0], scale: [o.scale ?? 0.985, 1], ease: "linear", duration: 1000,
        autoplay: A.onScroll({ target: el, enter: "bottom top", leave: "bottom-=30% top", sync: 0.35 }),
      });
    });
  }

  // every lesson page: figures, equations, code and tables below the first screen rise with the scroll
  const LESSON = "main section[data-angle] > :is(figure, .eq, pre, .tbl-wrap, table, .note, .try, .row-btns), main section[data-angle] > div:not(.sr-only)";
  doc.addEventListener("DOMContentLoaded", () => { if (doc.querySelector("main section[data-angle]")) requestAnimationFrame(() => scroll(LESSON)); });

  /* The signature: the header's byte barcode (the question's 35 raw bytes) rises bar by bar on load, and ripples
     when the mark is hovered or focused. Bars only grow to their own height; nothing is invented. */
  function signature() {
    if (!on()) return;
    doc.querySelectorAll(".bytes-mark").forEach(svg => {
      const bars = Array.from(svg.querySelectorAll("rect"));
      A.animate(bars, { scaleY: { from: 0, to: 1, ease: spring({ bounce: 0.45, duration: 700 }) }, delay: A.stagger(16, { start: 120 }) });
      const host = svg.closest("a") || svg;
      const ripple = () => A.animate(bars, { scaleY: [1, 1.35, 1], duration: 520, ease: "inOutSine", delay: A.stagger(12) });
      host.addEventListener("mouseenter", ripple); host.addEventListener("focus", ripple);
    });
  }
  doc.addEventListener("DOMContentLoaded", signature);

  root.MO = { anime: A, on, reduce, spring, reveal, words, draw, pop, tween, morph, slide, scroll, stop, signature };
})(window);
