// A short screen recording of Track A's lessons for the phase gate: vectors (sunny against other tokens, neighbours of
// Paris), matrices (the first multiply, column by column), slopes (the nudge shrinking onto the tangent, and its
// error against h) and softmax (three temperatures, then your own question's chances).
// Serve docs/ first (port 8001).  Run:  node web/scripts/record-tracka.mjs out-dir
import { createRequire } from "node:module";
const require = createRequire(import.meta.url);
const { chromium } = require("playwright");
const OUT = process.argv[2] || "rec", BASE = process.env.BASE || "http://localhost:8001/learn/";
const browser = await chromium.launch();
const ctx = await browser.newContext({ viewport: { width: 1440, height: 900 }, colorScheme: "light", recordVideo: { dir: OUT, size: { width: 1440, height: 900 } } });
const p = await ctx.newPage(), wait = ms => p.waitForTimeout(ms);
const errors = []; p.on("pageerror", e => errors.push(e.message));
const glide = async (y, ms = 900) => { await p.evaluate(([y, ms]) => new Promise(r => { const s = scrollY, t0 = performance.now(); const f = t => { const k = Math.min(1, (t - t0) / ms), e = k < 0.5 ? 2 * k * k : 1 - (-2 * k + 2) ** 2 / 2; scrollTo(0, s + (y - s) * e); k < 1 ? requestAnimationFrame(f) : r(); }; requestAnimationFrame(f); }), [y, ms]); };
const to = async sel => { const y = await p.evaluate(s => document.querySelector(s).getBoundingClientRect().top + scrollY - 70, sel); await glide(y); };
const go = async page => { await p.goto(BASE + page, { waitUntil: "networkidle" }); await wait(900); };
const slide = async (sel, values, ms = 120) => { for (const v of values) { await p.$eval(sel, (el, v) => { el.value = v; el.dispatchEvent(new Event("input", { bubbles: true })); }, String(v)); await wait(ms); } };

// vectors
await go("vectors.html"); await wait(2000);
await to("#picture"); await wait(1800);
for (const w of [" stormy", " Tokyo", " sunny", " cloudy"]) { await p.click(`[data-w="${w}"]`); await wait(1500); }
await to("#try"); await wait(600);
await p.fill("#nb-in", " Paris"); await p.click("#nb-form button"); await wait(2200);
// matrices
await go("matrices.html"); await wait(1800);
await to("#picture"); await wait(1500);
await slide("#m-col", [0, 8, 16, 40, 64, 80, 128, 150, 191], 450);
await p.selectOption("#m-row", "7"); await wait(1500);
await to("#by-hand"); await wait(2500);
await to("#try"); await wait(600); await slide("#t-col", [0, 30, 70, 120, 170], 600); await wait(1200);
// slopes
await go("slopes.html"); await wait(1800);
await to("#picture"); await wait(800);
await slide("#s-h", [1.5, 1.2, 0.9, 0.6, 0.4, 0.2, 0.1, 0.05, 0.01], 350); await slide("#s-x", [-2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5], 300); await wait(1200);
await to("#by-hand"); await wait(1000); await p.evaluate(() => scrollBy(0, 420)); await wait(2500);
await to("#try"); await wait(600); await slide("#e-h", [-1, -2, -3, -4, -5, -6, -8, -10, -12], 500); await wait(1500);
// softmax
await go("softmax.html"); await wait(1800);
await to("#picture"); await wait(1200);
for (const t of ["0.5", "2", "1"]) { await p.click(`[data-t="${t}"]`); await wait(1600); }
await to("#by-hand"); await wait(2800);
await to("#try"); await wait(600); await slide("#sm-t", [1, 0.6, 0.3, 0.15, 0.5, 1, 1.6, 2.2, 3], 450); await wait(1500);
await ctx.close(); await browser.close();
console.log(errors.length ? "ERRORS " + errors.join("; ") : "recorded, no page errors");
