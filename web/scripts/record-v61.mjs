// A short screen recording for the v61 gate: the output stage replaying one turn through the agent loop, then the
// Distillation lesson (teacher and students pass by pass, accuracy by length, the hand table, a live test). Serve docs/ first (port 8001).  Run:  node web/scripts/record-v61.mjs out-dir
import { createRequire } from "node:module";
const require = createRequire(import.meta.url);
const { chromium } = require("playwright");
const OUT = process.argv[2] || "rec", BASE = process.env.BASE || "http://localhost:8001/learn/";
const browser = await chromium.launch();
const ctx = await browser.newContext({ viewport: { width: 1440, height: 900 }, colorScheme: "light", recordVideo: { dir: OUT, size: { width: 1440, height: 900 } } });
const p = await ctx.newPage(), wait = ms => p.waitForTimeout(ms);
const errors = []; p.on("pageerror", e => errors.push(e.message));
const glide = async (y, ms = 900) => { await p.evaluate(([y, ms]) => new Promise(r => { const s = scrollY, t0 = performance.now(); const f = t => { const k = Math.min(1, (t - t0) / ms), e = k < 0.5 ? 2 * k * k : 1 - (-2 * k + 2) ** 2 / 2; scrollTo(0, s + (y - s) * e); k < 1 ? requestAnimationFrame(f) : r(); }; requestAnimationFrame(f); }), [y, ms]); };
const to = async (sel, off = 70) => { const y = await p.evaluate(([s, o]) => document.querySelector(s).getBoundingClientRect().top + scrollY - o, [sel, off]); await glide(y); };
const go = async page => { await p.goto(BASE + page, { waitUntil: "networkidle" }); await wait(900); };

// output stage: one turn through the loop
await go("output.html"); await wait(2500); await to("#stations", 120); await wait(800);
await p.click("#loop-play"); await wait(2500); await to("#loop", 300); await wait(9000);
// Track E: distillation
await go("distill.html"); await wait(1500); await to("#picture"); await wait(600); await p.click("#ds-play"); await wait(8000);
await to("#ds-acc", 160); await wait(3000);
await to("#by-hand"); await wait(3000);
await to("#try"); await wait(800); await p.click('#ty-k [data-k="10"]'); await wait(7000);
await ctx.close(); await browser.close();
console.log(errors.length ? "ERRORS " + errors.join("; ") : "recorded, no page errors");
