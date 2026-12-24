// A short screen recording for the v56 gate: the sampling stage drawing each answer token from its strip of chances
// (stage D12), then the Count any transformer lesson (the bar stacked block by block, and the fit check). Serve docs/ first (port 8001).  Run:  node web/scripts/record-v56.mjs out-dir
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

// stage D12: the draw
await go("sampling.html"); await to("#draw-play", 200); await wait(700); await p.click("#draw-play"); await wait(13500);
await p.click("#draw-play"); await wait(500);
// Track E: count any transformer
await go("count.html"); await wait(1200); await to("#picture"); await wait(600); await p.click("#ct-play"); await wait(5600);
await p.click('#ct-pick [data-k="mixtral-8x7b"]'); await wait(500); await p.click("#ct-play"); await wait(6000);
await to("#by-hand"); await wait(2500);
await to("#try"); await wait(1000);
for (const b of ["8", "4"]) { await p.click(`#ft-bits [data-b="${b}"]`); await wait(1500); }
await p.$eval("#ft-ctx", el => { el.value = 1000; el.dispatchEvent(new Event("input", { bubbles: true })); }); await wait(1800);
await p.click('#ft-mem [data-g="80"]'); await wait(2000);
await ctx.close(); await browser.close();
console.log(errors.length ? "ERRORS " + errors.join("; ") : "recorded, no page errors");
