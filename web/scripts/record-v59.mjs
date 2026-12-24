// A short screen recording for the v59 gate: the alignment stage replaying every preference pair (D11), then the
// Learning to think lesson (a group of answers before and after reward training, the recorded curves, a live test). Serve docs/ first (port 8001).  Run:  node web/scripts/record-v59.mjs out-dir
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

// stage D11: every preference pair, before and after
await go("alignment.html"); await wait(1500); await to("#vote-play", 200); await wait(700); await p.click("#vote-play"); await wait(4500);
await wait(1500);
// Track E: learning to think
await go("think.html"); await wait(1500); await to("#picture"); await wait(600); await p.click("#tk-play"); await wait(8500);
await p.click("#tk-again"); await wait(2000);
await to("#tk-curve", 160); await wait(3000);
await to("#by-hand"); await wait(3000);
await to("#try"); await wait(800); await p.click('#ty-k [data-k="10"]'); await wait(12000);
await ctx.close(); await browser.close();
console.log(errors.length ? "ERRORS " + errors.join("; ") : "recorded, no page errors");
