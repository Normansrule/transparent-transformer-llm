// A short screen recording for the v62 gate: gradient descent's Play the steps, the Process reward models lesson (a judge
// reading every step, the recorded picks, the hand table, your own working) and the Latent attention lesson (Play the ranks). Serve docs/ first (port 8001).  Run:  node web/scripts/record-v62.mjs out-dir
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

// gradient descent: the steps across the bowl
await go("descent.html"); await wait(1200); await to("#bowl-play", 120); await wait(600); await p.click("#bowl-play"); await wait(7500);
// Track E: process reward models
await go("prm.html"); await wait(1500); await to("#picture"); await wait(600); await p.click('#pr-kind [data-k="own"]'); await wait(1500);
await p.click("#pr-play"); await wait(4500); await p.click('#pr-kind [data-k="planted"]'); await wait(2500);
await to("#pr-acc", 160); await wait(4000);
await to("#by-hand"); await wait(3500);
await to("#try"); await wait(800); await p.fill("#ty-w", "1,0,0,1,1,0,1=1"); await p.dispatchEvent("#ty-w", "input"); await wait(3500);
// Track E: latent attention
await go("latent.html"); await wait(4000); await to("#picture"); await wait(1500); await p.click("#lt-play"); await wait(2000); await to("#lt-cache", 100); await wait(14000);
await to("#lt-curve", 160); await wait(3000);
await ctx.close(); await browser.close();
console.log(errors.length ? "ERRORS " + errors.join("; ") : "recorded, no page errors");
