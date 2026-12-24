// A short screen recording for the v64 gate: overfitting's Play the degrees and the State-space hybrids lesson
// (a hybrid reading a list token by token, the recorded race, the hand walk, live recall and real caches). Serve docs/ first (port 8001).  Run:  node web/scripts/record-v64.mjs out-dir
import { createRequire } from "node:module";
const require = createRequire(import.meta.url);
const { chromium } = require("playwright");
const OUT = process.argv[2] || "rec", BASE = process.env.BASE || "http://localhost:8001/learn/";
const browser = await chromium.launch();
const ctx = await browser.newContext({ viewport: { width: 1440, height: 900 }, colorScheme: "light", recordVideo: { dir: OUT, size: { width: 1440, height: 900 } } });
const p = await ctx.newPage(), wait = ms => p.waitForTimeout(ms);
const errors = []; p.on("pageerror", e => errors.push(e.message));
const go = async page => { await p.goto(BASE + page, { waitUntil: "networkidle" }); await wait(900); };
const glide = async (y, ms = 900) => { await p.evaluate(([y, ms]) => new Promise(r => { const s = scrollY, t0 = performance.now(); const f = t => { const k = Math.min(1, (t - t0) / ms), e = k < 0.5 ? 2 * k * k : 1 - (-2 * k + 2) ** 2 / 2; scrollTo(0, s + (y - s) * e); k < 1 ? requestAnimationFrame(f) : r(); }; requestAnimationFrame(f); }), [y, ms]); };
const to = async (sel, off = 70) => { const y = await p.evaluate(([s, o]) => document.querySelector(s).getBoundingClientRect().top + scrollY - o, [sel, off]); await glide(y); };

// overfitting: one more number to choose at a time
await go("overfit.html"); await wait(1200); await to("#of-play", 120); await wait(600); await p.click("#of-play"); await wait(11500);
// Track E: state-space hybrids
await go("hybrid.html"); await wait(2500); await to("#picture"); await wait(600);
await p.click('#hy-ex [data-i="1"]'); await wait(600); await p.click("#hy-play"); await wait(10500);
await p.click('#hy-kind [data-k="ssm4"]'); await wait(800); await p.click("#hy-play"); await wait(10500);
await to("#hy-acc", 160); await wait(3500);
await to("#by-hand"); await wait(3500);
await to("#try"); await wait(800); await p.fill("#ty-p", "48"); await p.dispatchEvent("#ty-p", "change"); await wait(4000);
await to("#ty-len", 200); await wait(500); for (const v of ["12", "15", "20"]) { await p.fill("#ty-len", v); await p.dispatchEvent("#ty-len", "input"); await wait(1200); }
await ctx.close(); await browser.close();
console.log(errors.length ? "ERRORS " + errors.join("; ") : "recorded, no page errors");
