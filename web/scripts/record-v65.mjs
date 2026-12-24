// A short screen recording for the v65 gate: linear regression's Play the search and the Gated DeltaNet lesson
// (a model reading a list with its memory rewritten in place, the recorded race, the hand walk, live recall and add
// against overwrite). Serve docs/ first (port 8001).  Run:  node web/scripts/record-v65.mjs out-dir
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

// linear regression: slope after slope, and the loss of each
await go("linreg.html"); await wait(1200); await to("#lr-plot", 90); await wait(600); await p.click("#lr-play"); await wait(12500);
// Track E: Gated DeltaNet
await go("delta.html"); await wait(2500); await to("#picture"); await wait(600);
await p.click("#dn-play"); await wait(10500);
await p.click('#dn-kind [data-k="ssm4"]'); await wait(800); await p.click("#dn-play"); await wait(10000);
await p.click('#dn-kind [data-k="gdn_last"]'); await wait(800); await p.click('#dn-ex [data-i="2"]'); await wait(800); await p.click("#dn-play"); await wait(15500);
await to("#dn-acc", 160); await wait(3500);
await to("#by-hand"); await wait(4000);
await to("#try"); await wait(800); await p.fill("#ty-p", "48"); await p.dispatchEvent("#ty-p", "change"); await wait(4000);
await to("#ty-mode", 200); await wait(800);
for (const v of ["8", "24", "48"]) { await p.fill("#ty-n", v); await p.dispatchEvent("#ty-n", "input"); await wait(1100); }
await p.click('#ty-mode [data-m="reuse"]'); await wait(1200);
for (const v of ["8", "24", "48"]) { await p.fill("#ty-n", v); await p.dispatchEvent("#ty-n", "input"); await wait(1100); }
await ctx.close(); await browser.close();
console.log(errors.length ? "ERRORS " + errors.join("; ") : "recorded, no page errors");
