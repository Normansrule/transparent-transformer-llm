// A short screen recording for the v67 gate: the keys-that-change lesson. Linear attention and DeltaNet read the same
// list where keys come back with new values (the ledger strikes old values, both models answer every question), then
// the recorded race with stale answers, the hand walk and live lists. Serve docs/ first (port 8001).
// Run:  node web/scripts/record-v67.mjs out-dir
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

await p.goto(BASE + "updates.html", { waitUntil: "networkidle" }); await wait(2500);
await to("#intuition"); await wait(3000);
await to("#picture"); await wait(800);
await p.click("#up-play"); await wait(16000);                       // 48 writes over 8 keys, linear attention against DeltaNet
await p.click('#up-ex [data-i="0"]'); await wait(800); await p.click("#up-play"); await wait(9500);   // every key new
await p.click('#up-a [data-k="gdn_last"]'); await p.click('#up-ex [data-i="1"]'); await wait(800); await p.click("#up-play"); await wait(10000);
await to("#up-acc", 160); await wait(4000);
await to("#by-hand"); await wait(4500);
await to("#try"); await wait(1500);
for (const k of ["24", "8", "2"]) { await p.fill("#ty-k", k); await p.dispatchEvent("#ty-k", "change"); await wait(3200); }
await ctx.close(); await browser.close();
console.log(errors.length ? "ERRORS " + errors.join("; ") : "recorded, no page errors");
