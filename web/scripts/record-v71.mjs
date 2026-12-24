// A screen recording for the v71 gate: the gated attention lesson (Track E on the map, a list played block by block
// with the gates opening and closing, the gate values per block, the race, the hand step and Try it).
// Serve docs/ first (port 8001).  Run:  node web/scripts/record-v71.mjs out-dir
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

await p.goto(BASE + "index.html", { waitUntil: "networkidle" }); await wait(1000);
await to("#track-E", 90); await wait(2200);
await p.goto(BASE + "gated.html", { waitUntil: "networkidle" }); await wait(2000);
await glide(500, 1600); await wait(1500);
await to("#ga-block", 120); await wait(600);
await p.click("#ga-play"); await wait(14500);                                          // block 4 reads the list
await p.click('#ga-block [data-v="0"]'); await wait(1800);                              // block 1: gates mostly open
await p.click('#ga-block [data-v="2"]'); await wait(1800);
await p.click('#ga-ex [data-v="2"]'); await wait(400); await p.click("#ga-play"); await wait(9000);
await to("#ga-hist", 160); await wait(3000);
await to("#ga-acc", 160); await wait(3500);
await to(".tk-tab", 200); await wait(1500);
const hand = await p.evaluate(() => [...document.querySelectorAll("h2, h3")].findIndex(h => /by hand/i.test(h.textContent)));
if (hand >= 0) { await p.evaluate(i => window.__h = [...document.querySelectorAll("h2, h3")][i], hand); const y = await p.evaluate(() => window.__h.getBoundingClientRect().top + scrollY - 80); await glide(y); await wait(3500); }
await to("#ty-w", 220); await wait(800);
await p.fill("#ty-w", "40"); await p.dispatchEvent("#ty-w", "change"); await wait(2500);
await p.fill("#ty-k", "4"); await p.dispatchEvent("#ty-k", "change"); await wait(3000);
await ctx.close(); await browser.close();
console.log(errors.length ? "ERRORS " + errors.join("; ") : "recorded, no page errors");
