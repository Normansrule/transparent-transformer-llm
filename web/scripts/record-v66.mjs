// A screen recording for the v66 gate: the journey (the claw carries "What is the weather in Los Angeles?" through
// all ten stations), the transformer rebuilt by hand, the zoom into a block, then the journey bar carrying the
// question from stage page to stage page. Serve docs/ first (port 8001).  Run:  node web/scripts/record-v66.mjs out-dir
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

await p.goto(BASE + "index.html", { waitUntil: "networkidle" }); await wait(1500);
await p.click("#mp-journey"); await p.waitForLoadState("networkidle"); await wait(2500);
await to(".jr-rig", 64); await wait(800);
// the whole ride, station after station
await p.click("#jr-play");
await p.waitForFunction(() => document.querySelector("#jr-play").textContent.startsWith("Play"), null, { timeout: 180000 }); await wait(1500);
// rebuild the transformer by hand
await p.click('#jr-rail button[data-go="3"]'); await wait(4500);
await to("#mc-stack", 140); await wait(600);
await p.click('#mc-stack [data-b="1,0"]'); await wait(1800);
await p.click('#mc-stack [data-b="0,1"]'); await wait(1000);
await p.click('#mc-tower button.hd[data-h="0.2"]'); await wait(1800);
await p.click('#mc-real [data-p="llama-3-70b"]'); await wait(1600);
await p.click('#mc-tower button.hd[data-h="0.2"]'); await wait(800);
await to(".jr-rig", 64); await wait(400);
await p.click("#jr-next"); await wait(4200);           // zoom into a block
// the journey bar on the stage pages
await p.goto(BASE + "transformer.html", { waitUntil: "networkidle" }); await wait(2500);
for (let k = 0; k < 3; k++) { await p.click(".jbar a.next"); await p.waitForLoadState("networkidle"); await wait(2200); }
await ctx.close(); await browser.close();
console.log(errors.length ? "ERRORS " + errors.join("; ") : "recorded, no page errors");
