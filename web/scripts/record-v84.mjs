// A screen recording for the v84 gate: train the 100-layer twin live on the Centurion page. Keep the changes, take steps
// on the whole question, watch the losses and the map change, see Talk to it use the new weights, undo and go back.
// Serve docs/ first (port 8001).  Run:  node web/scripts/record-v84.mjs out-dir
import { createRequire } from "node:module";
const require = createRequire(import.meta.url);
const { chromium } = require("playwright");
const OUT = process.argv[2] || "rec", BASE = process.env.BASE || "http://localhost:8001/learn/";
const browser = await chromium.launch();
const ctx = await browser.newContext({ viewport: { width: 1440, height: 900 }, colorScheme: "dark", recordVideo: { dir: OUT, size: { width: 1440, height: 900 } } });
const p = await ctx.newPage(), wait = ms => p.waitForTimeout(ms);
const errors = []; p.on("pageerror", e => errors.push(e.message));
const glide = async (y, ms = 900) => { await p.evaluate(([y, ms]) => new Promise(r => { const s = scrollY, t0 = performance.now(); const f = t => { const k = Math.min(1, (t - t0) / ms), e = k < 0.5 ? 2 * k * k : 1 - (-2 * k + 2) ** 2 / 2; scrollTo(0, s + (y - s) * e); k < 1 ? requestAnimationFrame(f) : r(); }; requestAnimationFrame(f); }), [y, ms]); };
const to = async (sel, off = 70) => { const y = await p.evaluate(([s, o]) => document.querySelector(s).getBoundingClientRect().top + scrollY - o, [sel, off]); await glide(y); };

await p.goto(BASE + "centurion.html", { waitUntil: "networkidle" }); await wait(2000);
await to("#ua-stage", 60); await wait(2500);
await p.click("#ua-grad"); await wait(2500);
await to("#ua-back", 80); await wait(1200);
await p.click("#ua-step"); await wait(3000);                                       // a step that is put back
await p.check("#ua-live"); await wait(800); await p.selectOption("#ua-on", "text"); await p.selectOption("#ua-eta", "0.1"); await wait(800);
for (let k = 0; k < 5; k++) { await p.click("#ua-step"); await wait(2600); }
await to("#ua-live-box", 80); await wait(3500);
await to("#ua-stage", 60); await wait(1500); await p.click("#ua-bplay"); await wait(6500);
await glide(0); await wait(2500);                                                   // the chip
await to("#small", 60); await wait(1500); await p.click("#lv-go").catch(() => {}); await wait(5000);
await to("#ua-back", 80); await wait(800); await p.click("#ua-undo"); await wait(2500); await p.click("#ua-revert"); await wait(3000);
console.log(errors.length ? errors.join("\n") : "no page errors");
await ctx.close(); await browser.close();
