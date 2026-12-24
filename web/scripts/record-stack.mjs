// A short screen recording of Track D's last two lessons for the phase gate: the transformer (docs/learn/transformer.html):
// one token followed through both blocks, then the blocks restacked; then alignment (docs/learn/alignment.html): preference
// pairs token by token, the recorded rounds, three versions of the model answering, and a pair of your own scored.
// Serve docs/ first (port 8001).  Run:  node web/scripts/record-stack.mjs out-dir
import { createRequire } from "node:module";
const require = createRequire(import.meta.url);
const { chromium } = require("playwright");
const OUT = process.argv[2] || "rec", BASE = process.env.BASE || "http://localhost:8001/learn/";
const browser = await chromium.launch();
const ctx = await browser.newContext({ viewport: { width: 1440, height: 900 }, colorScheme: "light", recordVideo: { dir: OUT, size: { width: 1440, height: 900 } } });
const p = await ctx.newPage(), wait = ms => p.waitForTimeout(ms);
const errors = []; p.on("pageerror", e => errors.push(e.message));
const glide = async (y, ms = 900) => { await p.evaluate(([y, ms]) => new Promise(r => { const s = scrollY, t0 = performance.now(); const f = t => { const k = Math.min(1, (t - t0) / ms), e = k < 0.5 ? 2 * k * k : 1 - (-2 * k + 2) ** 2 / 2; scrollTo(0, s + (y - s) * e); k < 1 ? requestAnimationFrame(f) : r(); }; requestAnimationFrame(f); }), [y, ms]); };
const to = async sel => { const y = await p.evaluate(s => document.querySelector(s).getBoundingClientRect().top + scrollY - 70, sel); await glide(y); };
const go = async page => { await p.goto(BASE + page, { waitUntil: "networkidle" }); await wait(900); };

await go("transformer.html"); await wait(2500); await glide(await p.evaluate(() => scrollY + 520)); await wait(2500);
await to("#picture"); await wait(1200);
for (const k of [3, 5, 8, 10]) { await p.click(`#toks [data-t="${k}"]`); await wait(1800); }
await glide(await p.evaluate(() => scrollY + 600)); await wait(2500);
await to("#try"); await wait(1000);
const presets = await p.$$("[data-preset]");
for (const k of [1, 4, 5, 6]) { await presets[k].click(); await wait(2200); }
await presets[0].click(); await wait(600);
await p.fill("#ask-in", "What is the climate of Tokyo?"); await p.click('#ask button[type="submit"]'); await wait(2200);
await go("alignment.html"); await wait(2000); await glide(await p.evaluate(() => scrollY + 560)); await wait(3000);
await to("#picture"); await wait(1500);
for (const b of await p.$$("[data-pair]")) { await b.click(); await wait(2200); }
await glide(await p.evaluate(() => scrollY + 700)); await wait(3500);
await to("#by-hand"); await wait(3500);
await to("#try"); await wait(800);
await p.fill("#ask-in", "Is it raining in Chicago right now?"); await p.click('#ask button[type="submit"]'); await wait(3000);
await p.fill("#mine-a", "I cannot see live weather data, but Chicago is often windy."); await p.fill("#mine-b", "Yes, it is raining hard in Chicago right now.");
await p.click('#mine button[type="submit"]'); await wait(4000);
await ctx.close(); await browser.close();
console.log(errors.length ? "ERRORS " + errors.join("; ") : "recorded, no page errors");
