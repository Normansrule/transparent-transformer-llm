// A short screen recording of Track D's two training lessons for the phase gate: backpropagation (docs/learn/backprop.html):
// gradient picture, both targets, teaching the model a new answer step by step; then pretraining (docs/learn/pretrain.html):
// scrubbing the recorded run, the next-token game for the base and untrained models, and a fresh model trained in the browser.
// Serve docs/ first (port 8001).  Run:  node web/scripts/record-train.mjs out-dir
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
const slide = async (sel, values, ms) => { const el = await p.$(sel); for (const v of values) { await el.evaluate((e, v) => { e.value = v; e.dispatchEvent(new Event("input")); }, v); await wait(ms); } };

await go("backprop.html"); await wait(2500); await to("#picture"); await wait(2500);
await p.click('[data-tg="own"]'); await wait(2500); await p.click('[data-tg="new"]'); await wait(2000);
await glide(await p.evaluate(() => scrollY + 500)); await wait(2500);
await to("#by-hand"); await wait(3500);
await to("#try"); await wait(1200);
for (let i = 0; i < 5; i++) { await p.click("#step1"); await wait(1400); }
await wait(2000); await p.click("#undo"); await wait(800);
await p.fill("#teach-in", "It is foggy and cool in Los Angeles today."); await p.click('#teach button[type="submit"]'); await wait(1000);
await p.click("#step5"); await wait(3500);
await go("pretrain.html"); await wait(2000); await glide(await p.evaluate(() => scrollY + 520)); await wait(2500);
await to("#picture"); await wait(1000);
await slide("#scrub", [0, 20, 60, 100, 200, 300, 600, 1000, 1499], 900);
await p.click('[data-m="fresh"]'); await wait(2500); await p.click('[data-m="base"]'); await wait(2500);
await to("#try"); await wait(800); await p.click("#go"); await wait(26000); await p.click("#stop"); await wait(2000);
await ctx.close(); await browser.close();
console.log(errors.length ? "ERRORS " + errors.join("; ") : "recorded, no page errors");
