// A short screen recording for the v53 gate: the four heads' maps growing as the lesson model writes its answer
// (stage D6), the recall race replayed and new lists answered by the five trained models (Track E), and Finish my
// sentence stopping at the end of the sentence. Without the real model's server, Finish my sentence uses the lesson
// model and says so. Serve docs/ first (port 8001).  Run:  node web/scripts/record-v53.mjs out-dir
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

// stage D6: the heads' maps growing
await go("heads.html"); await to("#grow-play", 260); await wait(700); await p.click("#grow-play"); await wait(9500);
await p.click('[data-l="1"]'); await to("#grow-play", 260); await wait(500); await p.click("#grow-play"); await wait(9500);
// Track E: recall
await go("recall.html"); await wait(1500); await to("#picture"); await wait(600); await p.click("#rc-play"); await wait(7500);
await p.click('#rc-pairs [data-p="8"]'); await wait(1800); await p.click('#rc-pairs [data-p="48"]'); await wait(1200);
await to("#try"); await wait(1200);
await p.$eval("#rc-n", el => { el.value = "8"; el.dispatchEvent(new Event("input", { bubbles: true })); }); await wait(2200);
await p.$eval("#rc-n", el => { el.value = "48"; el.dispatchEvent(new Event("input", { bubbles: true })); }); await wait(3000);
// Finish my sentence, stopping at the end of the sentence
await go("complete.html"); await to("#try"); await wait(1200);
await p.fill("#cm-in", "The weather in Los Angeles is"); await p.click("#cm-go"); await wait(3000);
await p.setChecked("#cm-end", false); await p.click("#cm-go"); await wait(4500);
await ctx.close(); await browser.close();
console.log(errors.length ? "ERRORS " + errors.join("; ") : "recorded, no page errors");
