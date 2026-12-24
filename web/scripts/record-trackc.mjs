// A short screen recording of Track C's new lessons for the phase gate: digits (docs/learn/digits.html): test digits
// through every layer, a digit drawn by hand, neurons switched off; backpropagation by hand (bp-hand.html): the four
// phases and training; optimizers (optimizers.html): the recorded curves for both networks and 20 starts re-trained.
// Serve docs/ first (port 8001).  Run:  node web/scripts/record-trackc.mjs out-dir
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

// digits
await go("digits.html"); await wait(2500);
await to("#picture"); await wait(1200);
for (const k of [3, 7, 12]) { await p.click(`#strip [data-d="${k}"]`); await wait(1600); }
await p.click('#mlp [data-n="4"]'); await wait(2200);
await to("#try"); await wait(1000);
const box = await (await p.$("#pad")).boundingBox(), P = (x, y) => [box.x + box.width * x, box.y + box.height * y];
await p.mouse.move(...P(0.3, 0.25)); await p.mouse.down();
for (const [x, y] of [[0.7, 0.25], [0.6, 0.45], [0.5, 0.65], [0.45, 0.8]]) { await p.mouse.move(...P(x, y), { steps: 12 }); }
await p.mouse.up(); await wait(2500);
for (const j of [0, 3, 5]) { await p.click(`#knock [data-l="0"][data-j="${j}"]`); await wait(1300); }
await p.click("#on-all"); await wait(1200);
// backpropagation by hand
await go("bp-hand.html"); await wait(1800);
await to("#picture"); await wait(1200);
for (const ph of ["err", "back", "upd"]) { await p.click(`[data-ph="${ph}"]`); await wait(2600); }
await to("#by-hand"); await wait(3500);
await to("#try"); await wait(800);
await p.click("#st1"); await wait(900); await p.click("#st10"); await wait(1200); await p.click("#st100"); await wait(2500);
// optimizers
await go("optimizers.html"); await wait(2500);
await to("#picture"); await wait(3000);
await p.click('[data-task="xor"]'); await wait(3000); await p.click('[data-task="add2"]'); await wait(1200);
await to("#by-hand"); await wait(3500);
await to("#try"); await wait(800);
await p.click("#t-run"); await p.waitForFunction(() => !document.querySelector("#t-run").disabled, null, { timeout: 60000 }); await wait(1500);
await p.selectOption("#t-opt", "gd"); await p.selectOption("#t-lr", "0.5"); await p.click("#t-run");
await p.waitForFunction(() => !document.querySelector("#t-run").disabled, null, { timeout: 60000 }); await wait(3000);
await ctx.close(); await browser.close();
console.log(errors.length ? "ERRORS " + errors.join("; ") : "recorded, no page errors");
