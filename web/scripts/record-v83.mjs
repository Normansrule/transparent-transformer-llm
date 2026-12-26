// A screen recording for the v83 gate: build your own starter network on the Centurion page. Change the hidden layers'
// sizes and activations and watch it retrain, open a ReLU unit and its backward pass, then race the four activations.
// Serve docs/ first (port 8001).  Run:  node web/scripts/record-v83.mjs out-dir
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
const trained = () => p.waitForFunction(() => /Step 3,000/.test(document.getElementById("un-status").textContent), null, { timeout: 60000 });

await p.goto(BASE + "centurion.html", { waitUntil: "networkidle" }); await wait(2000);
await to(".un-build", 80); await wait(3000);
await p.selectOption("#un-a0", "tanh"); await trained(); await wait(2500);
await p.selectOption("#un-n0", "7"); await trained(); await wait(2500);
await p.selectOption("#un-a1", "relu"); await trained(); await wait(2500);
await p.click("#un-add"); await wait(500); await p.selectOption("#un-a2", "leaky"); await trained(); await wait(2500);
await to(".un-top", 90); await wait(1500);
await p.click('.un-n[data-k="a2.0"]'); await wait(3000);
await to("#un-grad", 420); await p.click("#un-grad"); await wait(800); await to(".un-top", 90);
await p.click('.un-n[data-k="z2.1"]'); await wait(3500);
await p.click("#un-bplay"); await wait(6500);
await to("#un-race", 300); await wait(1500);
await p.click("#un-race"); await p.waitForFunction(() => !document.getElementById("un-race").disabled, null, { timeout: 90000 }); await wait(4000);
await to(".un-build", 80); await p.click("#un-def"); await trained(); await wait(2500);
console.log(errors.length ? errors.join("\n") : "no page errors");
await ctx.close(); await browser.close();
