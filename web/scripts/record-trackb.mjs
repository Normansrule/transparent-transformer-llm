// A short screen recording of Track B's lessons for the phase gate: linear regression (a line fitted by hand), the
// perceptron rule (OR and the iris petals, mistake by mistake), gradient descent (the bowl, raw and centred, and the
// learning rate pushed until it blows up) and overfitting (degrees 0 to 9, then more flowers).
// Serve docs/ first (port 8001).  Run:  node web/scripts/record-trackb.mjs out-dir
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
const slide = async (sel, values, ms = 120) => { for (const v of values) { await p.$eval(sel, (el, v) => { el.value = v; el.dispatchEvent(new Event("input", { bubbles: true })); }, String(v)); await wait(ms); } };

// linear regression
await go("linreg.html"); await wait(2200);
await to("#picture"); await wait(3000);
await to("#try"); await wait(800);
await slide("#s-w", [0.3, 0.33, 0.36, 0.39, 0.41]); await slide("#s-b", [-0.1, -0.2, -0.3, -0.35]); await wait(1500);
await p.click("#snap"); await wait(1800);
// perceptron rule
await go("perceptron-rule.html"); await wait(1800);
await to("#picture"); await wait(1000);
for (let i = 0; i < 5; i++) { await p.click("#pr-next"); await wait(1200); }
await p.click('[data-ds="iris"]'); await wait(800);
for (let i = 0; i < 4; i++) { await p.click("#pr-next"); await wait(1200); }
await p.click('[data-ds="xor"]'); await wait(600); await p.click("#pr-end"); await wait(2200);
await to("#by-hand"); await wait(3000);
// gradient descent
await go("descent.html"); await wait(1800);
await to("#picture"); await wait(2800); await p.click('[data-in="centred"]'); await wait(2800);
await to("#try"); await wait(800);
await slide("#s-lr", [-2.6, -2.2, -1.8, -1.5, -1.35, -1.3, -1.27, -1.25], 500); await wait(2000);
// overfitting
await go("overfit.html"); await wait(1800);
await to("#picture"); await wait(1000);
for (const d of [0, 1, 2, 3, 5, 7, 9]) { await p.click(`[data-deg="${d}"]`); await wait(1100); }
await to("#try"); await wait(800);
await slide("#s-n", [15, 20, 30, 45, 60, 80, 100], 600); await wait(2500);
await ctx.close(); await browser.close();
console.log(errors.length ? "ERRORS " + errors.join("; ") : "recorded, no page errors");
