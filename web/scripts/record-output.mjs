// A short screen recording of Track D's final stage for the phase gate: the harness lesson (docs/learn/output.html),
// its six parts switched off one by one, a turn opened, a question of your own, and the ablation table rechecked.
// Serve docs/ first (port 8001).  Run:  node web/scripts/record-d.mjs out-dir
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

await go("output.html"); await wait(2500); await to("#picture"); await wait(1500);
for (const k of [0, 2, 3]) { await p.click(`#chat .turn[data-t="${k}"]`); await wait(1500); }
for (const part of ["context", "memory", "compact", "subagents"]) {
  await p.uncheck(`[data-part="${part}"]`); await wait(3800);
  await p.click(`#chat .turn[data-t="${part === "context" ? 0 : part === "subagents" ? 3 : 1}"]`); await wait(1700);
  await p.check(`[data-part="${part}"]`); await wait(2600);
}
await to("#ask"); await p.fill("#ask-in", "What about Cairo?"); await p.click('#ask button[type="submit"]'); await wait(1600);
await p.fill("#ask-in", "And in Celsius?"); await p.click('#ask button[type="submit"]'); await wait(1800);
await to("#by-hand"); await wait(2500); await glide(await p.evaluate(() => scrollY + 380)); await wait(2000);
await to("#try"); await wait(800); await p.click("#rerun"); await wait(12000);
await ctx.close(); await browser.close();
console.log(errors.length ? "ERRORS " + errors.join("; ") : "recorded, no page errors");
