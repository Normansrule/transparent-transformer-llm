// A screen recording for the v82 gate: the backward pass in "Every unit" on the Centurion page. The starter network
// shows its slopes for one flower, plays them backward and takes one step; then the 100-layer twin switches to its
// backward pass, plays the slope flowing from the output down to the input, opens a few units and takes one step.
// Serve docs/ first (port 8001).  Run:  node web/scripts/record-v82.mjs out-dir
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
const box = async sel => p.evaluate(s => { const r = document.querySelector(s).getBoundingClientRect(); return { x: r.left, y: r.top, w: r.width, h: r.height }; }, sel);

await p.goto(BASE + "centurion.html", { waitUntil: "networkidle" }); await wait(2000);
await to(".un-top", 90); await wait(5500);                                        // the starter flows forward
await to("#un-grad", 420); await wait(600); await p.click("#un-grad"); await wait(1200);
await to(".un-top", 90); await wait(1500);
await p.click('.un-n[data-k="z3.1"]'); await wait(2500); await p.click('.un-n[data-k="z2.2"]'); await wait(2500); await p.click('.un-n[data-k="o1.0"]'); await wait(2500);
await p.click("#un-bplay"); await wait(6000);
await to("#un-grad", 420); await p.click("#un-step"); await wait(2000); await p.click("#un-step"); await wait(2000);
await p.selectOption("#un-target", "2"); await wait(2500);
await to("#ua-stage", 60); await wait(2000);                                       // the 100-layer twin
await p.click("#ua-grad"); await wait(2500);
await p.click("#ua-bplay"); await wait(8000);
await p.click("#ua-fly"); await wait(16000);
await to("#ua-back", 120); await wait(1500);
await p.click("#ua-step"); await wait(3000);
await to("#ua-gchart", 260); await wait(3500);
await to("#ua-stage", 60); await wait(800);
const s = await box("#ua-map");
for (let i = 0; i < 6; i++) { await p.mouse.move(s.x + s.w * 0.5, s.y + s.h * 0.5); await p.mouse.wheel(0, -200); await wait(150); }
await wait(2500);
console.log(errors.length ? errors.join("\n") : "no page errors");
await ctx.close(); await browser.close();
