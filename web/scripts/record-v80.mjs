// A screen recording for the v80 gate: the Centurion page's colours and motion on the way down, then "Look ahead":
// alpha-beta replayed on the model's game tree, minimax for comparison, a new tree grown in the page, the move orders,
// and the pruning lab. Serve docs/ first (port 8001).  Run:  node web/scripts/record-v80.mjs out-dir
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

await p.goto(BASE + "centurion.html", { waitUntil: "networkidle" }); await wait(3000);
for (const s of ["#overview", "#map", "#small", "#arena", "#distill"]) { await to(s, 40); await wait(1500); }   // section hues, headings and charts arriving
await to("#look", 40); await wait(2500);
await to("#lk-play", 140); await wait(800);
await p.fill("#lk-speed", "4"); await p.click("#lk-play"); await wait(16000);
await p.click("#lk-end"); await wait(2500);
await to(".lk-stage", 80); await wait(3000);
await p.click('[data-alg="minimax"]'); await wait(600); await p.click("#lk-end"); await wait(2500);
await p.click('[data-alg="alphabeta"]'); await p.selectOption("#lk-order", "worst"); await wait(500); await p.click("#lk-end"); await wait(2500);
await p.selectOption("#lk-order", "perfect"); await wait(500); await p.click("#lk-end"); await wait(2500);
await p.selectOption("#lk-order", "guess"); await to("#lk-race", 140); await wait(3000);
await to("#lk-prompt", 200); await p.fill("#lk-prompt", "Rain in London"); await p.press("#lk-prompt", "Enter"); await p.selectOption("#lk-b", "4"); await wait(4000);
await to(".lk-stage", 80); await p.fill("#lk-speed", "7"); await p.click("#lk-play"); await wait(12000); await p.click("#lk-end"); await wait(2500);
await to("#lk-prune", 120); await wait(2500);
await p.fill("#lk-frac", "0.5"); await p.dispatchEvent("#lk-frac", "input"); await p.click("#lk-cut"); await wait(5000);
await p.selectOption("#lk-how", "random"); await p.fill("#lk-frac", "0.2"); await p.dispatchEvent("#lk-frac", "input"); await p.click("#lk-cut"); await wait(5000);
for (const s of ["#inside", "#learn", "#scale"]) { await to(s, 40); await wait(1500); }
console.log(errors.length ? errors.join("\n") : "no page errors");
await ctx.close(); await browser.close();
