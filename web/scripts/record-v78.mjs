// A screen recording for the v78 gate: routing and evaluation. The system walk (a packet through the base model,
// the router's four heads, the chosen model, checker and cost), another request, the pass matrix and one cell, the
// scoreboard and quality-cost curve with the price slider, the math tabs and section-by-section steps, then routing
// a request of your own live and retraining the router.
// Serve docs/ first (port 8001).  Run:  node web/scripts/record-v78.mjs out-dir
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
const next = async (sel, ms) => { await p.click(sel + " .wk-next"); await wait(ms); };

await p.goto(BASE + "routing.html", { waitUntil: "networkidle" }); await wait(1800);
await to("#rt-pick", 30); await wait(1200);
for (let i = 0; i < 10; i++) await next("#rt-swalk", i === 4 || i === 7 ? 2600 : 1800);
const other = await p.evaluate(() => { const o = [...document.querySelectorAll("#rt-pick option")].find(x => /Convert 1/.test(x.textContent)); return o ? o.value : null; });
if (other) { await p.selectOption("#rt-pick", other); await wait(2200); }
await to("#rt-mx", 90); await wait(1200);
await p.click('.rt-c[data-k="live"][data-q="tools"]'); await wait(2200);
await p.click('[data-sp="shift"]'); await wait(1800);
await to("#rt-map", 60); await wait(2000);
await to("#rt-board", 60); await wait(1500);
await p.click('[data-sb="shift"]'); await wait(1800);
await to("#rt-mu", 60); await wait(800);
for (const v of [4, 8, 11, 14]) { await p.fill("#rt-mu", String(v)); await p.dispatchEvent("#rt-mu", "input"); await wait(1300); }
await to("#rt-cal", 60); await wait(2000);
await to("#rt-tabs", 40); await wait(1500);
for (const t of ["rt-p-route", "rt-p-learn", "rt-p-eval"]) { await p.click(`#rt-tabs [aria-controls="${t}"]`); await wait(1900); }
await to("#rt-hwalk", 30); await wait(900);
await p.click('.rt-jump[data-group="Learn"]'); await wait(1800);
for (let i = 0; i < 4; i++) await next("#rt-hwalk", 1800);
await to("#rt-q", 60); await wait(700);
await p.click("#rt-all4"); await wait(6000);
await to("#rt-lam", 60); await p.fill("#rt-lam", "6"); await p.dispatchEvent("#rt-lam", "input"); await wait(500);
await p.click("#rt-train"); await wait(4500);
console.log(errors.length ? errors.join("\n") : "no page errors");
await ctx.close(); await browser.close();
