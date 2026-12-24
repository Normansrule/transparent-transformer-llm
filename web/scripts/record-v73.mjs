// A screen recording for the v73 gate: the motion layer (anime.js). The network walker forward (weights drawing
// themselves, neurons popping, the tanh curve bending), backward (lines drawing right to left), the gradient descent
// curve; the small language model (heat maps sweeping in, decoding); the journey's gantry ride; the course map rings.
// Serve docs/ first (port 8001).  Run:  node web/scripts/record-v73.mjs out-dir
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

await p.goto(BASE + "index.html", { waitUntil: "networkidle" }); await wait(1600);
await glide(900, 1800); await wait(800);
await p.goto(BASE + "net-steps.html", { waitUntil: "networkidle" }); await wait(900);
await to("#ns-walk", 20); await wait(1200);
for (const ms of [2200, 2600, 2200, 2600, 2200, 2200]) await next("#ns-walk", ms);                // forward
await next("#ns-walk", 2000);                                                                     // loss
for (let i = 0; i < 3; i++) await next("#ns-walk", 2600);                                        // backward
await next("#ns-walk", 2200); await next("#ns-walk", 3200);                                       // one step, GD curve
await p.goto(BASE + "lm-steps.html", { waitUntil: "networkidle" }); await wait(900);
await to("#lm-strip", 30); await wait(800);
for (let i = 0; i < 4; i++) await next("#lm-walk", 2000);
await p.selectOption("#lm-walk select", "20"); await wait(2400);
await p.selectOption("#lm-walk select", "31"); await wait(1200);
await to("#lm-dec", 120); await p.click("#lm-dec"); await wait(8500);
await to(".bridge", 300); await wait(1600);
await p.goto(BASE + "journey.html", { waitUntil: "networkidle" }); await wait(1500);
await to(".jr-rig", 20); await wait(500);
await p.click("#jr-next"); await wait(3800);
await p.click("#jr-next"); await wait(3600);
await p.click('#jr-rail button[data-go="6"]'); await wait(5500);
await p.click('#jr-rail button[data-go="3"]'); await wait(4500);
console.log(errors.length ? errors.join("\n") : "no page errors");
await ctx.close(); await browser.close();
