// A screen recording for the v81 gate: "Every unit" on the Centurion page (the starter network flowing, training and
// answering, then the 100-layer twin zoomed from the whole model down to single units), expectimax in "Look ahead",
// and the wide arena. Serve docs/ first (port 8001).  Run:  node web/scripts/record-v81.mjs out-dir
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

await p.goto(BASE + "centurion.html", { waitUntil: "networkidle" }); await wait(2500);
await to("#units", 40); await wait(1500);
await to(".un-top", 90); await wait(6500);                                        // the starter flows in
for (const k of ["z1.0", "a2.3", "o3.1"]) { await p.click(`.un-n[data-k="${k}"]`); await wait(1800); }
await to("#un-map", 200); await wait(800);
const m = await box("#un-map");                                                    // drag the flower across the species
await p.mouse.move(m.x + m.w * 0.2, m.y + m.h * 0.8); await p.mouse.down();
for (let i = 0; i <= 30; i++) { await p.mouse.move(m.x + m.w * (0.2 + 0.6 * i / 30), m.y + m.h * (0.8 - 0.6 * i / 30)); await wait(60); }
await p.mouse.up(); await wait(1200);
await p.click("#un-reset"); await wait(1200); await p.click("#un-train"); await wait(5500);
await to(".un-top", 90); await wait(2500);
await to("#ua-stage", 60); await wait(2500);                                       // the 100-layer twin
await p.click("#ua-fit"); await wait(2500);
const s = await box("#ua-map");
for (let i = 0; i < 14; i++) { await p.mouse.move(s.x + s.w * 0.3, s.y + s.h * 0.2); await p.mouse.wheel(0, -260); await wait(120); }
await wait(1200);
await p.click("#ua-fly"); await wait(16000);
await p.click("#ua-all"); await wait(2500); await p.click("#ua-all"); await wait(600);
await p.mouse.move(s.x + s.w * 0.5, s.y + s.h * 0.5); await p.mouse.down(); await p.mouse.move(s.x + s.w * 0.2, s.y + s.h * 0.45, { steps: 25 }); await p.mouse.up(); await wait(1500);
await p.click("#ua-pass"); await wait(2000);
await to("#look", 40); await wait(1500); await to(".lk-stage", 80);
await p.click('[data-alg="expectimax"]'); await p.fill("#lk-speed", "6"); await p.click("#lk-play"); await wait(9000); await p.click("#lk-end"); await wait(3000);
await to("#lk-race", 140); await wait(2500);
await to("#arena", 40); await wait(1500);
if (await p.$("#ar-wide")) { await to("#ar-wide", 200); await wait(3500); }
console.log(errors.length ? errors.join("\n") : "no page errors");
await ctx.close(); await browser.close();
