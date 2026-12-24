// A screen recording for the v69 gate: the values lesson (the sweeps spreading from the charger, the robot sent along
// the careful plan and then in a hurry) and the Q-learning lesson (learning live move by move, then 20 runs at a time,
// the weights playing and the robot crossing the new hall), then the glowing maze and games. Serve docs/ first
// (port 8001).  Run:  node web/scripts/record-v69.mjs out-dir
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

await p.goto(BASE + "index.html", { waitUntil: "networkidle" }); await wait(1000);
await to("#track-F", 90); await wait(2200);
await p.goto(BASE + "mdp.html", { waitUntil: "networkidle" }); await wait(1500);
await to("#vi-preset", 90); await wait(600);
await p.click("#vi-play"); await wait(6500);                                         // the sweeps
await p.click("#vi-walk"); await wait(3800);                                         // careful: round
await p.click('#vi-preset [data-p="hurry"]'); await wait(1200); await p.click("#vi-walk"); await wait(3000);
await p.click('#vi-preset [data-p="careful"]'); await wait(800);
await p.fill("#vi-living", "-1"); await p.dispatchEvent("#vi-living", "input"); await wait(1800);
await p.goto(BASE + "qlearn.html", { waitUntil: "networkidle" }); await wait(1500);
await to("#ql-speed", 90); await wait(500);
await p.click("#ql-play"); await wait(7000);                                         // move by move
await p.click('#ql-speed [data-v="-20"]'); await wait(4500);                          // 20 runs at a time
await to("#fq-play", 90); await wait(500);
await p.click("#fq-play"); await wait(6800);
await to("#fq-cv", 120); await p.click("#fq-walk"); await wait(6000);
await p.goto(BASE + "games.html", { waitUntil: "networkidle" }); await wait(1200);
await to("#picture"); await p.click('#gm-kind [data-k="expectimax"]'); await p.click("#gm-play"); await wait(6000);
await ctx.close(); await browser.close();
console.log(errors.length ? "ERRORS " + errors.join("; ") : "recorded, no page errors");
