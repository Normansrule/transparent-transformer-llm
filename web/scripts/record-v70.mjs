// A screen recording for the v70 gate: the tracking lesson (the hunt with the exact belief, then the particle cloud,
// then playing the drone) and the step into machine learning (the robot learning its words, the smallest language
// model writing). Serve docs/ first (port 8001).  Run:  node web/scripts/record-v70.mjs out-dir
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
await p.goto(BASE + "track.html", { waitUntil: "networkidle" }); await wait(1500);
await to("#tk-mode", 90); await wait(600);
await p.click("#tk-play"); await wait(9000);                                          // the exact belief closes in
await p.click("#tk-play"); await p.click('#tk-mode [data-v="particles"]'); await p.click("#tk-new"); await wait(400);
await p.click("#tk-play"); await wait(9000);                                          // the cloud: move, weigh, draw
await p.click("#tk-play");
await to("#ty-cv", 160); await p.focus("#ty-cv");
for (const k of ["ArrowLeft", "ArrowLeft", "ArrowUp", "ArrowUp", "ArrowLeft", "ArrowLeft", " ", "ArrowDown", "ArrowDown", "ArrowRight"]) { await p.keyboard.press(k); await wait(600); }
await wait(1200);
await p.goto(BASE + "ml.html", { waitUntil: "networkidle" }); await wait(1500);
await to("#ml-kind", 90); await wait(500);
await p.click("#ml-play"); await wait(13500);                                         // command by command, then pass by pass
await to("#nw-first", 120); await wait(400);
await p.click('#nw-first [data-v="go"]'); await p.click("#nw-sample"); await wait(4200);
await p.click('#nw-first [data-v="where"]'); await p.click("#nw-write"); await wait(3000);
await to("#ty-in", 200); await p.fill("#ty-in", ""); await p.type("#ty-in", "careful the pit is close", { delay: 90 }); await wait(1800);
await ctx.close(); await browser.close();
console.log(errors.length ? "ERRORS " + errors.join("; ") : "recorded, no page errors");
