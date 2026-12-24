// A screen recording for the v68 gate: Track F on the course map, the maze lesson (A* and breadth-first search playing,
// then a wall drawn in the editable maze) and the games lesson (minimax against a chasing drone, expectimax winning,
// the states visited and live games). Serve docs/ first (port 8001).  Run:  node web/scripts/record-v68.mjs out-dir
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

await p.goto(BASE + "index.html", { waitUntil: "networkidle" }); await wait(1200);
await to("#track-F", 90); await wait(2500);
await p.goto(BASE + "maze.html", { waitUntil: "networkidle" }); await wait(2000);
await to("#picture"); await wait(600);
await p.click("#mz-play"); await wait(11000);                                    // A*
await p.click('#mz-kind [data-k="bfs"]'); await wait(600); await p.click("#mz-play"); await wait(12500);
await to("#try"); await wait(800);
const box = await p.evaluate(() => { const b = document.querySelector("#ty-cv").getBoundingClientRect(); return [b.left, b.top, b.width / 21]; });
for (const c of [11, 11]) { await p.mouse.click(box[0] + (c + 0.5) * box[2], box[1] + 5.5 * box[2]); await wait(700); }   // floor -> mud -> wall
await wait(2500);
await p.goto(BASE + "games.html", { waitUntil: "networkidle" }); await wait(2000);
await to("#picture"); await wait(600);
await p.click("#gm-play"); await wait(9000);                                    // minimax against the chaser
await p.click('#gm-kind [data-k="expectimax"]'); await wait(600); await p.click("#gm-play"); await wait(11000);
await to("#gm-visits", 120); await wait(3500);
await to("#try"); await wait(800); await p.click("#ty-run"); await wait(4500);
await ctx.close(); await browser.close();
console.log(errors.length ? "ERRORS " + errors.join("; ") : "recorded, no page errors");
