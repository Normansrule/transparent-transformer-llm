// A screen recording for the v85 gate: GELU and SiLU in the starter (and He starting weights), the six-way activation
// race, then 20 Adam steps of live training on the 100-layer twin, undone at the end.
// Serve docs/ first (port 8001).  Run:  node web/scripts/record-v85.mjs out-dir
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
const trained = () => p.waitForFunction(() => /Step 3,000/.test(document.getElementById("un-status").textContent), null, { timeout: 60000 });

await p.goto(BASE + "centurion.html", { waitUntil: "networkidle" }); await wait(2000);
await to(".un-build", 80); await wait(2500);
await p.selectOption("#un-a0", "gelu"); await trained(); await wait(2000);
await p.selectOption("#un-a1", "silu"); await trained(); await wait(2000);
await p.selectOption("#un-init", "he"); await trained(); await wait(2000);
await to(".un-top", 90); await p.click('.un-n[data-k="a1.0"]'); await wait(3000);
await to("#un-race", 300); await wait(1500);
await p.click("#un-race"); await p.waitForFunction(() => !document.getElementById("un-race").disabled, null, { timeout: 120000 }); await wait(4000);
await to("#ua-stage", 60); await wait(2500); await p.click("#ua-grad"); await wait(2000);
await to("#ua-back", 80); await wait(800);
await p.selectOption("#ua-on", "text"); await p.selectOption("#ua-opt", "adam"); await wait(800);
await p.click("#ua-20"); await p.waitForFunction(() => !document.getElementById("ua-20").disabled, null, { timeout: 120000 }); await wait(3000);
await to("#ua-live-box", 80); await wait(4000);
await to("#small", 60); await wait(1500); await p.click("#lv-go").catch(() => {}); await wait(5000);
await to("#ua-back", 80); await wait(800); await p.click("#ua-revert"); await wait(3000);
console.log(errors.length ? errors.join("\n") : "no page errors");
await ctx.close(); await browser.close();
