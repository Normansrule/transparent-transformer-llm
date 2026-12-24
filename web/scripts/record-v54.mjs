// A short screen recording for the v54 gate: the MLP block's 256 neurons firing row by row as the lesson model writes
// its answer (stage D7), then the Scale lesson (grow the model, RoPE's turning pairs, the model designer).
// Serve docs/ first (port 8001).  Run:  node web/scripts/record-v54.mjs out-dir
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
const go = async page => { await p.goto(BASE + page, { waitUntil: "networkidle" }); await wait(900); };
const slide = async (sel, v) => p.$eval(sel, (el, v) => { el.value = v; el.dispatchEvent(new Event("input", { bubbles: true })); }, v);

// stage D7: the neurons firing
await go("mlp.html"); await to("#fire-play", 200); await wait(700); await p.click("#fire-play"); await wait(8800);
// Track E: scale
await go("scale.html"); await wait(1200); await to("#picture"); await wait(600); await p.click("#sc-play"); await wait(7200);
await to("#rp-play", 200); await wait(500); await p.click("#rp-play"); await wait(9500);
await to("#try"); await wait(1000);
for (const k of ["llama-3.2-1b", "smollm2-1.7b", "smollm2-360m"]) { await p.click(`#sz-pre [data-k="${k}"]`); await wait(1500); }
await slide("#sz-kv_heads", "15"); await wait(1800); await slide("#sz-layers", "64"); await wait(2200);
await ctx.close(); await browser.close();
console.log(errors.length ? "ERRORS " + errors.join("; ") : "recorded, no page errors");
