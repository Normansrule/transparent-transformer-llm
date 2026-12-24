// A short screen recording for the v55 gate: the residual stage's stream read after every addition as the lesson model
// writes its answer (stage D8), then the Look inside lesson (causal tracing patch by patch, neurons and features, your
// own patch). Serve docs/ first (port 8001).  Run:  node web/scripts/record-v55.mjs out-dir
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

// stage D8: the stream as the answer is written
await go("residual.html"); await to("#rise-play", 160); await wait(700); await p.click("#rise-play"); await wait(11800);
// Track E: look inside
await go("inside.html"); await wait(1200); await to("#picture"); await wait(600); await p.click("#tr-play"); await wait(4200);
await p.click('#tr-view [data-v="attn"]'); await wait(800); await p.click("#tr-play"); await wait(3000);
await to("#sae-toks", 200); await wait(800);
for (const t of ["8", "9", "3"]) { await p.click(`#sae-toks [data-t="${t}"]`); await wait(1500); }
await to("#try"); await wait(900);
for (const v of ["attn.0", "mlp.1", "resid.0"]) { await p.selectOption("#pt-kind", v); await wait(1600); }
await p.selectOption("#pt-pos", "4"); await wait(1800);
await to("#ft-toks", 260); await wait(2200);
await ctx.close(); await browser.close();
console.log(errors.length ? "ERRORS " + errors.join("; ") : "recorded, no page errors");
