// A short screen recording for the v57 gate: the tokenization stage replaying the merges that change the sentence (D2),
// then the Frontier designs lesson (speculative decoding round by round, experts, long context). Serve docs/ first (port 8001).  Run:  node web/scripts/record-v57.mjs out-dir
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

// stage D2: the merges
await go("tokens.html"); await to("#k-play", 260); await wait(700); await p.click("#k-play"); await wait(11000);
// Track E: frontier designs
await go("frontier.html"); await wait(1200); await to("#picture"); await wait(600); await p.click("#sp-play"); await wait(5600);
await p.click('#sp-k [data-k="1"]'); await wait(1600); await p.click('#sp-k [data-k="6"]'); await wait(1600);
await to("#fr-experts", 160); await wait(3000);
await to("#by-hand"); await wait(2500);
await to("#try"); await wait(2200);
await p.click('#fr-pick [data-v="long"]'); await wait(3500);
await ctx.close(); await browser.close();
console.log(errors.length ? "ERRORS " + errors.join("; ") : "recorded, no page errors");
