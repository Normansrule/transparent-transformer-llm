// A short screen recording for the v52 gate: the Finish my sentence lesson (the lesson model answering token by
// token with lines to the words each new word looked at, then the try angle with a word opened), and Play the pass
// on the transformer stage (one token's 64 numbers after each step).
// Without the real model's server running, the try angle uses the lesson model and says so.
// Serve docs/ first (port 8001).  Run:  node web/scripts/record-v52.mjs out-dir
import { createRequire } from "node:module";
const require = createRequire(import.meta.url);
const { chromium } = require("playwright");
const OUT = process.argv[2] || "rec", BASE = process.env.BASE || "http://localhost:8001/learn/";
const browser = await chromium.launch();
const ctx = await browser.newContext({ viewport: { width: 1440, height: 900 }, colorScheme: "light", recordVideo: { dir: OUT, size: { width: 1440, height: 900 } } });
const p = await ctx.newPage(), wait = ms => p.waitForTimeout(ms);
const errors = []; p.on("pageerror", e => errors.push(e.message));
const glide = async (y, ms = 900) => { await p.evaluate(([y, ms]) => new Promise(r => { const s = scrollY, t0 = performance.now(); const f = t => { const k = Math.min(1, (t - t0) / ms), e = k < 0.5 ? 2 * k * k : 1 - (-2 * k + 2) ** 2 / 2; scrollTo(0, s + (y - s) * e); k < 1 ? requestAnimationFrame(f) : r(); }; requestAnimationFrame(f); }), [y, ms]); };
const to = async sel => { const y = await p.evaluate(s => document.querySelector(s).getBoundingClientRect().top + scrollY - 70, sel); await glide(y); };
const go = async page => { await p.goto(BASE + page, { waitUntil: "networkidle" }); await wait(900); };

// finish my sentence
await go("complete.html"); await wait(2000);
await to("#picture"); await wait(600); await p.click("#pl-go"); await wait(10500);
await to("#try"); await wait(1500);
await p.click('[data-mode="answer"]'); await wait(500); await p.fill("#cm-in", "Is it cold in Paris today?"); await p.click("#cm-go"); await wait(3500);
await p.click("#cm-out .cm-tok:nth-of-type(3)"); await wait(2500);
await p.$eval("#cm-t", el => { el.value = "1"; el.dispatchEvent(new Event("input", { bubbles: true })); }); await p.click("#cm-go"); await wait(3500);
// the transformer stage: the pass, played
await go("transformer.html"); await to("#flow-play"); await wait(800); await p.click("#flow-play"); await wait(5600);
await p.click("#toks [data-t]:nth-of-type(3)"); await wait(800); await p.click("#flow-play"); await wait(5600);
await ctx.close(); await browser.close();
console.log(errors.length ? "ERRORS " + errors.join("; ") : "recorded, no page errors");
