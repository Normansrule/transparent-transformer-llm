// A short screen recording of Track D for the phase gate: the course map, then each lesson's live part (bytes,
// merges, embeddings, heads switched off, MLPs removed, the logit lens, sampling) and the original attention page.
// Serve docs/ first (port 8001).  Run:  node web/scripts/record-d.mjs out-dir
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
const slide = async (sel, values, ms) => { const el = await p.$(sel); for (const v of values) { await el.evaluate((e, v) => { e.value = v; e.dispatchEvent(new Event("input")); }, v); await wait(ms); } };

await go("index.html"); await to("#track-D"); await wait(1800);
await go("input.html"); await wait(900); await to("#picture"); await wait(700);
await p.fill("#own-in", "Wie ist das Wetter in Zürich? 🙂"); await p.click("#own button"); await wait(1800);
await go("tokens.html"); await to("#picture"); await wait(500);
await slide("#k", [0, 1, 3, 10, 24, 50, 120, 200, 300, 509], 420); await wait(800);
await go("embedding.html"); await to("#picture"); await wait(1500); await glide(await p.evaluate(() => scrollY + 420)); await wait(1500);
await go("heads.html"); await to("#picture"); await wait(1300);
await p.click('[data-l="1"]'); await wait(1200);
await to("#try"); await wait(500); await p.click('[data-off="0.0"]'); await wait(1600); await p.click('[data-off="0.0"]'); await wait(500);
await go("mlp.html"); await to("#picture"); await wait(1500);
await to("#try"); await wait(400); await p.click("#off0"); await p.click("#off1"); await wait(1700);
await go("residual.html"); await to("#picture"); await wait(2200);
await go("sampling.html"); await to("#picture"); await wait(600);
await slide("#tau", [1, 0.6, 0.3, 0.6, 1, 1.4, 1.8, 2.2], 300); await wait(600);
await to("#try"); await p.click("#gen"); await wait(3000);
await p.goto(BASE.replace("learn/", "concepts/") + "textbook.html", { waitUntil: "networkidle" }); await wait(1800); await to("#picture"); await wait(1600);
await ctx.close(); await browser.close();
console.log(errors.length ? "ERRORS " + errors.join("; ") : "recorded, no page errors");
