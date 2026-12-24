// A short screen recording of the course shell for the phase gate: course map, the network wall, XOR up close with
// the training replay, the Tensor Inspector, training in the browser, the quiz. Serve docs/ first (port 8001).
// Run:  node web/scripts/record.mjs out-dir     (writes a .webm; convert with ffmpeg if needed)
import { createRequire } from "node:module";
const require = createRequire(import.meta.url);
const { chromium } = require("playwright");
const OUT = process.argv[2] || "rec", BASE = process.env.BASE || "http://localhost:8001/learn/";
const browser = await chromium.launch();
const ctx = await browser.newContext({ viewport: { width: 1440, height: 900 }, colorScheme: "dark", recordVideo: { dir: OUT, size: { width: 1440, height: 900 } } });
const p = await ctx.newPage(), wait = ms => p.waitForTimeout(ms);
const errors = []; p.on("pageerror", e => errors.push(e.message));
const glide = async (y, ms = 900) => { await p.evaluate(([y, ms]) => new Promise(r => { const s = scrollY, t0 = performance.now(); const f = t => { const k = Math.min(1, (t - t0) / ms), e = k < 0.5 ? 2 * k * k : 1 - (-2 * k + 2) ** 2 / 2; scrollTo(0, s + (y - s) * e); k < 1 ? requestAnimationFrame(f) : r(); }; requestAnimationFrame(f); }), [y, ms]); };
const to = async sel => { const y = await p.evaluate(s => document.querySelector(s).getBoundingClientRect().top + scrollY - 70, sel); await glide(y); };
await p.goto(BASE + "index.html", { waitUntil: "networkidle" }); await wait(1600);
await glide(700, 1400); await wait(900); await glide(1700, 1400); await wait(700); await glide(0, 900);
await p.click("#mp-go"); await p.waitForLoadState("networkidle"); await wait(800);
await to(".gw-bar"); await wait(600);
for (const k of ["b", "a", "b", "a"]) { await p.click(`#gw-${k}`); await wait(900); }
await p.click("#gw-play"); await wait(5200); await p.click("#gw-play"); await wait(300);
await p.click(".gw-card[data-net='add2'] .gw-bit:nth-of-type(2)"); await wait(700);
await p.click(".gw-card[data-net='add2'] .gw-bit:nth-of-type(3)"); await wait(1100);
await p.click(".gw-card[data-net='xor'] .gw-inspect"); await wait(1800);
await p.keyboard.press("Escape"); await wait(400);
await to("#picture"); await wait(700);
const sl = await p.$("#xc-step");
for (const v of [0, 8, 14, 20, 26, 32, 39]) { await sl.evaluate((el, v) => { el.value = v; el.dispatchEvent(new Event("input")); }, v); await wait(450); }
await to("#hand"); await wait(1500);
await to("#try"); await wait(500);
await p.click("#tr-go"); await wait(2400);
await p.selectOption("#tr-net", "xor1"); await wait(300); await p.click("#tr-go"); await wait(2200);
await p.selectOption("#tr-net", "add2"); await wait(300); await p.click("#tr-go"); await wait(3200);
await to("#check"); await wait(400);
const qs = await p.$$("form.quiz fieldset");
for (const q of qs) { const a = await q.getAttribute("data-answer"); await (await q.$(`input[value="${a}"]`)).check(); await wait(150); }
await p.click("form.quiz button[type=submit]"); await wait(1400);
await p.click("#sh-theme"); await wait(1000); await to(".gw-bar"); await wait(1400);
await p.goto(BASE + "index.html", { waitUntil: "networkidle" }); await wait(500); await to(".tr:nth-of-type(3)"); await wait(1600);
await ctx.close(); await browser.close();
console.log(errors.length ? "ERRORS " + errors.join("; ") : "recorded, no page errors");
