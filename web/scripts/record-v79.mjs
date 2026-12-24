// A screen recording for the v79 gate: Centurion-100. The ring, the whole-model map (drag, zoom, click nodes, the
// fly-through), the block and the attention close-up, live writing with the per-character dashboard, training in the
// page with a NaN injected, the arena, distillation, the logit lens, the machine learning section and the calculator.
// Serve docs/ first (port 8001).  Run:  node web/scripts/record-v79.mjs out-dir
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

await p.goto(BASE + "centurion.html", { waitUntil: "networkidle" }); await wait(4000);   // the ring sweeps the layers
await to("#cx-stage", 120); await wait(1200);
const box = await p.locator("#cx-map").boundingBox(), cx = box.x + box.width / 2, cy = box.y + box.height / 2;
await p.mouse.move(cx, cy); await p.mouse.down(); await p.mouse.move(cx - 500, cy, { steps: 40 }); await p.mouse.up(); await wait(900);   // drag along the stream
for (let i = 0; i < 4; i++) { await p.mouse.wheel(0, -200); await wait(250); }                                            // zoom in on the values
await p.mouse.click(cx, cy + 60); await wait(1500);
await p.click("#cx-map"); for (let i = 0; i < 8; i++) { await p.keyboard.press("ArrowRight"); await wait(450); }          // step node by node
await p.click('#cx-tok button:nth-child(20)'); await wait(1200);
await p.click("#mp-fit"); await wait(1500);
await p.click("#mp-fly"); await wait(9000); await p.click("#mp-fly"); await wait(600);
await to("#cx-anat", 120); await wait(3500);
await to(".att-box", 60); await wait(1500);
await p.selectOption("#at-layer", "10"); await wait(1500); await p.selectOption("#at-head", "2"); await wait(1500);
await p.selectOption("#at-layer", "3"); await wait(2000);
await to("#small", 40); await wait(600);
await p.click("#lv-go"); await wait(9000);
await p.click("#lv-out button:nth-of-type(6)"); await wait(2200);
await to("#tr-go", 120); await p.click("#tr-go"); await wait(9000); await p.click("#tr-nan"); await wait(5000); await p.click("#tr-stop"); await wait(1500);
await to("#ec-taps", 160); await wait(2500);
await to("#arena", 40); await wait(1500);
await p.click('#ar-table button[data-k="acc"]'); await wait(1200);
await p.click('#ar-table input[data-kind="dense"]'); await wait(1200);
await to("#ar-bars", 120); await wait(2500);
await to("#ds-tau", 200); await p.fill("#ds-tau", "4"); await p.dispatchEvent("#ds-tau", "input"); await wait(1500);
await p.click("#ds-go"); await wait(8000); await p.click("#ds-stop"); await wait(4000);
await to("#in-lens", 120); await p.mouse.move(700, 450); await wait(1200); await p.mouse.move(900, 500); await wait(1500);
await to("#in-ablate", 120); await wait(1500); await p.click('[data-q="tern"]'); await wait(4000);
await to("#learn", 40); await wait(1200);
await to("#ml-step", 160); await p.click("#ml-step"); await wait(5000); await p.click("#ml-taps"); await wait(5000);
await to("#ml-sv", 160); await wait(2000); await to("#ml-emb", 160); await wait(2500);
await to("#ml-probe", 160); await p.click("#ml-probe"); await wait(14000); await p.click("#ml-search"); await wait(2000);
await to("#scale", 40); await p.click('[data-preset="twin"]'); await wait(1500); await p.click('[data-preset="giant"]'); await wait(1500);
await to("#check", 40); await wait(2500);
console.log(errors.length ? errors.join("\n") : "no page errors");
await ctx.close(); await browser.close();
