// A screen recording for the v77 gate: the whole agent. The architecture walk (packet riding the wires through the
// harness, the context window and the language model), swapping activations in the network picture, the section by
// section math (forward, backward, one step), the whole-model sheets, then the lab training live and the 8-start rerun.
// Serve docs/ first (port 8001).  Run:  node web/scripts/record-v77.mjs out-dir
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
const next = async (sel, ms) => { await p.click(sel + " .wk-next"); await wait(ms); };

await p.goto(BASE + "agent.html", { waitUntil: "networkidle" }); await wait(1800);
await to("#ag-arch", 30); await wait(1200);
for (let i = 0; i < 14; i++) await next("#ag-awalk", i === 4 || i === 5 ? 3000 : 1900);         // the turn, end to end
await to("#ag-acts", 40); await wait(900);
for (const a of ["relu", "sigmoid", "gelu"]) { await p.click(`#ag-acts button[data-layer="1"][data-act="${a}"]`); await wait(1700); }
await p.click('#ag-acts button[data-layer="1"][data-act="leaky"]'); await wait(1200);
await to("#ag-curves", 120); await wait(1800);
await to("#ag-tabs", 40); await wait(1500);
for (const t of ["ag-p-llm", "ag-p-har", "ag-p-loop"]) { await p.click(`#ag-tabs [aria-controls="${t}"]`); await wait(1700); }
await to("#ag-swalk", 30); await wait(1000);
for (let i = 0; i < 9; i++) await next("#ag-swalk", 1800);                                         // forward to the loss
for (let i = 0; i < 6; i++) await next("#ag-swalk", 1600);                                         // backward
await p.click('.ag-jump[data-group="LLM"]'); await wait(2200);
await to("#lab-ctl", 30); await wait(800);
await p.click("#lab-run"); await wait(5500);
await p.click('#lab-ctl button[data-task="ring"]'); await wait(700);
await p.click("#lab-run"); await wait(5500);
await to("#lab-table", 60); await wait(2000);
await to("#lab-mix", 60); await wait(2200);
console.log(errors.length ? errors.join("\n") : "no page errors");
await ctx.close(); await browser.close();
