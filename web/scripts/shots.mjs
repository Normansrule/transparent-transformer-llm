// Screenshots of the course shell for the phase gate: every page at 1440 and 390 px, light and dark, and with
// reduced motion. Serve docs/ first:  cd docs && python -m http.server 8001
// Run:  node web/scripts/shots.mjs [out-dir]      (uses the Playwright that comes with the build machine)
import { createRequire } from "node:module";
import fs from "node:fs";
const require = createRequire(import.meta.url);
const { chromium } = require("playwright");
const OUT = process.argv[2] || "shots", BASE = process.env.BASE || "http://localhost:8001/learn/";
const PAGES = (process.env.PAGES || "index,gates").split(",");
fs.mkdirSync(OUT, { recursive: true });
const browser = await chromium.launch();
const errors = [];
for (const page of PAGES) for (const [w, h] of [[1440, 900], [390, 844]]) for (const scheme of ["light", "dark"]) for (const motion of ["no-preference", "reduce"]) {
  if (motion === "reduce" && (scheme === "dark" || w === 390)) continue;     // reduced motion: one view per page is enough
  const ctx = await browser.newContext({ viewport: { width: w, height: h }, colorScheme: scheme, reducedMotion: motion, deviceScaleFactor: w < 500 ? 2 : 1 });
  const p = await ctx.newPage();
  p.on("pageerror", e => errors.push(`${page} ${w} ${scheme}: ${e.message}`));
  p.on("console", m => { if (m.type() === "error") errors.push(`${page} ${w} ${scheme}: ${m.text()}`); });
  await p.goto(BASE + page + ".html", { waitUntil: "networkidle" });
  await p.waitForTimeout(900);
  const name = `${OUT}/${page}-${w}-${scheme}${motion === "reduce" ? "-reduced" : ""}`;
  await p.screenshot({ path: name + ".png" });
  if (w === 1440 && scheme === "light" && motion === "no-preference") await p.screenshot({ path: name + "-full.png", fullPage: true });
  await ctx.close();
}
await browser.close();
console.log(errors.length ? "ERRORS\n" + errors.join("\n") : "no page errors");
