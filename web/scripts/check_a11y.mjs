// axe-core (WCAG 2.x A and AA) on every course-shell page, light and dark, with the Tensor Inspector open and with
// a quiz answered. Serve docs/ first:  cd docs && python -m http.server 8001
// Run:  node web/scripts/check_a11y.mjs      exits 1 on any violation
import { createRequire } from "node:module";
import fs from "node:fs";
const require = createRequire(import.meta.url);
const { chromium } = require("playwright");
const AXE = fs.readFileSync(new URL("../node_modules/axe-core/axe.min.js", import.meta.url), "utf8");
const BASE = process.env.BASE || "http://localhost:8001/";
const TRACK_D = ["input", "tokens", "embedding", "heads", "mlp", "residual", "transformer", "sampling", "pretrain", "backprop", "alignment", "output"].map(p => `learn/${p}.html`);
const PAGES = process.env.PAGES ? process.env.PAGES.split(",") : ["learn/index.html", "learn/complete.html", "learn/recall.html", "learn/scale.html", "learn/inside.html", "learn/count.html", "learn/frontier.html", "learn/reasoning.html", "learn/think.html", "learn/testtime.html", "learn/distill.html", "learn/prm.html", "learn/latent.html", "learn/mtp.html", "learn/hybrid.html", "learn/delta.html", "learn/updates.html", "learn/gated.html", "learn/parallel.html", "learn/routing.html", "learn/maze.html", "learn/games.html", "learn/mdp.html", "learn/qlearn.html", "learn/track.html", "learn/ml.html", "learn/journey.html", "learn/vectors.html", "learn/matrices.html", "learn/slopes.html", "learn/softmax.html", "learn/linreg.html", "learn/perceptron-rule.html", "learn/descent.html", "learn/overfit.html", "learn/gates.html", "learn/digits.html", "learn/bp-hand.html", "learn/net-steps.html", "learn/lm-steps.html", "learn/codec.html", "learn/harness-steps.html", "learn/agent.html", "learn/centurion.html", "learn/optimizers.html", ...TRACK_D, "concepts/textbook.html", "concepts/assembly.html", "concepts/index.html"];
const browser = await chromium.launch();
let total = 0;
async function audit(p, label) {
  await p.addScriptTag({ content: AXE });
  const r = await p.evaluate(() => window.axe.run(document, { runOnly: { type: "tag", values: ["wcag2a", "wcag2aa", "wcag21a", "wcag21aa", "wcag22aa"] } }));
  total += r.violations.length;
  console.log(`${label}: ${r.violations.length} violations, ${r.passes.length} rules passed`);
  r.violations.forEach(v => console.log(`  ${v.id} (${v.impact}): ${v.help}\n    ${v.nodes.slice(0, 3).map(n => n.target.join(" ")).join("\n    ")}`));
}
for (const page of PAGES) for (const scheme of ["light", "dark"]) {
  const p = await browser.newPage({ colorScheme: scheme, viewport: { width: 1440, height: 900 } });
  await p.goto(BASE + page, { waitUntil: "networkidle" }); await p.waitForTimeout(1800);   // motion.js entrances (springs, staggers) settle within about 1.5 s
  await audit(p, `${page} ${scheme}`);
  if (page === "learn/codec.html" || page === "learn/lm-steps.html") {      // v74: the trace panel open, one step into the trace
    const b = page === "learn/codec.html" ? "#cd-carry .why-n" : ".mx-why";
    if (page === "learn/lm-steps.html") { await p.locator("#lm-walk select").selectOption("4"); await p.waitForTimeout(1200); }
    await p.locator(b).first().scrollIntoViewIfNeeded(); await p.locator(b).first().click(); await p.waitForTimeout(500);
    const nxt = p.locator(".why-from button[data-from]").first(); if (await nxt.count()) { await nxt.click(); await p.waitForTimeout(500); }
    await audit(p, `${page} ${scheme} + trace panel`);
    await p.keyboard.press("Escape");
  }
  if (page === "learn/gates.html") {
    await p.click(".gw-card[data-net='xor'] .gw-inspect"); await p.waitForTimeout(600);
    await audit(p, `${page} ${scheme} + Inspector`);
    await p.keyboard.press("Escape");
    for (const fs of await p.$$("form.quiz fieldset")) await (await fs.$("input")).check();
    await p.click("form.quiz button[type=submit]"); await p.waitForTimeout(200);
    await audit(p, `${page} ${scheme} + quiz answered`);
  }
  if (TRACK_D.includes(page)) {                       // a worked step's tensor in the Inspector, then the quiz answered
    if (await p.$("#hand .mini")) {
      await p.click("#hand .mini"); await p.waitForTimeout(600);
      await audit(p, `${page} ${scheme} + Inspector`);
      await p.keyboard.press("Escape");
    }
    if (page === "learn/output.html") {               // the harness with parts switched off, another turn open, the table rechecked
      await p.waitForTimeout(2500);
      await p.uncheck("[data-part='memory']"); await p.uncheck("[data-part='compact']"); await p.waitForTimeout(4000);
      await p.click("#chat .turn[data-t='2']"); await p.waitForTimeout(200);
      await audit(p, `${page} ${scheme} + parts off`);
    }
    for (const fs of await p.$$("form.quiz fieldset")) await (await fs.$("input")).check();
    await p.click("form.quiz button[type=submit]"); await p.waitForTimeout(200);
    await audit(p, `${page} ${scheme} + quiz answered`);
  }
  await p.close();
}
await browser.close();
console.log(total ? `${total} violations` : "axe-core: 0 violations");
process.exit(total ? 1 : 0);
