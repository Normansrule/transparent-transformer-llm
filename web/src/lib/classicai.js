// Track F (classic AI): load the browser twins at build time, so every number in the prose comes from the same code
// the page runs. tests/test_classic_ai.py checks these twins against the Python references.
import fs from "node:fs";
import path from "node:path";
import { ROOT } from "./data.js";

export function twins(...files) {
  const w = {};
  for (const f of files) new Function("window", fs.readFileSync(path.join(ROOT, "web/public/js", f), "utf-8"))(w);
  return w;
}
export const MAZE = JSON.parse(fs.readFileSync(path.join(ROOT, "transparent_transformer/classic_search.py"), "utf-8")
  .match(/MAZE = \[([\s\S]*?)\]/)[1].replace(/,\s*$/, "").replace(/^/, "[").concat("]"));
export const ARENA = JSON.parse(fs.readFileSync(path.join(ROOT, "transparent_transformer/classic_games.py"), "utf-8")
  .match(/ARENA = \[([\s\S]*?)\]/)[1].replace(/,\s*$/, "").replace(/^/, "[").concat("]"));
