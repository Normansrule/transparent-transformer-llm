// After `astro build`: record which sources the pages in docs/learn/ were built from, so tests can tell when the
// built pages are stale without needing Node or npm (tests/test_course.py recomputes the same hash in Python).
import fs from "node:fs";
import path from "node:path";
import crypto from "node:crypto";
import { fileURLToPath } from "node:url";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
export const SOURCES = ["design/course.json", "design/palettes.json", "design/notation.json", "transparent_transformer/logic_gates.py", "web/astro.config.mjs", "web/src", "web/public",
           "docs/model.js", "docs/engine.js", "docs/concepts/trace.js", "docs/concepts/steps.js", "transparent_transformer/tokenizer.py",
           "transparent_transformer/alignment.py", "transparent_transformer/embedding.py", "transparent_transformer/attention.py",
           "transparent_transformer/layers.py", "transparent_transformer/transformer.py", "transparent_transformer/sampling.py", "docs/agent.js", "docs/agent_harness.js", "transparent_transformer/agent_harness.py", "docs/trainer.js", "docs/corpus.js", "artifacts/pretrain_log.json", "transparent_transformer/pretrain.py", "transparent_transformer/optimizer.py", "transparent_transformer/alignment.py", "data/sft.jsonl", "data/prefs.jsonl", "artifacts/sft_log.json", "artifacts/dpo_log.json", "artifacts/self_improve_log.json", "artifacts/distill_log.json", "docs/mlp.js", "docs/math.html", "perceptron/train_digits.py", "artifacts/backprop_by_hand.json", "artifacts/tensorflow_check.json", "artifacts/optimizers.json", "tools/make_optimizers.py", "data/iris.csv", "artifacts/classic_ml.json", "tools/make_classic.py", "artifacts/foundations.json", "tools/make_foundations.py", "transparent_transformer/complete.py", "artifacts/net_steps.json", "artifacts/tiny_lm.json", "artifacts/agent_math.json"];
function files(p) {
  const full = path.join(ROOT, p);
  if (fs.statSync(full).isFile()) return [p];
  return fs.readdirSync(full).sort().flatMap(n => files(path.posix.join(p, n)));
}
const all = SOURCES.flatMap(files).sort();
const h = crypto.createHash("sha256");
for (const f of all) { h.update(f + "\n"); h.update(fs.readFileSync(path.join(ROOT, f))); }
const out = path.join(ROOT, "docs/learn/build.json");
fs.writeFileSync(out, JSON.stringify({ sources: h.digest("hex").slice(0, 16), files: all.length, note: "rebuild with: cd web && npm run build" }, null, 1) + "\n");
console.log(`docs/learn built from ${all.length} source files`);

// web/public/ is copied into docs/learn/ unchanged; list it with hashes so tools/unpack_models.py can restore it from
// there (the zip ships each of these files once)
const pub = files("web/public").sort(), list = {};
for (const f of pub) list[f.slice("web/public/".length)] = crypto.createHash("sha256").update(fs.readFileSync(path.join(ROOT, f))).digest("hex");
fs.writeFileSync(path.join(ROOT, "docs/learn/public.json"), JSON.stringify({ note: "web/public/ as copied into docs/learn/; restored by tools/unpack_models.py", files: list }, null, 1) + "\n");
