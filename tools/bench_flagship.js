// Measures the browser engine (docs/flagship.js) with Node.js and writes artifacts/flagship_browser.json:
//   1. one token at a time, and several tokens in one batched pass, in plain JavaScript and with WebAssembly SIMD
//   2. speculative decoding with the lesson-size draft: guesses kept, speed, and (greedy) identical text
// Run after tools/export_flagship.py:   node tools/bench_flagship.js
const fs = require("fs"), vm = require("vm"), path = require("path");
const ROOT = path.resolve(__dirname, ".."), D = path.join(ROOT, "docs");
const ctx = {}; vm.createContext(ctx);
vm.runInContext(fs.readFileSync(path.join(D, "flagship_meta.js"), "utf8").replace("window.", "globalThis."), ctx);
globalThis.FLAGSHIP_KERNEL = fs.readFileSync(path.join(D, "flagship_kernel.js"), "utf8").match(/"(.*)"/)[1];
const { createFlagship, writeFast } = require(path.join(D, "flagship.js"));
const M = ctx.FLAGSHIP_META;
const buf = f => { const b = fs.readFileSync(path.join(D, f)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); };

function batchCost(T) {                            // best of many runs, sizes interleaved so the JIT warms up for all
  const st = T.newState(); T.stepMany(st, [10, 20, 30, 40, 50, 60, 70, 80]);
  const sizes = [1, 2, 3, 5, 7], best = Object.fromEntries(sizes.map(r => [r, 1e9]));
  for (let rep = 0; rep < 40; rep++) for (const R of sizes) {
    const ids = Array.from({ length: R }, (_, i) => 100 + i), t = performance.now();
    T.stepMany(st, ids); best[R] = Math.min(best[R], performance.now() - t); T.rollback(st, R);
  }
  return sizes.map(R => ({ tokens: R, ms: best[R] }));
}

(async () => {
  const out = { batch: {}, speculative: [], draft_ms: {} };
  for (const simd of [false, true]) {
    const key = simd ? "simd" : "js";
    const T = createFlagship(M, buf(M.variants["8"].file), "8", { simd });
    const Dr = createFlagship({ ...M, ...M.draft }, buf(M.draft.variants["8"].file), "8", { simd });
    out.batch[key] = batchCost(T);
    console.log(`${key}: ` + out.batch[key].map(b => `${b.tokens} tokens ${b.ms.toFixed(2)} ms`).join(", "));
    const ds = Dr.newState(); Dr.stepMany(ds, [10, 20, 30]); let best = 1e9;
    for (let rep = 0; rep < 60; rep++) { const t = performance.now(); Dr.step(ds, 100); best = Math.min(best, performance.now() - t); Dr.rollback(ds, 1); }
    out.draft_ms[key] = best;
    const prompts = ["It was a dark night, and", "\"I do not know,\" said", "The house", "She had never", "In the morning"], N = 60;
    for (const temp of [0, 0.7]) {
      let t0 = performance.now(); const plain = [];
      for (const p of prompts) plain.push(await T.write(p, { tokens: N, temperature: temp, seed: 1 }));
      const tPlain = performance.now() - t0;
      for (const k of [2, 4]) {
        t0 = performance.now(); let acc = 0, prop = 0, same = true;
        for (let i = 0; i < prompts.length; i++) {
          const r = await writeFast(T, Dr, prompts[i], { tokens: N, temperature: temp, k, seed: 1 });
          acc += r.accepted; prop += r.proposed; if (!temp) same = same && r.text === plain[i];
        }
        const row = { engine: key, temperature: temp, k, plain_ms: tPlain / prompts.length / N, fast_ms: (performance.now() - t0) / prompts.length / N,
                      accepted: acc, proposed: prop, same_text: temp ? null : same };
        out.speculative.push(row);
        console.log(`  ${key}, temperature ${temp}, ${k} guesses: plain ${row.plain_ms.toFixed(2)} ms/token, speculative ${row.fast_ms.toFixed(2)} ms/token, ` +
          `kept ${acc} of ${prop}` + (temp ? "" : `, identical text: ${same}`));
      }
    }
  }
  fs.writeFileSync(path.join(ROOT, "artifacts", "flagship_browser.json"), JSON.stringify(out, null, 1));
})();
