/*
 * recorded.js - open a trace recorded by `python -m transparent_transformer.open_model trace ...` (any open model,
 * e.g. SmolLM2-1.7B or Qwen2.5-1.5B) and turn it into the same shape trace.js produces, so the Tensor Inspector and
 * the step-by-step page work unchanged. Recorded traces are always labelled as recorded: the browser does not run
 * a 1-2 billion parameter model, it shows the numbers the Python engine wrote down.
 *
 *   const tr = await Recorded.load("../traces/SmolLM2-1.7B-Instruct/");
 *   tr.ops, tr.byId, tr.steps["0"], tr.answer, tr.model
 */
(function (root) {
  "use strict";
  // float16 -> float32 through a 65,536-entry table (IEEE 754 half precision: 1 sign, 5 exponent, 10 mantissa bits)
  let H2F = null;
  function halfTable() {
    if (H2F) return H2F;
    H2F = new Float32Array(65536);
    for (let h = 0; h < 65536; h++) {
      const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, m = h & 1023;
      H2F[h] = e === 0 ? s * m * 2 ** -24 : e === 31 ? (m ? NaN : s * Infinity) : s * (1 + m / 1024) * 2 ** (e - 15);
    }
    return H2F;
  }
  function fromParts(meta, buf) {
    const t = halfTable(), u16 = new Uint16Array(buf), ops = [], byId = {};
    for (const o of meta.ops) {
      const n = o.shape.reduce((a, b) => a * b, 1), data = new Float32Array(n);
      for (let k = 0; k < n; k++) data[k] = t[u16[o.offset + k]];
      const op = Object.assign({}, o, { data, rows: o.shape.length === 2 && o.shape[0] === meta.ids.length ? meta.pieces : undefined });
      if (o.shape.length === 2 && o.shape[1] === meta.ids.length) op.cols = meta.pieces;
      if (o.id === "tokens") { op.rows = ["ids"]; op.cols = meta.pieces; }
      ops.push(op); byId[o.id] = op;
    }
    const m = meta.model, vocab = {};
    for (const tk of meta.top) vocab[tk.id] = tk.piece;
    return {
      recorded: true, meta, model: m, prompt: meta.prompt, text: meta.text, ids: meta.ids, pieces: meta.pieces, T: meta.ids.length,
      D: m.d, H: m.heads, HD: m.head_dim, FF: m.d_ff, V: m.vocab, L: m.layers, ops, byId, steps: meta.steps,
      top: meta.top, vocab, answer: meta.answer, check: 0,
    };
  }
  async function load(folder) {
    folder = folder.replace(/\/?$/, "/");
    const meta = await (await fetch(folder + "trace.json")).json();
    if (meta.format !== "tt-trace/1") throw new Error("not a Transparent Transformer trace: " + meta.format);
    const buf = await (await fetch(folder + (meta.bin || "trace.bin"))).arrayBuffer();
    return fromParts(meta, buf);
  }
  root.Recorded = { load, fromParts };
})(typeof window !== "undefined" ? window : globalThis);
