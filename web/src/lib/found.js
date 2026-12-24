// Track A build-time helpers: the numbers in artifacts/foundations.json (tools/make_foundations.py, the Python
// package) recomputed from docs/model.js with the browser's own code (model() runs engine.js, trace.js and tb.js).
// check() throws, so a page cannot be built with numbers the browser and Python disagree on.
import fs from "node:fs";
import path from "node:path";
import { ROOT, model } from "./data.js";

export const F = JSON.parse(fs.readFileSync(path.join(ROOT, "artifacts/foundations.json"), "utf8"));
export const M = model();
export const E = M.Engine;
export const W = E.weights("aligned");
export const D = E.config.d_model;
export const row = (name, i, n = D) => Array.from(W[name].subarray(i * n, i * n + n));
export const tokId = s => { const r = E.encode(s); if (r.length !== 1) throw new Error(`${s} is ${r.length} tokens`); return r[0]; };
export const dot = (u, v) => u.reduce((s, a, i) => s + a * v[i], 0);
export const norm = u => Math.sqrt(dot(u, u));
export const cosine = (u, v) => dot(u, v) / (norm(u) * norm(v));
export const gelu = x => 0.5 * x * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x + 0.044715 * x ** 3)));
export const geluSlope = x => { const a = Math.sqrt(2 / Math.PI), t = Math.tanh(a * (x + 0.044715 * x ** 3)); return 0.5 * (1 + t) + 0.5 * x * (1 - t * t) * a * (1 + 3 * 0.044715 * x * x); };
export function check(a, b, tol = 2e-5, what = "") {
  if (Math.abs(a - b) > tol * Math.max(1, Math.abs(b))) throw new Error(`${what}: browser ${a} differs from Python ${b}`);
  return a;
}
export const f = (v, d = 4) => (Math.abs(v) < 0.5 * 10 ** -d ? 0 : v).toFixed(d);
export const trace = () => M.TB.load().tr;
export const layerNorm = (x, g, b, eps = 1e-5) => {
  const mu = x.reduce((s, v) => s + v, 0) / x.length, va = x.reduce((s, v) => s + (v - mu) ** 2, 0) / x.length;
  return x.map((v, i) => (v - mu) / Math.sqrt(va + eps) * g[i] + b[i]);
};
export const promptIds = () => E.encode(E.formatPrompt(F.question));
