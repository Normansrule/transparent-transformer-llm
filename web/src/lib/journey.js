// The journey: one question carried through Track D's thirteen stages. Each stage gets the form the question has
// reached there (the "packet" the journey page's gantry carries and each stage page's bar shows), computed from the
// lesson model at build time, and the journey station that shows it.
import { course, model, read } from "./data.js";

export const QUESTION = "What is the weather in Los Angeles?";
let cache = null;
export function packets() {
  if (cache) return cache;
  const M = model(), E = M.Engine, c = E.config, ids = E.encode(E.formatPrompt(QUESTION)), T = ids.length;
  const bytes = new TextEncoder().encode(QUESTION).length;
  const log = JSON.parse(read("artifacts/pretrain_log.json"));
  const w = E.weights("aligned"), params = Object.values(w).reduce((s, a) => s + a.length, 0);
  const n = v => v.toLocaleString("en");
  const form = {
    input: [`${bytes} bytes`, 1], tokens: [`${T} token ids`, 2], embedding: [`${T} × ${c.d_model} numbers`, 3],
    transformer: [`${c.n_layers} blocks deep`, 4], attention: [`${T} × ${T} weights a head`, 5], heads: [`${c.n_heads} heads × ${c.n_layers} blocks`, 5],
    mlp: [`${c.d_ff} neurons a token`, 5], residual: [`1 stream, ${2 * c.n_layers} additions`, 5],
    pretrain: [`${n(log.steps.length)} steps of text`, 6], backprop: [`${n(params)} slopes`, 7], alignment: ["base → SFT → aligned", 8],
    sampling: [`${n(c.vocab_size)} chances`, 9], output: ["the answer", 10],
  };
  const D = course.tracks.find(t => t.key === "D");
  const stages = D.lessons.map((l, k) => {
    if (!form[l.id]) throw new Error(`no journey form for stage ${l.id}`);
    return { id: l.id, title: l.title, href: l.href, n: k + 1, packet: form[l.id][0], station: form[l.id][1] };
  });
  return (cache = { stages, T, bytes, params, steps: log.steps.length });
}
