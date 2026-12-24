/* Count any transformer: exact parameter counts from a model's shape alone, part by part.
     gpt2(c)   GPT-2 style, as transparent_transformer/transformer.py builds it (and tools/make_visuals.n_params):
               learned positions, LayerNorm (gain and bias), biases everywhere, output tied to the embedding.
     llama(c)  LLaMA style, as OpenConfig.n_params in transparent_transformer/open_model.py: RMSNorm (gain only),
               rotary positions (no table), SwiGLU MLP (three matrices), grouped-query attention, optional q/k/v
               biases (Qwen2), q/k norms (Qwen3), untied output layer, and a mixture of experts (E experts, k used).
   Every count is checked: tests/test_count_lesson.py against both Python counters, and the page build against the
   published totals of the presets below. Works in the browser (window.COUNT) and in Node (module.exports). */
(function (root) {
  "use strict";
  function gpt2(c) {
    const { vocab: V, ctx: C, d, L, dff } = c;
    const attn = 3 * d * d + 3 * d + d * d + d, mlp = d * dff + dff + dff * d + d, norms = 4 * d;
    return { embedding: V * d, positions: C * d, attention: L * attn, mlp: L * mlp, norms: L * norms + 2 * d, output: 0,
      block: { attention: attn, mlp, norms }, total: V * d + C * d + L * (attn + mlp + norms) + 2 * d };
  }
  function llama(c) {
    const { vocab: V, d, L, H, kv: Hk, dff: f } = c, hd = c.hd || d / H, E = c.E || 1, k = Math.min(c.k || 1, E);
    const attn = d * H * hd + 2 * d * Hk * hd + H * hd * d + (c.bias ? H * hd + 2 * Hk * hd : 0) + (c.qkNorm ? 2 * hd : 0);
    const expert = 3 * d * f, mlp = E * expert + (E > 1 ? d * E : 0), norms = 2 * d;
    const out = c.tie ? 0 : V * d, total = V * d + L * (attn + mlp + norms) + d + out;
    return { embedding: V * d, positions: 0, attention: L * attn, mlp: L * mlp, norms: L * norms + d, output: out,
      block: { attention: attn, mlp, norms, expert }, total, active: total - L * (E - k) * expert };
  }
  const count = c => (c.style === "gpt2" ? gpt2(c) : llama(c));

  // Shapes from each model's config.json (or paper, for GPT-2 and GPT-3); "published" is the total its makers or the
  // Hugging Face model page give. Sources are listed on the lesson page.
  const PRESETS = [
    { key: "lesson", name: "Lesson model", style: "gpt2", vocab: 768, ctx: 64, d: 64, L: 2, H: 4, dff: 256, published: 153344 },
    { key: "gpt2", name: "GPT-2 small", style: "gpt2", vocab: 50257, ctx: 1024, d: 768, L: 12, H: 12, dff: 3072, published: 124439808 },
    { key: "gpt2-xl", name: "GPT-2 XL", style: "gpt2", vocab: 50257, ctx: 1024, d: 1600, L: 48, H: 25, dff: 6400, published: 1557611200 },
    { key: "smollm2-360m", name: "SmolLM2-360M", style: "llama", vocab: 49152, ctx: 8192, d: 960, L: 32, H: 15, kv: 5, dff: 2560, tie: true, published: 361821120 },
    { key: "llama-2-7b", name: "Llama 2 7B", style: "llama", vocab: 32000, ctx: 4096, d: 4096, L: 32, H: 32, kv: 32, dff: 11008, published: 6738415616 },
    { key: "mistral-7b", name: "Mistral 7B", style: "llama", vocab: 32000, ctx: 32768, d: 4096, L: 32, H: 32, kv: 8, dff: 14336, published: 7241732096 },
    { key: "qwen2.5-7b", name: "Qwen2.5 7B", style: "llama", vocab: 152064, ctx: 131072, d: 3584, L: 28, H: 28, kv: 4, dff: 18944, bias: true, published: 7615616512 },
    { key: "llama-3-8b", name: "Llama 3 8B", style: "llama", vocab: 128256, ctx: 8192, d: 4096, L: 32, H: 32, kv: 8, dff: 14336, published: 8030261248 },
    { key: "mixtral-8x7b", name: "Mixtral 8x7B", style: "llama", vocab: 32000, ctx: 32768, d: 4096, L: 32, H: 32, kv: 8, dff: 14336, E: 8, k: 2, published: 46702792704 },
    { key: "llama-3-70b", name: "Llama 3 70B", style: "llama", vocab: 128256, ctx: 8192, d: 8192, L: 80, H: 64, kv: 8, dff: 28672, published: 70553706496 },
    { key: "gpt3", name: "GPT-3", style: "gpt2", vocab: 50257, ctx: 2048, d: 12288, L: 96, H: 96, dff: 49152, published: null },
  ];
  /** bytes of keys and values kept per token, all blocks, at `bytes` per number */
  const kvPerToken = (c, bytes = 2) => 2 * c.L * (c.style === "gpt2" ? c.d : (c.kv || c.H) * (c.hd || c.d / c.H)) * bytes;
  const api = { gpt2, llama, count, PRESETS, kvPerToken };
  root.COUNT = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})(typeof window !== "undefined" ? window : globalThis);
