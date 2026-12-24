<p align="center"><a href="04-speculative-decoding.md">&larr; Speculative decoding</a> &nbsp;&middot;&nbsp; <a href="README.md">advanced track</a> &nbsp;&middot;&nbsp; <a href="06-mixture-of-experts.md"><b>Mixture of experts &rarr;</b></a></p>

# Advanced 5 · From this model to ChatGPT

> **The question:** you have built every piece of a chat model at toy scale. What exactly is different in ChatGPT, Claude or LLaMA?

> [!TIP]
> **In 30 seconds**
>
> | goes in | comes out |
> |---|---|
> | the twelve stages, at 153,344 parameters | the same twelve steps at a billion times the scale |
>
> **The idea:** almost nothing is *conceptually* new. The steps are the same; what changes is the amount of data, the size, the engineering needed to make that size possible, and a much longer post-training phase.
> **Think of it like** a paper airplane and a jet: the same lift equation, very different engineering.

## Step by step

Only published facts on the right. Where a company has not published something, the table says so.

| step | here, measured | at scale (published) |
|---|---|---|
| **1 · Text** ([stage 6](../stages/06_pretraining/)) | 188 thousand characters of templated weather text | GPT-3: 300 billion tokens (Brown et al., 2020). LLaMA 3: about 15 trillion tokens (Meta, 2024). ChatGPT's data is not published. Collecting, filtering and deduplicating web text is a large engineering project of its own. |
| **2 · Tokenizer** ([stage 2](../stages/02_tokenizer/)) | byte-pair encoding, 768 tokens | GPT-2 and GPT-3: 50,257 tokens. LLaMA 3: 128,256. OpenAI's newer `o200k` encoding: about 200 thousand. Same algorithm, bigger vocabulary. |
| **3 · Architecture** ([stage 4](../stages/04_transformer/), [advanced 2](02-the-modern-block.md)) | 2 blocks, width 64, GPT-2 block | LLaMA 3 70B: 80 blocks, width 8,192, the modern block (RMSNorm, RoPE, SwiGLU, grouped-query attention). Some models replace each MLP with many "expert" MLPs and use only a few per token (mixture of experts, [advanced 6](06-mixture-of-experts.md); Mixtral 8x7B is published). OpenAI has not published GPT-4's architecture. |
| **4 · Size** ([advanced 1](01-more-parameters.md)) | 153,344 parameters | GPT-3: 175 billion. LLaMA 3: 8 billion to 405 billion. The [parameters explorer](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/parameters.html) reproduces several of these counts to the digit. |
| **5 · Context** ([stage 10](../stages/10_output/)) | 64 tokens | GPT-3: 2,048. LLaMA 3: 8,192; LLaMA 3.1: 128 thousand. Long context needs position encodings that stretch (RoPE can be rescaled, [advanced 7](07-long-context.md)) and a lot of KV-cache memory ([advanced 3](03-kv-cache.md)). |
| **6 · Training compute** | about 6 × 153,344 × 1.5 million ≈ 1.4 × 10¹² operations: minutes on a laptop | GPT-3: 3.14 × 10²³ operations (its paper). LLaMA 3 405B was trained on up to 16 thousand H100 GPUs (Meta, 2024). That needs the work split across machines (data, tensor and pipeline parallelism) and 16-bit arithmetic. |
| **7 · Post-training** ([stage 8](../stages/08_alignment/)) | supervised fine-tuning, DPO, a reward model, RLHF and a written constitution, each measured | InstructGPT (Ouyang et al., 2022): supervised fine-tuning, a reward model, then reinforcement learning from human feedback (RLHF); OpenAI described ChatGPT as trained with the same methods. Anthropic's Constitutional AI (Bai et al., 2022) uses written principles. LLaMA 3 used supervised fine-tuning, rejection sampling and DPO. |
| **8 · Thinking longer** ([understand 7](../understand/7-beyond-the-transformer.md)) | none | "Reasoning models" (OpenAI o1, 2024, and others) are trained to write a long chain of reasoning before answering: more computation at answer time instead of more parameters. |
| **9 · Tools** ([stage 12](../stages/12_tool_use/)) | the model writes `<tool>weather Tokyo</tool>`; 97% well-formed | Function calling and tool use in ChatGPT, Claude and others: the same loop, with structured formats (JSON) and many tools. |
| **10 · Serving** ([advanced 3](03-kv-cache.md), [4](04-speculative-decoding.md), [efficiency](../efficiency/)) | KV cache, speculative decoding, 4-bit quantization, each measured | The same tricks, plus batching many users' requests together (continuous batching; PagedAttention in vLLM, Kwon et al., 2023). |
| **11 · Safety** ([stage 8](../stages/08_alignment/), [stage 11](../stages/11_harness/)) | refusals measured on held-out requests; an input guard | Red-teaming, separate safety classifiers, and published system cards describing the evaluations. |

## What does not change

Every row above still runs the loop from stages 1 to 10. Bytes become tokens. Tokens become vectors. Blocks of attention and MLPs add their corrections. A softmax turns scores into chances. One token is chosen, and the loop runs again. Training is still next-token prediction with cross-entropy, gradients from backpropagation and an AdamW-style optimizer. If you can follow this repository, you can follow the papers.

## Read next

- Kaplan et al. (2020), *Scaling Laws for Neural Language Models*; Hoffmann et al. (2022), *Training Compute-Optimal Large Language Models* (Chinchilla).
- Touvron et al. (2023), *LLaMA* and *Llama 2*; Meta (2024), *The Llama 3 Herd of Models*.
- Ouyang et al. (2022), *Training language models to follow instructions with human feedback* (InstructGPT).
- Bai et al. (2022), *Constitutional AI: Harmlessness from AI Feedback*.

## Check yourself

<details><summary><b>Which of these is <i>not</i> a difference between this model and a frontier chat model? A. the amount of training text; B. the training objective; C. the number of parameters</b></summary>

> **B.** Both predict the next token with a cross-entropy loss. Data and size differ by factors of millions to billions.

</details>
