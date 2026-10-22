<p align="center"><a href="05-from-this-model-to-chatgpt.md">&larr; To ChatGPT</a> &nbsp;&middot;&nbsp; <a href="README.md">advanced track</a> &nbsp;&middot;&nbsp; <a href="07-long-context.md"><b>Long context &rarr;</b></a></p>

# Advanced 6 · Mixture of experts

> **The question:** can a model have more parameters without doing more work for every token?

> [!TIP]
> **In 30 seconds**
>
> | goes in | comes out |
> |---|---|
> | one token's vector | the output of the 1 or 2 expert MLPs a small router picked for it, out of 4 |
>
> **The idea:** swap each block's MLP for several "expert" MLPs and a small router. Each token only uses its best 1 or 2 experts. So the model holds more knowledge, but each token costs about the same work.
> **Think of it like** a hospital. Many specialists work there, but each patient only sees the one or two that the front desk sends them to.

## How it works

```text
x ──► router: scores for experts 1..4 ──► keep the top k ──► softmax over those k = weights
  └─► expert A (an ordinary SwiGLU MLP) ─┐
  └─► expert B ──────────────────────────┴─► weighted sum ──► output        the other experts are skipped
```

Two things make it learn:

- **The router learns through the weights.** The output is *weight × expert output*. So the gradient tells the router whether a chosen expert helped or hurt. Experts that were not chosen learn nothing from that token.
- **A balancing loss** (Switch Transformer, Fedus et al., 2021) stops the router from sending everything to one expert. It is smallest when every expert gets an equal share of tokens.

[`MoE`](../transparent_transformer/modern.py) in `modern.py` is about 60 lines, with the backward pass written out. `tests/test_modern.py` checks it against numerical gradients.

**A trap we fell into.** With 2 experts per token, Mixtral turns the two scores into weights that add up to 1. We did the same with 1 expert. But then the weight is always exactly 1, whatever the router says. So the router never learns from the main loss. Our first version scored worse than having no experts at all. The fix, from Switch Transformer: weight the one expert by its router probability. Both versions are in the table, and a test now guards against the trap.

## Measured

Five models on the eight novels ([advanced 1](01-more-parameters.md)). All use LLaMA-style blocks. Each was trained twice. "Used per token" counts only the experts a token actually goes through.

<!-- MOE_TABLE -->
| model | parameters | used per token | held-out loss, each run | average |
|---|--:|--:|:-:|--:|
| dense, same work per token | 153,152 | 153,152 | 3.345, 3.330 | **3.338** |
| 4 experts, top-1 | 390,976 | 153,664 | 3.286, 3.276 | **3.281** |
| 4 experts, top-1, renormalised weights | 390,976 | 153,664 | 3.446, 3.416 | **3.431** |
| 4 experts, top-2 | 390,976 | 232,768 | 3.208, 3.208 | **3.208** |
| dense, same total size | 390,464 | 390,464 | 3.215, 3.220 | **3.218** |
<!-- /MOE_TABLE -->

<!-- MOE_EXPERTS -->
What the router learned, in the last block of a top-1 model (held-out text): each expert's share of tokens, and tokens it gets far more often than average, with how often that token goes to it.

| expert | share of tokens | typical tokens |
|:-:|:-:|---|
| 1 | 25% | `v` 100%, `ure` 100%, `sa` 100%, `ge` 100%, `ct` 100%, `me` 100% |
| 2 | 23% | `e` 100%, `an` 100%, `se` 100%, `de` 100%, `ex` 100%, `su` 100% |
| 3 | 22% | `'\n'` 100%, `"` 100%, `--` 100%, `"` 100%, `Mr` 100%, `.--` 100% |
| 4 | 29% | `the` 100%, `was` 100%, `his` 100%, `him` 100%, `which` 100%, `ome` 100% |
<!-- /MOE_EXPERTS -->

What the numbers say:

- **1 expert per token beats the plain model at the same work: 3.338 → 3.281.** The four experts hold 2.5 times the parameters, but each token still uses only one.
- **2 experts per token match a plain model of the full size: 3.208 against 3.218.** Yet they do only about 60% of its work per token. This is the trade Mixtral makes.
- **A router that cannot learn is worse than no experts: 3.431.** Tokens are not sent where they help.
- **The experts specialise on their own.** One takes most punctuation and dialogue marks. Another takes short common words (*the*, *was*, *his*). The other two share word pieces. Nothing in the code mentions grammar; the router found these groups because they lower the loss.

## At scale

Mixtral 8x7B (Mistral AI, 2024) has 8 experts per block and uses 2 per token. That is about 47 billion parameters in all, but only about 13 billion used per token. The trade is the same as here: the quality of a bigger model for the work of a smaller one. The price is memory (every expert must be loaded) and engineering (experts spread over many graphics cards).

## Run it

```bash
python data/get_books.py                    # once: the novels
python -m transparent_transformer.moe       # about an hour
```

## Check yourself

<details><summary><b>A mixture of experts with 8 experts and top-2 routing has how much more MLP compute per token than one dense expert of the same width?</b></summary>

> Twice as much (2 experts run per token), although it holds 8 times the MLP parameters. The router adds a little more: one small matrix.

</details>
