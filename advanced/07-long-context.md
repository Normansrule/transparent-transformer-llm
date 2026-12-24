<p align="center"><a href="06-mixture-of-experts.md">&larr; Mixture of experts</a> &nbsp;&middot;&nbsp; <a href="README.md">advanced track</a> &nbsp;&middot;&nbsp; <a href="08-other-model-families.md"><b>Other model families &rarr;</b></a></p>

# Advanced 7 · Long context

> **The question:** the model was trained on 64 tokens at a time. What happens when it reads 256? And how do real models stretch from 8 thousand to 128 thousand tokens?

> [!TIP]
> **In 30 seconds**
>
> | goes in | comes out |
> |---|---|
> | a model trained on 64-token windows, asked to read 256 | its loss at every one of the 256 positions, with and without two fixes |
>
> **The idea:** with RoPE a model *can* read past its training length. But it has never seen the angles out there. Fix 1: squeeze the positions so the long text reuses the angles it knows. Fix 2: train a little at the new length.
> **Think of it like** a ruler marked only up to 64. You can relabel the marks so each one means 4, and measure up to 256. A little practice makes the new reading feel natural.

## Why a learned position table cannot do it, and RoPE can try

GPT-2's positions are a table with one row per position. There is simply no row 64. RoPE instead turns queries and keys by an angle ([advanced 2](02-the-modern-block.md)), which works for any position. But past 63, the angles are ones the model never saw in training.

**Position interpolation** (Chen et al., 2023) multiplies every position by 64 / 256 before turning. Positions 0 to 255 then use exactly the angles of 0 to 63. Nothing is new, just more finely spaced. Real long-context models use a rescaling like this (or a refined one, such as YaRN), plus a short training run on long texts.

## Measured

We use the LLaMA-style lesson model (153,152 parameters), trained on 64-token pieces of the novels. Then it reads 256-token pieces of held-out text. Each row is either the same model read differently, or that model after 200 short training steps on 256-token pieces.

<!-- LONG_TABLE -->
| variant | positions 0–63 (trained) | 64–127 | 128–255 |
|---|:-:|:-:|:-:|
| RoPE, as trained | 3.329 | 3.808 | 4.728 |
| position interpolation | 4.026 | 4.075 | 4.122 |
| RoPE + 200 steps at 256 | 3.426 | 3.406 | 3.673 |
| interpolation + 200 steps at 256 | 3.402 | 3.351 | 3.404 |

Average loss over each band of positions; lower is better.
<!-- /LONG_TABLE -->

What it shows:

- **Past its window, the model falls apart.** Inside the first 64 positions its loss is 3.33. At positions 128 to 255 it is 4.73, worse than the smallest model in [advanced 1](01-more-parameters.md).
- **Squeezing alone keeps it steady, but blurs everything.** The far positions stay at 4.12 instead of 4.73. But neighbours are now only a quarter-step apart in angle, which is also new to the model. So even the first 64 positions get worse (4.03).
- **A little training fixes most of it, and the two fixes add up.** After 200 steps on 256-token pieces (about a tenth of one pass over the novels), the plain model reaches 3.67 far out. The squeezed one reaches **3.40**, as good as inside its old window. That is the recipe real long-context models use.

The [advanced lab](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/advanced.html#long) draws the loss at every position.

## Run it

```bash
python -m transparent_transformer.long_context      # about 15 minutes
```

Code: [`long_context.py`](../transparent_transformer/long_context.py); the rescaling is the `rope_scale` setting in [`modern.py`](../transparent_transformer/modern.py).

## Check yourself

<details><summary><b>With position interpolation from 64 to 256, two tokens next to each other are rotated apart by how much, compared with training?</b></summary>

> A quarter as much: their positions differ by 1, which becomes 0.25 after scaling. Fine distinctions between neighbours get harder, which is why a short fine-tune helps.

</details>
