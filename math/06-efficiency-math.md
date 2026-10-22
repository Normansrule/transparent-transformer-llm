<p align="center"><a href="05-alignment-math.md">← 5 · The mathematics of alignment</a> &nbsp;·&nbsp; <a href="README.md">all chapters</a> &nbsp;·&nbsp; <a href="../angles/12-scale.md">🔭 other angles</a></p>

# 6 · LoRA and quantization

> The measured results are in the [making-it-cheaper side trip](../efficiency/). This chapter derives what [`efficiency.py`](../transparent_transformer/efficiency.py) computes.

## 6.1 LoRA: a low-rank update

Full fine-tuning changes a weight matrix $`W \in \mathbb{R}^{d_{\text{in}} \times d_{\text{out}}}`$ by an arbitrary $`\Delta W`$, i.e. $`d_{\text{in}} d_{\text{out}}`$ new numbers. **LoRA** (Hu et al., 2021) restricts the change to rank at most $`r`$:

```math
\boxed{\;
Y = XW + \mathbf{b} + s\,(XA)\,B,
\qquad
A \in \mathbb{R}^{d_{\text{in}} \times r},\ \ B \in \mathbb{R}^{r \times d_{\text{out}}},\ \ s = \frac{\alpha}{r}
\;}
```

so $`\Delta W = s\,AB`$, whose columns all lie in the $`r`$-dimensional space spanned by the columns of $`A`$. $`W`$ is frozen. Here $`r = 4`$, $`\alpha = 8`$, so $`s = 2`$.

**Parameter count.** $`r(d_{\text{in}} + d_{\text{out}})`$ instead of $`d_{\text{in}} d_{\text{out}}`$:

| matrix | shape | full | LoRA, $`r = 4`$ |
|---|:-:|--:|--:|
| $`W_{qkv}`$ | 64 × 192 | 12,288 | 1,024 |
| $`W_O`$ | 64 × 64 | 4,096 | 512 |
| $`W_1`$ (up) | 64 × 256 | 16,384 | 1,280 |
| $`W_2`$ (down) | 256 × 64 | 16,384 | 1,280 |
| **per block** | | 49,152 | **4,096** |
| **both blocks** | | 98,304 | **8,192** |

**Initialisation.** $`A`$ is random with entries of variance $`1/d_{\text{in}}`$; $`B = 0`$. So $`\Delta W = 0`$ and the adapted model starts **exactly** equal to the original.

**Gradients**, by §4.3 of [chapter 4](04-backprop-through-the-transformer.md#43-linear-layer) applied to the two extra matrix products, with $`\bar{Y}`$ the incoming gradient:

```math
\bar{B} = s\,(XA)^\top \bar{Y},
\qquad
\bar{A} = s\,X^\top\bigl(\bar{Y} B^\top\bigr),
\qquad
\bar{X} = \bar{Y} W^\top + s\,\bigl(\bar{Y} B^\top\bigr) A^\top
```

exactly the closure `bwd` in [`attach_lora`](../transparent_transformer/efficiency.py). One consequence of $`B = 0`$ at the start: $`\bar{A} = 0`$ on the first step while $`\bar{B} \neq 0`$. **$`B`$ moves first; $`A`$ only starts learning once $`B`$ is non-zero.** `verify.py` confirms this, and that the hand-written $`\bar{A}`$ matches a finite difference.

**Merging.** After training, $`W \leftarrow W + s\,AB`$. The model is again a single matrix per layer: identical outputs, no extra cost when generating.

## 6.2 Quantization: rounding with a scale

**Symmetric per-column quantization** to $`b`$ bits stores each column $`j`$ of $`W`$ as small integers and one scale:

```math
L = 2^{\,b-1} - 1,
\qquad
s_j = \frac{\max_i |W_{ij}|}{L},
\qquad
q_{ij} = \operatorname{round}\!\left(\frac{W_{ij}}{s_j}\right) \in \{-L, \dots, L\},
\qquad
\hat{W}_{ij} = s_j\, q_{ij} .
```

For 8 bits $`L = 127`$; for 4 bits $`L = 7`$ (15 of the 16 codes are used; symmetric schemes leave −8 unused).

**Error bound.** Rounding moves a number by at most half a step, so every weight satisfies

```math
\bigl| \hat{W}_{ij} - W_{ij} \bigr| \le \frac{s_j}{2} .
```

**Typical error.** If the rounding error is spread evenly over $`[-s/2,\ s/2]`$, its mean square is

```math
\mathbb{E}\bigl[e^2\bigr] = \frac{1}{s}\int_{-s/2}^{s/2} e^2\, de = \frac{s^2}{12},
\qquad
\text{RMS error} = \frac{s}{\sqrt{12}} .
```

**Measured on this model's weight matrices** (all of them):

| | worst error / $`s`$ | RMS error, predicted $`s/\sqrt{12}`$ | RMS error, measured | relative to the weights |
|---|:-:|:-:|:-:|:-:|
| 8-bit | 0.500 | 0.000750 | 0.000750 | 0.66% |
| 4-bit | 0.500 | 0.01361 | 0.01324 | 11.6% |

The bound is tight and the uniform model is accurate. At 4 bits it is slightly pessimistic, because many weights are near zero and round to exactly 0. An 11.6% relative error per weight still cost the model almost nothing ([measured](../efficiency/#2--quantization-the-same-model-in-fewer-bits)): independent errors partly cancel when 64 or 256 of them are summed in each output.

**Storage.** $`b`$ bits per weight plus one 16-bit scale per column: for a $`64 \times 256`$ matrix at 4 bits, $`64 \cdot 256 \cdot 4 + 256 \cdot 16 = 69{,}632`$ bits, against $`524{,}288`$ at 32 bits, 7.5 times smaller.

**Grouping.** One scale per group of $`g`$ consecutive inputs instead of per whole column makes $`s`$ track local magnitudes, shrinking the error where weights are small, at the cost of more scales. With columns of only 64 or 256 entries it made no difference here; in large models, with columns of thousands of entries and occasional huge outliers, it matters a great deal.

## 6.3 Check yourself

1. How many LoRA parameters does a $`1024 \times 4096`$ matrix need at rank 8? *($`8 \cdot (1024 + 4096) = 40{,}960`$, against 4,194,304.)*
2. What would happen if both $`A`$ and $`B`$ started at zero? *(Both gradients contain the other matrix as a factor, so both would stay zero forever. One of them must start random; the LoRA paper zeroes $`B`$.)*
3. A column's largest weight is 0.21. What is its 4-bit step size and worst-case error? *($`s = 0.03`$, error ≤ 0.015.)*

<p align="center"><a href="05-alignment-math.md">← 5 · The mathematics of alignment</a> &nbsp;·&nbsp; <a href="README.md">all chapters</a></p>
