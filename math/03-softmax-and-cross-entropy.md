<p align="center"><a href="02-gradient-descent.md">← 2 · Gradient descent</a> &nbsp;·&nbsp; <a href="README.md">all chapters</a> &nbsp;·&nbsp; <a href="04-backprop-through-the-transformer.md"><b>4 · Backpropagation through the transformer →</b></a> &nbsp;·&nbsp; <a href="../angles/04-softmax-and-temperature.md">🔭 other angles</a></p>

# 3 · Softmax, cross-entropy and sampling

> **Run it:** the [math lab](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/math.html#softmax) has sliders for the scores and the temperature, and shows the probabilities, the loss and its gradient live. **Code:** [`loss.py`](../transparent_transformer/loss.py), [`sampling.py`](../transparent_transformer/sampling.py).

## 3.1 Softmax turns scores into probabilities

The model's last layer produces one real number per vocabulary entry, the **logits** $`\mathbf{z} \in \mathbb{R}^{V}`$ (here $`V = 768`$). Softmax turns them into a probability distribution:

```math
p_i = \operatorname{softmax}(\mathbf{z})_i = \frac{e^{z_i}}{\sum_{j=1}^{V} e^{z_j}},
\qquad p_i > 0,\quad \sum_i p_i = 1 .
```

**Shift invariance.** For any constant $`c`$, $`\operatorname{softmax}(\mathbf{z} - c) = \operatorname{softmax}(\mathbf{z})`$, because $`e^{-c}`$ cancels top and bottom. Only differences between logits matter.

**Numerical stability.** $`e^{z}`$ overflows 64-bit floats for $`z > 709`$. So the code subtracts the maximum first, making every exponent $`\le 0`$, and computes the log-probabilities as

```math
\log p_i = (z_i - m) - \log \sum_j e^{\,z_j - m},
\qquad m = \max_j z_j
```

which is exactly [`log_softmax`](../transparent_transformer/loss.py): `z = logits - logits.max(...)`, then `z - np.log(np.exp(z).sum(...))`. The second term is the **log-sum-exp**.

**Worked example.** $`\mathbf{z} = (2.0,\ 1.0,\ 0.1)`$:

```math
e^{\mathbf{z}} = (7.389,\ 2.718,\ 1.105),\quad \textstyle\sum = 11.212,
\quad \mathbf{p} = (0.659,\ 0.242,\ 0.099) .
```

## 3.2 The softmax Jacobian

How does $`p_i`$ change when $`z_j`$ changes? Write $`S = \sum_k e^{z_k}`$. By the quotient rule,

```math
\frac{\partial p_i}{\partial z_j}
= \frac{\delta_{ij}\, e^{z_i} S - e^{z_i} e^{z_j}}{S^2}
= p_i\,(\delta_{ij} - p_j),
\qquad
\delta_{ij} = \begin{cases} 1 & i = j \\ 0 & i \ne j \end{cases}
```

As a matrix, $`J = \operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top`$. Backpropagation never builds $`J`$; it only needs $`J`$ times an incoming gradient $`\mathbf{d} = \partial L / \partial \mathbf{p}`$:

```math
\frac{\partial L}{\partial \mathbf{z}} = J^\top \mathbf{d} = \mathbf{p} \odot \bigl(\mathbf{d} - (\mathbf{d}^\top \mathbf{p})\,\mathbf{1}\bigr)
```

"each entry's gradient, minus the probability-weighted average gradient, times its probability." This is the line `dscores = w * (dweights - (dweights * w).sum(axis=-1, keepdims=True))` in [`attention.py`](../transparent_transformer/attention.py), see [chapter 4](04-backprop-through-the-transformer.md#46-attention).

## 3.3 Cross-entropy, and what its values mean

Training asks the model to give high probability to the token that actually came next, $`y`$. The loss for one position is the **cross-entropy** between the one-hot target $`\mathbf{e}_y`$ and $`\mathbf{p}`$:

```math
\ell = -\sum_i (\mathbf{e}_y)_i \log p_i = -\log p_y = -z_y + \log \sum_j e^{z_j} .
```

| loss | meaning |
|---|---|
| 0 | certain and correct, $`p_y = 1`$ |
| $`\ln 2 = 0.693`$ | coin-flip confidence in the right answer |
| $`\ln V = \ln 768 = 6.644`$ | **uniform guessing** over all 768 tokens: where an untrained model starts (the shipped run began at 6.666) |
| $`\infty`$ | certain and wrong, $`p_y \to 0`$ |

**Perplexity** $`= e^{\ell}`$ is the effective number of tokens the model is choosing between. The trained model's validation loss 0.398 is perplexity $`e^{0.398} = 1.49`$: on its synthetic weather text it is usually down to one or two candidates.

## 3.4 The gradient: probabilities minus the answer

Differentiate $`\ell = -z_y + \log \sum_j e^{z_j}`$ with respect to $`z_k`$:

```math
\frac{\partial \ell}{\partial z_k} = -\delta_{ky} + \frac{e^{z_k}}{\sum_j e^{z_j}} = p_k - \delta_{ky}
\qquad\Longrightarrow\qquad
\boxed{\;\frac{\partial \ell}{\partial \mathbf{z}} = \mathbf{p} - \mathbf{e}_y\;}
```

Two properties to notice:

- **It sums to zero**, $`\sum_k (p_k - \delta_{ky}) = 1 - 1 = 0`$: what the correct token gains, the others lose.
- **It is bounded**, each entry in $`[-1, 1]`$, however confident or wrong the model is. Combining softmax and cross-entropy before differentiating avoids the huge values that $`\partial(-\log p)/\partial p = -1/p`$ alone would produce.

**Worked example**, the scores above with correct answer $`y = 1`$ (the first token): $`\ell = -\log 0.659 = 0.417`$ and

```math
\frac{\partial \ell}{\partial \mathbf{z}} = (0.659 - 1,\ 0.242,\ 0.099) = (-0.341,\ 0.242,\ 0.099) .
```

Gradient descent subtracts this, raising the correct score and lowering the others in proportion to the probability wasted on them.

## 3.5 Averaging over a batch, with a mask

A batch has $`B`$ sequences of $`T`$ positions. In pretraining every position counts; in supervised fine-tuning ([stage 8](../stages/08_alignment/)) only the answer tokens do. With a mask $`m_{bt} \in \{0, 1\}`$, [`cross_entropy`](../transparent_transformer/loss.py) computes

```math
L = \frac{1}{n} \sum_{b,t} m_{bt}\, \ell_{bt},
\qquad n = \max\Bigl(\sum_{b,t} m_{bt},\ 1\Bigr),
\qquad
\frac{\partial L}{\partial \mathbf{z}_{bt}} = \frac{m_{bt}}{n}\,\bigl(\mathbf{p}_{bt} - \mathbf{e}_{y_{bt}}\bigr) .
```

Masked positions get exactly zero gradient; the $`\max(\cdot, 1)`$ only guards against an empty mask.

## 3.6 The sigmoid is a two-way softmax

With two classes and logits $`(z, 0)`$: $`\operatorname{softmax}(z, 0)_1 = \tfrac{e^z}{e^z + 1} = \tfrac{1}{1 + e^{-z}} = \sigma(z)`$. So **binary cross-entropy** $`\ell = -[y \log \sigma(z) + (1-y)\log(1 - \sigma(z))]`$ has gradient $`\partial \ell / \partial z = \sigma(z) - y`$, the same "prediction minus answer". This is the loss of logistic regression, of the [perceptron page](../perceptron/)'s sigmoid output in spirit, and of the reward model in [chapter 5](05-alignment-math.md#53-the-reward-model-bradleyterry).

## 3.7 Sampling: temperature, top-k, top-p, exactly as coded

[`sample_next`](../transparent_transformer/sampling.py) applies three steps, in this order:

**1. Temperature** $`\tau > 0`$ divides the logits: $`p_i(\tau) = \operatorname{softmax}(\mathbf{z}/\tau)_i`$. As $`\tau \to 0`$ all mass goes to the largest logit; as $`\tau \to \infty`$ the distribution becomes uniform. $`\tau \le 0`$ in the code means **greedy**: take $`\arg\max_i z_i`$. Uncertainty is measured by the **entropy** $`H(\mathbf{p}) = -\sum_i p_i \log p_i`$, between 0 (certain) and $`\log V`$ (uniform):

| $`\tau`$ | $`\mathbf{p}`$ for $`\mathbf{z} = (2, 1, 0.1)`$ | entropy $`H`$ |
|:-:|:-:|:-:|
| 0.5 | (0.864, 0.117, 0.019) | 0.454 |
| 1 | (0.659, 0.242, 0.099) | 0.847 |
| 2 | (0.502, 0.304, 0.194) | 1.026 (the maximum is $`\ln 3 = 1.099`$) |

**2. Top-k** keeps tokens whose scaled logit is at least the $`k`$-th largest: $`\mathcal{K} = \{ i : z_i/\tau \ge (z/\tau)_{(k)} \}`$. Ties at the boundary can keep more than $`k`$.

**3. Top-p (nucleus).** Renormalise over $`\mathcal{K}`$, sort the probabilities in decreasing order $`p_{(1)} \ge p_{(2)} \ge \dots`$, and keep the **smallest prefix whose sum reaches $`p`$**:

```math
\mathcal{N} = \{ (1), \dots, (n) \},
\qquad
n = \min\Bigl\{ n' : \textstyle\sum_{r=1}^{n'} p_{(r)} \ge p \Bigr\} .
```

Finally, sample from the survivors, renormalised: $`p'_i = p_i / \sum_{j \in \mathcal{K} \cap \mathcal{N}} p_j`$.

**Worked example**, $`\mathbf{z} = (3.0, 2.5, 1.0, 0.5, -1.0)`$, $`\tau = 1`$, $`k = 3`$, $`p = 0.9`$:

| step | distribution |
|---|---|
| softmax | (0.543, 0.329, 0.074, 0.045, 0.010) |
| top-3, renormalised | (0.574, 0.348, 0.078, 0, 0) |
| cumulative | 0.574, **0.922** ≥ 0.9, so $`n = 2`$ |
| final | (0.623, 0.377, 0, 0, 0) |

The defaults used for the classroom traces are $`\tau = 0.7`$, $`k = 20`$, $`p = 0.95`$.

## 3.8 Check yourself

1. Add 100 to every logit. What happens to the probabilities and the loss? *(Nothing: shift invariance.)*
2. A model gives the correct token probability 0.25. What is its loss and its gradient on that token's logit? *($`\ln 4 = 1.386`$; $`0.25 - 1 = -0.75`$.)*
3. Why can the entries of $`\partial \ell / \partial \mathbf{z}`$ never exceed 1 in size? *(They are probabilities minus 0 or 1.)*
4. With $`k = 1`$, what does sampling become, whatever $`\tau`$ is? *(Greedy, barring ties.)*

<p align="center"><a href="02-gradient-descent.md">← 2 · Gradient descent</a> &nbsp;·&nbsp; <a href="README.md">all chapters</a> &nbsp;·&nbsp; <a href="04-backprop-through-the-transformer.md"><b>4 · Backpropagation through the transformer →</b></a></p>
