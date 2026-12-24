<p align="center"><a href="03-softmax-and-cross-entropy.md">← 3 · Softmax and cross-entropy</a> &nbsp;·&nbsp; <a href="README.md">all chapters</a> &nbsp;·&nbsp; <a href="05-alignment-math.md"><b>5 · The mathematics of alignment →</b></a> &nbsp;·&nbsp; <a href="../angles/09-backpropagation.md">🔭 other angles</a></p>

# 4 · Backpropagation through the transformer, every layer

> Every formula here is implemented by hand in [`transparent_transformer/`](../transparent_transformer/), and [`math/verify.py`](verify.py) compares each one with a finite-difference estimate. The stage-level story is in [stage 7](../stages/07_backpropagation/).

## 4.1 The forward pass as equations

For one sequence of $`T`$ tokens (the batch dimension just repeats everything):

| symbol | meaning | here |
|---|---|:-:|
| $`V`$ | vocabulary size | 768 |
| $`C`$ | context length (maximum $`T`$) | 64 |
| $`d`$ | vector width, `d_model` | 64 |
| $`H`$, $`d_h = d/H`$ | attention heads, width per head | 4, 16 |
| $`d_{ff}`$ | perceptron (MLP) hidden width | 256 |
| $`N_L`$ | blocks | 2 |

```math
\begin{aligned}
X^{(0)} &= E_{\text{tok}}[\,\text{ids}\,] + E_{\text{pos}}[\,0{:}T\,]
&& T \times d \quad\text{(embedding: table lookups)}\\[2pt]
\tilde X^{(\ell)} &= X^{(\ell-1)} + \operatorname{Attn}\!\bigl(\operatorname{LN}_1(X^{(\ell-1)})\bigr)
&& \text{(residual 1)}\\
X^{(\ell)} &= \tilde X^{(\ell)} + \operatorname{MLP}\!\bigl(\operatorname{LN}_2(\tilde X^{(\ell)})\bigr)
&& \text{(residual 2)},\ \ \ell = 1, \dots, N_L\\[2pt]
Z &= \operatorname{LN}_f\!\bigl(X^{(N_L)}\bigr)\, E_{\text{tok}}^{\top}
&& T \times V \quad\text{(tied output layer: no separate matrix)}
\end{aligned}
```

with $`\operatorname{MLP}(U) = \operatorname{GELU}(U W_1 + \mathbf{b}_1)\, W_2 + \mathbf{b}_2`$. Normalising **before** each sub-layer ("pre-norm", as in GPT-2) keeps the residual path itself untouched. The loss is the cross-entropy of [chapter 3](03-softmax-and-cross-entropy.md) on each row of $`Z`$.

## 4.2 Backpropagation is the chain rule, organised

Write $`\bar{Y} = \partial L / \partial Y`$ (same shape as $`Y`$) for the gradient of the final loss with respect to any intermediate value $`Y`$. If $`Y = f(X, \theta)`$, the chain rule gives

```math
\bar{X} = \left(\frac{\partial Y}{\partial X}\right)^{\!\top} \bar{Y},
\qquad
\bar{\theta} = \left(\frac{\partial Y}{\partial \theta}\right)^{\!\top} \bar{Y} .
```

These are **vector–Jacobian products**: each layer receives $`\bar{Y}`$ from above and must return $`\bar{X}`$ (to pass further down) and $`\bar{\theta}`$ (to store). Nobody forms a Jacobian matrix; each layer has a short closed-form rule. Starting from $`\bar{Z} = \tfrac{1}{n}(\mathbf{P} - \mathbf{E}_y)`$ ([chapter 3](03-softmax-and-cross-entropy.md#35-averaging-over-a-batch-with-a-mask)) and calling every layer's `backward` in reverse order yields all 153,344 gradients from a single backward pass.

## 4.3 Linear layer

$`Y = XW + \mathbf{b}`$ with $`X \in \mathbb{R}^{N \times n}`$ ($`N`$ rows, e.g. all $`B \cdot T`$ token positions), $`W \in \mathbb{R}^{n \times m}`$. In indices, $`Y_{ik} = \sum_j X_{ij} W_{jk} + b_k`$, so $`\partial Y_{ik} / \partial W_{jk} = X_{ij}`$ and

```math
\boxed{\;
\bar{W} = X^\top \bar{Y},
\qquad
\bar{\mathbf{b}} = \sum_{i=1}^{N} \bar{Y}_{i,:},
\qquad
\bar{X} = \bar{Y}\, W^\top
\;}
```

[`Linear.backward`](../transparent_transformer/layers.py): `x2.T @ d2`, `d2.sum(axis=0)`, `dout @ W.T`. Note $`\bar{W}`$ **sums over every token position**: one weight matrix is shared by all positions, so all of them contribute to its gradient.

## 4.4 GELU

The perceptron layers use the Gaussian Error Linear Unit, $`\operatorname{GELU}(x) = x\,\Phi(x)`$ where $`\Phi`$ is the standard normal cumulative distribution, in its standard tanh approximation (Hendrycks and Gimpel, 2016):

```math
\operatorname{GELU}(x) \approx \tfrac12\, x\,\bigl(1 + t\bigr),
\qquad
t = \tanh\!\Bigl(a\,(x + c\,x^3)\Bigr),
\qquad a = \sqrt{2/\pi},\ c = 0.044715 .
```

By the product rule and $`\tfrac{d}{du}\tanh u = 1 - \tanh^2 u`$:

```math
\boxed{\;
\frac{d\,\operatorname{GELU}}{dx} = \tfrac12 (1 + t) + \tfrac12\, x\,(1 - t^2)\, a\,(1 + 3c\,x^2)
\;}
```

term for term the expression `dy` in [`GELU.backward`](../transparent_transformer/layers.py). Unlike ReLU it is smooth everywhere and lets slightly negative values through ($`\operatorname{GELU}(-1) \approx -0.159`$).

## 4.5 Layer normalisation

For one token vector $`\mathbf{x} \in \mathbb{R}^n`$ (here $`n = d = 64`$):

```math
\mu = \frac1n \sum_i x_i,
\qquad
\sigma^2 = \frac1n \sum_i (x_i - \mu)^2,
\qquad
s = \sqrt{\sigma^2 + \epsilon},
\qquad
\hat{x}_i = \frac{x_i - \mu}{s},
\qquad
y_i = g_i\, \hat{x}_i + b_i
```

with $`\epsilon = 10^{-5}`$ and the **biased** variance (divide by $`n`$, NumPy's default). Gain $`\mathbf{g}`$ and bias $`\mathbf{b}`$ are learned.

**Parameter gradients** are immediate: $`\bar{\mathbf{g}} = \sum_{\text{tokens}} \bar{\mathbf{y}} \odot \hat{\mathbf{x}}`$, $`\bar{\mathbf{b}} = \sum_{\text{tokens}} \bar{\mathbf{y}}`$. Let $`\bar{\hat{\mathbf{x}}} = \bar{\mathbf{y}} \odot \mathbf{g}`$.

**The input gradient** needs the derivatives of $`\mu`$ and $`s`$. Since $`\partial \mu / \partial x_j = 1/n`$ and $`\sum_k (x_k - \mu) = 0`$,

```math
\frac{\partial \sigma^2}{\partial x_j} = \frac{2}{n}(x_j - \mu),
\qquad
\frac{\partial s}{\partial x_j} = \frac{1}{2s}\cdot\frac{2}{n}(x_j - \mu) = \frac{\hat{x}_j}{n} .
```

Then, by the quotient rule,

```math
\frac{\partial \hat{x}_i}{\partial x_j}
= \frac{(\delta_{ij} - \tfrac1n)\, s - (x_i - \mu)\, \tfrac{\hat{x}_j}{n}}{s^2}
= \frac{1}{s}\left(\delta_{ij} - \frac{1}{n} - \frac{\hat{x}_i \hat{x}_j}{n}\right).
```

Contracting with $`\bar{\hat{\mathbf{x}}}`$ gives the compact form the code uses:

```math
\boxed{\;
\bar{x}_j = \frac{1}{s}\left(\bar{\hat{x}}_j \;-\; \frac1n \sum_i \bar{\hat{x}}_i \;-\; \hat{x}_j \cdot \frac1n \sum_i \bar{\hat{x}}_i\, \hat{x}_i\right)
\;}
```

i.e. `(dxhat - dxhat.mean() - xhat * (dxhat * xhat).mean()) / std` in [`LayerNorm.backward`](../transparent_transformer/layers.py). The two subtracted terms remove the components that normalisation erases anyway: a uniform shift and a change of scale. Consequently $`\sum_j \bar{x}_j = 0`$ always.

## 4.6 Attention

**Forward**, per head $`h`$ (with $`A = \operatorname{LN}_1(X)`$, $`T \times d`$):

```math
\begin{aligned}
[\,Q\ \ K\ \ V\,] &= A\, W_{qkv} + \mathbf{b}_{qkv} && W_{qkv} \in \mathbb{R}^{d \times 3d},\ \text{then split into } H \text{ heads of width } d_h\\
S_h &= \frac{Q_h K_h^\top}{\sqrt{d_h}} + M, && M_{ij} = \begin{cases} 0 & j \le i \\ -10^{9} & j > i \ \ (\text{the future}) \end{cases}\\
P_h &= \operatorname{softmax}_{\text{row}}(S_h) && T \times T,\ \text{each row sums to } 1\\
O_h &= P_h V_h && T \times d_h\\
\operatorname{Attn}(A) &= [\,O_1 \cdots O_H\,]\, W_O + \mathbf{b}_O && \text{concatenate heads, project}
\end{aligned}
```

**Why divide by $`\sqrt{d_h}`$.** If the entries of a query $`\mathbf{q}`$ and key $`\mathbf{k}`$ are independent with mean 0 and variance 1, then $`\operatorname{Var}(\mathbf{q}^\top \mathbf{k}) = \sum_{i=1}^{d_h} \operatorname{Var}(q_i k_i) = d_h`$. Unscaled scores would have standard deviation $`\sqrt{d_h} = 4`$ here, pushing the softmax into saturation, where (by the Jacobian in [chapter 3](03-softmax-and-cross-entropy.md#32-the-softmax-jacobian)) $`p_i(1 - p_i) \approx 0`$ and gradients vanish. Dividing restores variance 1. `verify.py` checks this by simulation.

**The mask.** $`e^{-10^9}`$ underflows to exactly 0, so future positions receive exactly zero weight and, below, exactly zero gradient.

**Backward**, given $`\bar{O}_h`$ (from the projection's linear backward, split into heads):

```math
\boxed{\;
\begin{aligned}
\bar{V}_h &= P_h^\top \bar{O}_h, \qquad \bar{P}_h = \bar{O}_h V_h^\top\\
\bar{S}_h &= P_h \odot \Bigl(\bar{P}_h - \operatorname{rowsum}\bigl(\bar{P}_h \odot P_h\bigr)\Bigr) \quad (\text{softmax, row by row})\\
\bar{Q}_h &= \frac{\bar{S}_h K_h}{\sqrt{d_h}}, \qquad \bar{K}_h = \frac{\bar{S}_h^\top Q_h}{\sqrt{d_h}}
\end{aligned}
\;}
```

The first line is §4.3 for a product of matrices; the second is the softmax vector–Jacobian product of [chapter 3](03-softmax-and-cross-entropy.md#32-the-softmax-jacobian) applied to each row; the third differentiates $`S = QK^\top / \sqrt{d_h}`$ with respect to each factor. Then $`[\bar Q\ \bar K\ \bar V]`$ are glued back together and passed through the $`W_{qkv}`$ linear backward. These are the lines `dv = w.T @ dout`, `dweights = dout @ v.T`, `dscores = w * (...)`, `/ np.sqrt(hd)`, `dq = dscores @ k`, `dk = dscores.T @ q` in [`attention.py`](../transparent_transformer/attention.py).

**Cost.** The two products $`QK^\top`$ and $`PV`$ each take about $`2 T^2 d`$ operations per layer: quadratic in the context length. That cost is what [frame 7](../understand/7-beyond-the-transformer.md)'s state space models avoid.

## 4.7 Residual connections: a gradient highway

$`\tilde{X} = X + F(X)`$ has Jacobian $`I + \partial F / \partial X`$, so

```math
\bar{X} = \bar{\tilde{X}} + \left(\frac{\partial F}{\partial X}\right)^{\!\top} \bar{\tilde{X}} .
```

The gradient reaches the earlier layer **twice**: once untouched along the identity path, once through the sub-layer. Even if a sub-layer's Jacobian is tiny, the identity path delivers the full signal. In code: `dx = dout + self.ln2.backward(self.mlp.backward(dout))` in [`Block.backward`](../transparent_transformer/transformer.py), then the same for attention.

## 4.8 Embedding and weight tying

**Embedding lookup.** $`X^{(0)}_{t,:} = E_{\text{tok}}[\text{id}_t, :] + E_{\text{pos}}[t, :]`$ selects rows, so only selected rows get gradient, and a token appearing several times collects the sum:

```math
\bar{E}_{\text{tok}}[v, :] = \sum_{t\,:\,\text{id}_t = v} \bar{X}^{(0)}_{t,:},
\qquad
\bar{E}_{\text{pos}}[t, :] = \sum_{\text{batch}} \bar{X}^{(0)}_{t,:} .
```

That is `np.add.at(dtok, ids, dout)` in [`embedding.py`](../transparent_transformer/embedding.py): a scatter-add, not an assignment, because repeats must accumulate.

**Weight tying.** The output layer reuses the token table: $`Z = H E_{\text{tok}}^\top`$ with $`H = \operatorname{LN}_f(X^{(N_L)})`$. Differentiating with respect to $`E_{\text{tok}}`$ gives a second contribution, and both are added:

```math
\bar{E}_{\text{tok}} = \underbrace{\bar{Z}^\top H}_{\text{output layer}} \;+\; \underbrace{\text{scatter-add above}}_{\text{input layer}},
\qquad
\bar{H} = \bar{Z}\, E_{\text{tok}} .
```

[`GPT.backward`](../transparent_transformer/transformer.py): `dW_head = dlogits.T @ h`, then `self.embed.grads["tok"] += dW_head`.

## 4.9 Counting the parameters exactly

| part | formula | here |
|---|---|--:|
| token table | $`V d`$ | 49,152 |
| position table | $`C d`$ | 4,096 |
| per block: two LayerNorms | $`2 \cdot 2d`$ | 256 |
| per block: $`W_{qkv}, \mathbf{b}_{qkv}`$ | $`3d^2 + 3d`$ | 12,480 |
| per block: $`W_O, \mathbf{b}_O`$ | $`d^2 + d`$ | 4,160 |
| per block: $`W_1, \mathbf{b}_1, W_2, \mathbf{b}_2`$ | $`2 d\, d_{ff} + d_{ff} + d`$ | 33,088 |
| **per block** | | **49,984** |
| final LayerNorm | $`2d`$ | 128 |
| output layer | 0 (tied) | 0 |
| **total** | $`Vd + Cd + N_L(\dots) + 2d`$ | **153,344** |

The same formula with GPT-2 small's sizes ($`V = 50{,}257`$, $`C = 1{,}024`$, $`d = 768`$, $`N_L = 12`$, $`d_{ff} = 3{,}072`$) gives 124,439,808, its published size ([parameters explorer](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/parameters.html)).

## 4.10 How much computation: the "6 × parameters" rule

In the forward pass each weight is used in one multiply and one add per token: **2 operations per parameter per token**. The backward pass needs, for each weight, its share of $`\bar{X} = \bar{Y} W^\top`$ and of $`\bar{W} = X^\top \bar{Y}`$: **4 more**. So training costs about

```math
\text{FLOPs} \approx 6 \times \text{parameters} \times \text{training tokens}
```

plus the attention terms of §4.6, which this rule leaves out and which are small when $`T \ll d`$. It is the formula behind the training-cost column of the parameters explorer.

## 4.11 Checking the calculus: finite differences

For any single parameter $`\theta`$, the central difference

```math
\frac{L(\theta + h) - L(\theta - h)}{2h} = \frac{\partial L}{\partial \theta} + O(h^2)
```

needs two forward passes per parameter, against backpropagation's one backward pass for all of them, but it is an independent check. [`tests/test_gradients.py`](../tests/test_gradients.py) and [`math/verify.py`](verify.py) compare the two for parameters of every type: embedding rows, attention, perceptron, LayerNorm gains. A wrong sign, a missing transpose or a forgotten $`1/\sqrt{d_h}`$ shows up immediately as a large relative error. On the shipped model, with float32 weights, the worst relative errors range from $`5 \times 10^{-7}`$ (final LayerNorm bias) to $`1 \times 10^{-4}`$ (position table); in float64 the attention and LayerNorm checks agree to $`10^{-9}`$ and $`10^{-11}`$.

## 4.12 Check yourself

1. Why does $`\bar{W} = X^\top \bar{Y}`$ sum over token positions? *(The same $`W`$ is applied at every position.)*
2. What is $`\sum_j \bar{x}_j`$ after a LayerNorm backward, and why? *(0: shifting all inputs equally does not change $`\hat{\mathbf{x}}`$.)*
3. What gradient does a masked (future) attention score receive? *(Exactly 0: its weight $`P_{ij}`$ is 0, and $`\bar{S} = P \odot (\dots)`$.)*
4. If the residual connection were removed, which term of §4.7 would disappear? *(The identity term $`\bar{\tilde{X}}`$.)*

<p align="center"><a href="03-softmax-and-cross-entropy.md">← 3 · Softmax and cross-entropy</a> &nbsp;·&nbsp; <a href="README.md">all chapters</a> &nbsp;·&nbsp; <a href="05-alignment-math.md"><b>5 · The mathematics of alignment →</b></a></p>
