<p align="center"><a href="README.md">all chapters</a> &nbsp;·&nbsp; <a href="02-gradient-descent.md"><b>2 · Gradient descent →</b></a> &nbsp;·&nbsp; <a href="../angles/06-mlp.md">🔭 other angles</a></p>

# 1 · The perceptron, exactly

<img src="../assets/math_perceptron.svg" width="100%" alt="The OR perceptron's decision boundary after each of its five mistakes, ending at x1 + x2 = 1">

> **Run it:** the [math lab](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/math.html#perceptron) trains this perceptron one update at a time and shows every number. **Check it:** every result on this page is re-computed by [`math/verify.py`](verify.py).

## 1.1 The model

A perceptron takes an input vector $`\mathbf{x} = (x_1, \dots, x_n) \in \mathbb{R}^n`$, a weight vector $`\mathbf{w} \in \mathbb{R}^n`$ and a bias $`b \in \mathbb{R}`$. It computes the **net input** (the weighted sum) and passes it through a **step function**:

```math
z = \sum_{i=1}^{n} w_i x_i + b = \mathbf{w}^\top \mathbf{x} + b,
\qquad
\hat{y} = \operatorname{step}(z) =
\begin{cases}
1 & \text{if } z \ge 0 \\
0 & \text{if } z < 0
\end{cases}
```

| symbol | meaning | shape |
|---|---|---|
| $`\mathbf{x}`$ | one input, e.g. two pixel values or two logic inputs | $`n`$ |
| $`\mathbf{w}`$ | weights: how strongly each input pushes towards class 1 | $`n`$ |
| $`b`$ | bias: shifts the threshold, independent of the input | scalar |
| $`z`$ | net input, a real number | scalar |
| $`\hat{y}`$ | prediction, 0 or 1 | scalar |

**The bias trick.** Append a constant 1 to every input and the bias to the weights, $`\tilde{\mathbf{x}} = (\mathbf{x}, 1)`$ and $`\tilde{\mathbf{w}} = (\mathbf{w}, b)`$. Then $`z = \tilde{\mathbf{w}}^\top \tilde{\mathbf{x}}`$ and the bias is just one more weight. The proofs below use this form.

## 1.2 The geometry: a perceptron draws one straight line

The **decision boundary** is the set of inputs where the perceptron is undecided:

```math
\{\, \mathbf{x} : \mathbf{w}^\top \mathbf{x} + b = 0 \,\}
```

In two dimensions this is the line $`w_1 x_1 + w_2 x_2 + b = 0`$, i.e. $`x_2 = -\tfrac{w_1}{w_2}x_1 - \tfrac{b}{w_2}`$ when $`w_2 \neq 0`$. Three facts follow directly:

1. **$`\mathbf{w}`$ is perpendicular to the boundary.** For two points $`\mathbf{p}, \mathbf{q}`$ on it, $`\mathbf{w}^\top(\mathbf{p}-\mathbf{q}) = (-b)-(-b) = 0`$.
2. **$`\mathbf{w}`$ points towards class 1**, since moving along $`\mathbf{w}`$ increases $`z`$.
3. **$`z`$ measures distance.** The signed distance from $`\mathbf{x}`$ to the boundary is

```math
d(\mathbf{x}) = \frac{\mathbf{w}^\top \mathbf{x} + b}{\lVert \mathbf{w} \rVert_2}
```

Weights **tilt** the line; the bias **slides** it. Scaling $`(\mathbf{w}, b)`$ by any $`c > 0`$ changes nothing about the predictions.

## 1.3 The learning rule

Given a labelled example $`(\mathbf{x}, y)`$ with $`y \in \{0, 1\}`$, compute the error $`e = y - \hat{y} \in \{-1, 0, +1\}`$ and update:

```math
\boxed{\;
w_i \leftarrow w_i + \eta \,(y - \hat{y})\, x_i,
\qquad
b \leftarrow b + \eta \,(y - \hat{y})
\;}
```

with learning rate $`\eta > 0`$. Read it as three cases:

| case | $`e`$ | update | effect on $`z`$ for this same $`\mathbf{x}`$ |
|---|:-:|---|---|
| correct | 0 | none | none |
| missed a 1 ($`y=1,\ \hat y=0`$) | +1 | $`\tilde{\mathbf{w}} \mathrel{+}= \eta \tilde{\mathbf{x}}`$ | $`z`$ rises by $`\eta \lVert \tilde{\mathbf{x}} \rVert^2`$ |
| false alarm ($`y=0,\ \hat y=1`$) | −1 | $`\tilde{\mathbf{w}} \mathrel{-}= \eta \tilde{\mathbf{x}}`$ | $`z`$ falls by $`\eta \lVert \tilde{\mathbf{x}} \rVert^2`$ |

The last column is the whole idea: $`(\tilde{\mathbf{w}} + \eta \tilde{\mathbf{x}})^\top \tilde{\mathbf{x}} = z + \eta \lVert \tilde{\mathbf{x}} \rVert^2`$, so each mistake moves the boundary towards classifying that example correctly.

**The learning rate does not matter here, which is a theorem, not an accident.** Start from $`\tilde{\mathbf{w}}_0 = \mathbf{0}`$. Every update adds $`\pm \eta \tilde{\mathbf{x}}`$, so after any sequence of updates $`\tilde{\mathbf{w}} = \eta \cdot \mathbf{c}`$ for a vector $`\mathbf{c}`$ that does not depend on $`\eta`$. Then $`\operatorname{sign}(z) = \operatorname{sign}(\eta\, \mathbf{c}^\top \tilde{\mathbf{x}}) = \operatorname{sign}(\mathbf{c}^\top \tilde{\mathbf{x}})`$: **every prediction, and so every mistake, is identical for every $`\eta > 0`$.** `verify.py` trains with η = 0.01, 0.1, 1 and 7.3 and gets the same 5 mistakes each time.

## 1.4 Worked example: learning OR, every number

OR gate: $`(0,0) \to 0`$, $`(0,1) \to 1`$, $`(1,0) \to 1`$, $`(1,1) \to 1`$. Start at $`w_1 = w_2 = b = 0`$, $`\eta = 1`$, visit the four examples in order.

| epoch | $`\mathbf{x}`$ | $`y`$ | $`z = w_1x_1+w_2x_2+b`$ | $`\hat y`$ | $`e`$ | new $`(w_1, w_2)`$ | new $`b`$ |
|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| 1 | (0,0) | 0 | 0 | 1 | **−1** | (0, 0) | −1 |
| 1 | (0,1) | 1 | −1 | 0 | **+1** | (0, 1) | 0 |
| 1 | (1,0) | 1 | 0 | 1 | 0 | (0, 1) | 0 |
| 1 | (1,1) | 1 | 1 | 1 | 0 | (0, 1) | 0 |
| 2 | (0,0) | 0 | 0 | 1 | **−1** | (0, 1) | −1 |
| 2 | (0,1) | 1 | 0 | 1 | 0 | (0, 1) | −1 |
| 2 | (1,0) | 1 | −1 | 0 | **+1** | (1, 1) | 0 |
| 2 | (1,1) | 1 | 2 | 1 | 0 | (1, 1) | 0 |
| 3 | (0,0) | 0 | 0 | 1 | **−1** | (1, 1) | −1 |
| 3 | (0,1) | 1 | 0 | 1 | 0 | (1, 1) | −1 |
| 3 | (1,0) | 1 | 0 | 1 | 0 | (1, 1) | −1 |
| 3 | (1,1) | 1 | 1 | 1 | 0 | (1, 1) | −1 |
| 4 | all four | | −1, 0, 0, 1 | 0, 1, 1, 1 | 0 | (1, 1) | −1 |

**Result:** $`w = (1, 1)`$, $`b = -1`$, boundary $`x_1 + x_2 = 1`$, after **5 mistakes** in 3 epochs (epoch 4 confirms there are none left). Note the tie rule matters: $`z = 0`$ predicts 1, which is why $`(0,0)`$ keeps being misclassified until $`b`$ is negative.

## 1.5 Why it always finishes: the convergence theorem

Write labels as $`y' = 2y - 1 \in \{-1, +1\}`$ and use augmented vectors. The data are **linearly separable with margin $`\gamma > 0`$** if some unit vector $`\mathbf{u}`$ ($`\lVert \mathbf{u} \rVert = 1`$) satisfies $`y'_i\, \mathbf{u}^\top \tilde{\mathbf{x}}_i \ge \gamma`$ for every example. Let $`R = \max_i \lVert \tilde{\mathbf{x}}_i \rVert`$.

> **Theorem (Novikoff, 1962).** Starting from $`\tilde{\mathbf{w}}_0 = \mathbf{0}`$, the perceptron makes at most $`\left(R / \gamma\right)^2`$ mistakes, in any order of presentation.

**Proof.** Let $`\tilde{\mathbf{w}}_k`$ be the weights after $`k`$ mistakes. A mistake on $`(\tilde{\mathbf{x}}, y')`$ means $`y'\, \tilde{\mathbf{w}}_{k-1}^\top \tilde{\mathbf{x}} \le 0`$ (with this repository's tie rule, $`z = 0`$ is a mistake only when $`y' = -1`$, which still satisfies this), and the update is $`\tilde{\mathbf{w}}_k = \tilde{\mathbf{w}}_{k-1} + \eta\, y' \tilde{\mathbf{x}}`$.

*Lower bound, the weights line up with $`\mathbf{u}`$:*

```math
\mathbf{u}^\top \tilde{\mathbf{w}}_k
= \mathbf{u}^\top \tilde{\mathbf{w}}_{k-1} + \eta\, y'\, \mathbf{u}^\top \tilde{\mathbf{x}}
\ \ge\ \mathbf{u}^\top \tilde{\mathbf{w}}_{k-1} + \eta \gamma
\quad\Longrightarrow\quad
\mathbf{u}^\top \tilde{\mathbf{w}}_k \ge k \eta \gamma
```

*Upper bound, the weights grow slowly:*

```math
\lVert \tilde{\mathbf{w}}_k \rVert^2
= \lVert \tilde{\mathbf{w}}_{k-1} \rVert^2
+ \underbrace{2\eta\, y'\, \tilde{\mathbf{w}}_{k-1}^\top \tilde{\mathbf{x}}}_{\le\, 0 \text{ (it was a mistake)}}
+ \eta^2 \lVert \tilde{\mathbf{x}} \rVert^2
\ \le\ \lVert \tilde{\mathbf{w}}_{k-1} \rVert^2 + \eta^2 R^2
\quad\Longrightarrow\quad
\lVert \tilde{\mathbf{w}}_k \rVert \le \sqrt{k}\, \eta R
```

*Combine with Cauchy–Schwarz*, $`\mathbf{u}^\top \tilde{\mathbf{w}}_k \le \lVert \mathbf{u} \rVert \lVert \tilde{\mathbf{w}}_k \rVert = \lVert \tilde{\mathbf{w}}_k \rVert`$:

```math
k \eta \gamma \ \le\ \sqrt{k}\, \eta R
\quad\Longrightarrow\quad
\boxed{\, k \le \left(\frac{R}{\gamma}\right)^{2} \,}
\qquad \blacksquare
```

The $`\eta`$ cancels, consistent with §1.3.

**For OR:** the augmented inputs are $`(0,0,1), (0,1,1), (1,0,1), (1,1,1)`$, so $`R = \sqrt{3}`$. The unit vector $`\mathbf{u} = (2, 2, -1)/3`$ gives margins $`1/3, 1/3, 1/3, 1`$, so $`\gamma = 1/3`$ (a numerical search over a million directions finds nothing larger). The bound is $`(\sqrt{3} / \tfrac13)^2 = 27`$; the actual run made **5**. The bound is a worst case over every ordering, not a prediction.

## 1.6 What one perceptron cannot do: XOR

XOR: $`(0,0) \to 0`$, $`(0,1) \to 1`$, $`(1,0) \to 1`$, $`(1,1) \to 0`$. Suppose some $`w_1, w_2, b`$ worked. The four examples demand

```math
\begin{aligned}
(0,0)\to 0:&\quad b < 0 \\
(1,1)\to 0:&\quad w_1 + w_2 + b < 0 \\
(0,1)\to 1:&\quad w_2 + b \ge 0 \\
(1,0)\to 1:&\quad w_1 + b \ge 0
\end{aligned}
```

Add the last two: $`w_1 + w_2 + 2b \ge 0`$, so $`w_1 + w_2 + b \ge -b > 0`$, contradicting the second line. **No straight line separates XOR**, so $`\gamma`$ does not exist and the theorem gives no guarantee. Run for 100 epochs, the perceptron makes 398 mistakes and never settles.

**Two layers fix it**, with weights you can check by hand:

```math
h_1 = \operatorname{step}(x_1 + x_2 - 0.5)\ \ (\text{OR}),
\qquad
h_2 = \operatorname{step}(x_1 + x_2 - 1.5)\ \ (\text{AND}),
\qquad
\hat{y} = \operatorname{step}(h_1 - h_2 - 0.5)
```

| $`x_1, x_2`$ | $`h_1`$ | $`h_2`$ | $`\hat y`$ |
|:-:|:-:|:-:|:-:|
| 0, 0 | 0 | 0 | 0 |
| 0, 1 | 1 | 0 | 1 |
| 1, 0 | 1 | 0 | 1 |
| 1, 1 | 1 | 1 | 0 |

The hidden layer re-describes the input as "at least one" and "both"; in those coordinates XOR is linearly separable. This is the whole case for hidden layers, and Minsky and Papert's 1969 book made the one-layer limitation famous.

## 1.7 From step to sigmoid: what makes a perceptron trainable by calculus

The step function has derivative 0 everywhere except at 0, where it does not exist, so gradient descent ([chapter 2](02-gradient-descent.md)) gets no signal through it. Replace it with the **sigmoid**:

```math
\sigma(z) = \frac{1}{1 + e^{-z}},
\qquad
\sigma'(z) = \frac{e^{-z}}{(1+e^{-z})^2} = \sigma(z)\,\bigl(1 - \sigma(z)\bigr)
```

(The last step: $`1 - \sigma = \tfrac{e^{-z}}{1+e^{-z}}`$, so $`\sigma(1-\sigma) = \tfrac{e^{-z}}{(1+e^{-z})^2}`$.) The derivative peaks at $`\sigma'(0) = \tfrac14`$ and vanishes for large $`|z|`$: a saturated neuron learns slowly.

With the sigmoid, one layer of $`m`$ neurons is $`\mathbf{a} = \sigma(W\mathbf{x} + \mathbf{b})`$ with $`W \in \mathbb{R}^{m \times n}`$, and a network stacks them:

```math
\mathbf{a}^{(0)} = \mathbf{x},
\qquad
\mathbf{z}^{(\ell)} = W^{(\ell)} \mathbf{a}^{(\ell-1)} + \mathbf{b}^{(\ell)},
\qquad
\mathbf{a}^{(\ell)} = \sigma\!\left(\mathbf{z}^{(\ell)}\right)
```

**The [perceptron page](../perceptron/) network, counted exactly.** A layer from $`n`$ to $`m`$ neurons has $`nm + m`$ parameters, so 784 → 16 → 16 → 10 has

```math
(784 \cdot 16 + 16) + (16 \cdot 16 + 16) + (16 \cdot 10 + 10) = 12{,}560 + 272 + 170 = 13{,}002 .
```

**Inside the transformer** each block has the same structure with two changes: GELU instead of the sigmoid, and $`n = 64 \to m = 256 \to 64`$. Its derivative is in [chapter 4](04-backprop-through-the-transformer.md#44-gelu).

## 1.8 Check yourself

1. Why does $`(0,0)`$ get misclassified three times in §1.4? *(The tie rule: $`z = 0`$ predicts 1. It stops only once $`b < 0`$.)*
2. Prove that AND, $`(1,1) \to 1`$ only, is linearly separable by giving $`w_1, w_2, b`$. *(e.g. $`w = (1,1),\ b = -1.5`$.)*
3. In the convergence proof, which line uses the fact that the example was a mistake? *(The middle term of the norm expansion is $`\le 0`$.)*
4. Doubling every input doubles $`R`$ and $`\gamma`$. What happens to the bound? *(Nothing: it depends only on the ratio.)*

<p align="center"><a href="README.md">all chapters</a> &nbsp;·&nbsp; <a href="02-gradient-descent.md"><b>2 · Gradient descent →</b></a></p>
