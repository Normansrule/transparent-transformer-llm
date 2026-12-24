<p align="center"><a href="01-perceptron.md">← 1 · The perceptron</a> &nbsp;·&nbsp; <a href="README.md">all chapters</a> &nbsp;·&nbsp; <a href="03-softmax-and-cross-entropy.md"><b>3 · Softmax and cross-entropy →</b></a> &nbsp;·&nbsp; <a href="../angles/08-gradient-descent.md">🔭 other angles</a></p>

# 2 · Gradient descent, and the optimizer this model actually uses

<img src="../assets/math_descent.svg" width="100%" alt="Three optimizers on a valley with condition number 20: tuned momentum converges fastest, plain gradient descent zig-zags, Adam is slowest">

> **See it in 3D:** the [🧊 3D lab](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/3d.html#descent) puts the same optimizers on surfaces you can orbit, with the gradient arrow, the tangent plane and the contour drawn at any point you click, and shows [this model's real loss landscape](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/3d.html#landscape).
>
> **Run it:** the [math lab](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/math.html#descent) races six optimizers across the same loss surface. **Check it:** [`math/verify.py`](verify.py) reproduces every claim below, including one Adam step of [`optimizer.py`](../transparent_transformer/optimizer.py) by hand.

## 2.1 The update rule, and why it points downhill

<a href="https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/3d.html#descent"><img src="../assets/descent3d.gif" width="100%" alt="Gradient descent, momentum and Adam on a 3D valley-shaped loss surface"></a>

Training minimises a loss $`L(\boldsymbol{\theta})`$ over all parameters $`\boldsymbol{\theta}`$ (153,344 numbers here). Gradient descent repeats

```math
\boxed{\;\boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t - \eta\, \nabla L(\boldsymbol{\theta}_t)\;}
\qquad
\nabla L = \left(\frac{\partial L}{\partial \theta_1}, \dots, \frac{\partial L}{\partial \theta_P}\right)
```

**Why the negative gradient is the steepest way down.** For a small step $`\boldsymbol{\Delta}`$, the first-order Taylor expansion is

```math
L(\boldsymbol{\theta} + \boldsymbol{\Delta}) \approx L(\boldsymbol{\theta}) + \nabla L(\boldsymbol{\theta})^\top \boldsymbol{\Delta} .
```

Among all steps of length $`\lVert \boldsymbol{\Delta} \rVert = \varepsilon`$, Cauchy–Schwarz gives $`\nabla L^\top \boldsymbol{\Delta} \ge -\lVert \nabla L \rVert\, \varepsilon`$, with equality exactly when $`\boldsymbol{\Delta} = -\varepsilon\, \nabla L / \lVert \nabla L \rVert`$. So $`-\nabla L`$ is the direction of fastest first-order decrease, and the decrease per unit step is $`\lVert \nabla L \rVert`$.

## 2.2 How big a step is safe: the descent lemma

Call $`L`$ **$`\beta`$-smooth** if its gradient changes at most linearly: $`\lVert \nabla L(\mathbf{a}) - \nabla L(\mathbf{b}) \rVert \le \beta \lVert \mathbf{a} - \mathbf{b} \rVert`$. Then $`L`$ lies below a parabola:

```math
L(\mathbf{b}) \le L(\mathbf{a}) + \nabla L(\mathbf{a})^\top (\mathbf{b} - \mathbf{a}) + \tfrac{\beta}{2} \lVert \mathbf{b} - \mathbf{a} \rVert^2 .
```

Put $`\mathbf{b} = \mathbf{a} - \eta\, \mathbf{g}`$ with $`\mathbf{g} = \nabla L(\mathbf{a})`$:

```math
L(\boldsymbol{\theta}_{t+1}) \le L(\boldsymbol{\theta}_t) - \eta \left(1 - \frac{\beta \eta}{2}\right) \lVert \mathbf{g} \rVert^2 .
```

- **Guaranteed progress** whenever $`0 < \eta < 2/\beta`$.
- **The best guaranteed step** is $`\eta = 1/\beta`$, which lowers the loss by at least $`\lVert \mathbf{g} \rVert^2 / (2\beta)`$.
- **Too big a step** can increase the loss: no guarantee holds beyond $`2/\beta`$.

## 2.3 The exact story on a quadratic bowl

Near a minimum, any smooth loss looks like a quadratic $`L(\mathbf{w}) = \tfrac12 \mathbf{w}^\top A \mathbf{w}`$ with $`A`$ symmetric positive definite (its Hessian). Then $`\nabla L = A\mathbf{w}`$ and

```math
\mathbf{w}_{t+1} = (I - \eta A)\, \mathbf{w}_t .
```

Diagonalise $`A = Q \Lambda Q^\top`$ and use coordinates $`\mathbf{c} = Q^\top \mathbf{w}`$. Each eigen-direction evolves on its own:

```math
c_i^{(t)} = (1 - \eta \lambda_i)^{t}\, c_i^{(0)} .
```

So gradient descent **converges if and only if** $`|1 - \eta\lambda_i| < 1`$ for every $`i`$, i.e. $`\boxed{0 < \eta < 2/\lambda_{\max}}`$ (here $`\beta = \lambda_{\max}`$, matching §2.2). The slowest direction sets the pace. Choosing $`\eta`$ to balance the two extremes, $`1 - \eta\lambda_{\min} = -(1 - \eta\lambda_{\max})`$, gives

```math
\eta^\star = \frac{2}{\lambda_{\min} + \lambda_{\max}},
\qquad
\text{error shrinks by } \frac{\kappa - 1}{\kappa + 1} \text{ per step},
\qquad
\kappa = \frac{\lambda_{\max}}{\lambda_{\min}} \ (\text{the condition number}).
```

**Worked example**, $`A = \operatorname{diag}(1, 10)`$, so $`\kappa = 10`$:

| | value |
|---|---|
| largest stable step $`2/\lambda_{\max}`$ | 0.2 |
| best fixed step $`\eta^\star = 2/11`$ | 0.1818 |
| contraction per step $`9/11`$ | 0.818 |
| steps to shrink the error 1000× | $`\ln 1000 / \ln(11/9) \approx 34.4`$ |
| at $`\eta = 0.21`$ (just too big) | the $`\lambda = 10`$ direction grows by $`\lvert 1 - 2.1 \rvert = 1.1`$ per step: divergence |

A badly conditioned bowl, a long thin valley, is slow because one step size must suit both the steep and the shallow directions. Every method below attacks that problem.

## 2.4 Batch, stochastic and mini-batch

The loss is an average over training examples, $`L(\boldsymbol\theta) = \frac{1}{N}\sum_{i=1}^N \ell_i(\boldsymbol\theta)`$. Using all $`N`$ every step (**batch** gradient descent) is exact but expensive. **Mini-batch** gradient descent averages a random batch $`\mathcal{B}`$ of size $`B`$:

```math
\mathbf{g}_{\mathcal{B}} = \frac{1}{B} \sum_{i \in \mathcal{B}} \nabla \ell_i(\boldsymbol\theta),
\qquad
\mathbb{E}\left[\mathbf{g}_{\mathcal{B}}\right] = \nabla L(\boldsymbol\theta),
\qquad
\operatorname{Cov}\left[\mathbf{g}_{\mathcal{B}}\right] = \frac{\Sigma}{B}
```

when examples are drawn uniformly **with replacement**, which is exactly what [`get_batch`](../transparent_transformer/pretrain.py) does (`rng.integers` picks the window starts). $`\Sigma`$ is the covariance of a single example's gradient. Unbiased, so on average it points the right way; noise falls as $`1/\sqrt{B}`$ in standard deviation. $`B = 1`$ is **stochastic** gradient descent (SGD).

## 2.5 Momentum and Nesterov

**Heavy-ball momentum** (Polyak, 1964) keeps a velocity:

```math
\mathbf{v}_{t+1} = \mu\, \mathbf{v}_t - \eta\, \nabla L(\boldsymbol\theta_t),
\qquad
\boldsymbol\theta_{t+1} = \boldsymbol\theta_t + \mathbf{v}_{t+1},
\qquad 0 \le \mu < 1 .
```

Unrolled, $`\mathbf{v}_{t+1} = -\eta \sum_{k=0}^{t} \mu^{k} \nabla L(\boldsymbol\theta_{t-k})`$: a geometrically weighted sum of past gradients. Along a consistent direction it builds speed up to $`\eta/(1-\mu)`$ times the plain step; in an oscillating direction successive gradients cancel. On the quadratic, the best choice

```math
\eta = \frac{4}{(\sqrt{\lambda_{\min}} + \sqrt{\lambda_{\max}})^2},
\qquad
\mu = \left(\frac{\sqrt{\kappa} - 1}{\sqrt{\kappa} + 1}\right)^{2}
\quad\text{gives contraction}\quad
\frac{\sqrt{\kappa} - 1}{\sqrt{\kappa} + 1} .
```

For $`\kappa = 10`$: $`\eta = 0.231`$, $`\mu = 0.270`$, contraction **0.519** per step, about **10.5** steps per 1000× instead of 34.4. The dependence on $`\kappa`$ became $`\sqrt{\kappa}`$.

**Nesterov momentum** evaluates the gradient where the velocity is about to carry you:

```math
\mathbf{v}_{t+1} = \mu\, \mathbf{v}_t - \eta\, \nabla L(\boldsymbol\theta_t + \mu \mathbf{v}_t),
\qquad
\boldsymbol\theta_{t+1} = \boldsymbol\theta_t + \mathbf{v}_{t+1} .
```

Looking ahead lets it brake before overshooting.

## 2.6 Adaptive step sizes: Adagrad and RMSprop

Instead of one $`\eta`$ for every parameter, divide each coordinate by the size of its own recent gradients ($`\odot`$ and the square root act element by element):

```math
\textbf{Adagrad:}\quad
\mathbf{G}_t = \mathbf{G}_{t-1} + \mathbf{g}_t \odot \mathbf{g}_t,
\qquad
\boldsymbol\theta_{t+1} = \boldsymbol\theta_t - \eta\, \frac{\mathbf{g}_t}{\sqrt{\mathbf{G}_t} + \epsilon}
```

```math
\textbf{RMSprop:}\quad
\mathbf{s}_t = \rho\, \mathbf{s}_{t-1} + (1 - \rho)\, \mathbf{g}_t \odot \mathbf{g}_t,
\qquad
\boldsymbol\theta_{t+1} = \boldsymbol\theta_t - \eta\, \frac{\mathbf{g}_t}{\sqrt{\mathbf{s}_t} + \epsilon}
```

Steep directions (large $`|g|`$) get smaller steps and shallow ones larger: a cheap, diagonal fix for bad conditioning. Adagrad's $`\mathbf{G}_t`$ only grows, so its steps shrink forever; RMSprop forgets old gradients at rate $`\rho`$.

## 2.7 Adam, with the bias correction derived

Adam (Kingma and Ba, 2015) combines momentum with RMSprop:

```math
\begin{aligned}
\mathbf{m}_t &= \beta_1\, \mathbf{m}_{t-1} + (1 - \beta_1)\, \mathbf{g}_t &&\text{(average gradient)}\\
\mathbf{v}_t &= \beta_2\, \mathbf{v}_{t-1} + (1 - \beta_2)\, \mathbf{g}_t \odot \mathbf{g}_t &&\text{(average squared gradient)}\\
\hat{\mathbf{m}}_t &= \frac{\mathbf{m}_t}{1 - \beta_1^{\,t}}, \qquad
\hat{\mathbf{v}}_t = \frac{\mathbf{v}_t}{1 - \beta_2^{\,t}} &&\text{(bias correction)}\\
\boldsymbol\theta_t &= \boldsymbol\theta_{t-1} - \eta\, \frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t} + \epsilon}
\end{aligned}
```

**Why divide by $`1 - \beta^t`$?** Both averages start at zero. Unrolling from $`\mathbf{m}_0 = \mathbf{0}`$,

```math
\mathbf{m}_t = (1 - \beta_1) \sum_{i=1}^{t} \beta_1^{\,t-i}\, \mathbf{g}_i
\quad\Longrightarrow\quad
\mathbb{E}[\mathbf{m}_t] = \mathbb{E}[\mathbf{g}]\,(1 - \beta_1) \sum_{i=1}^{t} \beta_1^{\,t-i} = \mathbb{E}[\mathbf{g}]\,(1 - \beta_1^{\,t})
```

if the gradient's mean is steady (a geometric sum: $`\sum_{j=0}^{t-1} \beta^j = \tfrac{1 - \beta^t}{1 - \beta}`$). Dividing by $`1 - \beta_1^t`$ removes the pull towards zero. With this model's $`\beta_1 = 0.9`$, $`\mathbf{m}_1`$ is only 10% of $`\mathbf{g}_1`$; the correction multiplies it by 10. With $`\beta_2 = 0.95`$ the second correction multiplies $`\mathbf{v}_1`$ by 20.

**The first step, exactly.** At $`t = 1`$: $`\hat{\mathbf{m}}_1 = \mathbf{g}_1`$ and $`\hat{\mathbf{v}}_1 = \mathbf{g}_1 \odot \mathbf{g}_1`$, so each parameter moves by

```math
\Delta\theta = -\eta\, \frac{g}{|g| + \epsilon} \approx -\eta\, \operatorname{sign}(g) .
```

Every parameter with a non-negligible gradient moves by almost exactly $`\eta`$, whatever the gradient's size.

**Scale invariance.** Multiply every gradient by $`c > 0`$: $`\hat{\mathbf{m}} \to c\,\hat{\mathbf{m}}`$, $`\sqrt{\hat{\mathbf{v}}} \to c\sqrt{\hat{\mathbf{v}}}`$, and the update is unchanged (up to $`\epsilon`$). Adam's step size is set by $`\eta`$, not by the loss's units.

**Adam is not always fastest.** On the valley in the figure above ($`\kappa = 20`$, 80 steps from the same start), the losses reached were: tuned heavy-ball momentum $`3 \times 10^{-26}`$, plain gradient descent at $`\eta = 0.095`$ about $`3 \times 10^{-6}`$, and Adam at $`\eta = 0.08`$ only $`0.19`$. Near the minimum Adam's steps stay close to $`\eta`$ in size whatever the gradient (§2.7's first-step argument keeps applying while $`\hat{\mathbf{m}}`$ and $`\sqrt{\hat{\mathbf{v}}}`$ shrink together), so it hovers. Its strengths are noisy gradients, very different scales across millions of parameters, and not needing $`\eta`$ tuned to the curvature: the situation of a real network, not a clean bowl.

## 2.8 AdamW: what [`optimizer.py`](../transparent_transformer/optimizer.py) computes, line for line

**Weight decay**, pulling weights towards zero, is usually written as an L2 penalty $`\tfrac{\lambda}{2}\lVert\boldsymbol\theta\rVert^2`$ added to the loss, which adds $`\lambda\boldsymbol\theta`$ to the gradient. Inside Adam that term then gets divided by $`\sqrt{\hat{\mathbf{v}}}`$, so weights with large gradients are barely decayed. **AdamW** (Loshchilov and Hutter, 2019) decouples it, shrinking the weights directly:

```math
\boxed{\;
\boldsymbol\theta_t = (1 - \eta_t \lambda)\,\boldsymbol\theta_{t-1} - \eta_t\, \frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t} + \epsilon}
\;}
```

| this model | value | code |
|---|---|---|
| $`\beta_1, \beta_2`$ | 0.9, 0.95 (the GPT-style choice; the Adam paper used 0.999) | `betas=(0.9, 0.95)` |
| $`\epsilon`$ | $`10^{-8}`$ | `eps=1e-8` |
| $`\lambda`$ | 0.01 in pretraining, 0 in alignment | `weight_decay` |
| decayed parameters | matrices only: not biases, not LayerNorm gains | `if p.ndim > 1: p *= 1 - lr * self.wd` |
| peak $`\eta`$ (pretraining) | $`3 \times 10^{-3}`$ | `--lr 3e-3` |

## 2.9 Two safety rails: clipping and the schedule

**Global gradient clipping.** Measure the length of the whole gradient, all 153,344 numbers at once, and shrink it if it is too long, keeping its direction:

```math
\lVert \mathbf{g} \rVert = \sqrt{\textstyle\sum_{k} g_k^2},
\qquad
\mathbf{g} \leftarrow
\begin{cases}
\mathbf{g} \cdot \dfrac{c}{\lVert \mathbf{g} \rVert + 10^{-6}} & \text{if } \lVert \mathbf{g} \rVert > c \\[4pt]
\mathbf{g} & \text{otherwise}
\end{cases}
\qquad c = 1 .
```

In the shipped pretraining run the gradient norm started at 1.74, peaked at 1.91, ended at 0.45, and was clipped on 88 of 1,500 steps, mostly early.

**Learning-rate schedule** ([`cosine_schedule`](../transparent_transformer/optimizer.py)): a linear warm-up over $`W`$ steps, then a cosine glide from the peak down to a floor $`f\,\eta_{\text{peak}}`$ at the last step $`N`$:

```math
\eta_t =
\begin{cases}
\eta_{\text{peak}} \cdot \dfrac{t + 1}{W} & t < W \\[8pt]
\eta_{\text{peak}} \left[\, f + (1 - f)\cdot \tfrac12 \left(1 + \cos\!\left(\pi\, \dfrac{t - W}{N - W}\right)\right) \right] & t \ge W
\end{cases}
\qquad W = 50,\ f = 0.1 .
```

Warm-up matters for Adam: in the first steps $`\hat{\mathbf{v}}`$ rests on very few samples, and §2.7 showed each of those steps moves every weight by about $`\eta`$.

## 2.10 What it did on the real model

Validation loss of the shipped pretraining run ([`artifacts/pretrain_log.json`](../artifacts/pretrain_log.json)):

| step | 0 | 100 | 300 | 500 | 1,000 | 1,500 |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| loss | 6.666 | 1.861 | 0.727 | 0.456 | 0.395 | 0.398 |

Step 0 sits at $`\ln 768 = 6.644`$, uniform guessing ([chapter 3](03-softmax-and-cross-entropy.md#33-cross-entropy-and-what-its-values-mean)). Loss flattens after about 1,000 steps; the [overfitting lesson](../stages/06_pretraining/) shows that training on to 3,000 makes it worse.

## 2.11 Check yourself

1. For $`A = \operatorname{diag}(2, 50)`$, what is the largest stable step for plain gradient descent? *(2/50 = 0.04.)*
2. Why does Adam's first update hardly depend on the gradient's size? *($`\hat m_1 / \sqrt{\hat v_1} = g/|g|`$.)*
3. Clipping at $`c = 1`$, a gradient has norm 4. By what factor is each component scaled? *(≈ 1/4; the direction is unchanged.)*
4. Why is AdamW's decay not divided by $`\sqrt{\hat{\mathbf{v}}}`$, and why does that matter? *(It is applied to the weights directly, so every matrix weight decays at the same rate however large its gradients.)*

<p align="center"><a href="01-perceptron.md">← 1 · The perceptron</a> &nbsp;·&nbsp; <a href="README.md">all chapters</a> &nbsp;·&nbsp; <a href="03-softmax-and-cross-entropy.md"><b>3 · Softmax and cross-entropy →</b></a></p>
