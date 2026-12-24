<sub>[🔭 All angles](README.md) · lessons: [6 Pretraining](../stages/06_pretraining/), [7 Backpropagation](../stages/07_backpropagation/) · math: [chapter 2](../math/02-gradient-descent.md) · try it: [optimizer race](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/math.html#descent), [angles explorer](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/angles.html#descent) · [← 7 Residual stream](07-residual-stream.md) · [next: 9 Backpropagation →](09-backpropagation.md)</sub>

# 🔭 8 · Learning: gradient descent and Adam

> **In one sentence:** training repeatedly moves all 153,344 numbers a small step against the gradient of the loss, which is a ball rolling downhill with friction, a noisy estimator converging on a root, steepest descent under a chosen ruler, and the same error-correction rule psychologists found in animal learning.

```math
\theta_{t+1} = \theta_t - \eta_t\, \mathbf{g}_t,
\qquad
\mathbf{g}_t = \frac{1}{B}\sum_{b=1}^{B}\nabla_\theta \ell(\theta_t; x_b) = \nabla L(\theta_t) + \boldsymbol{\xi}_t,\quad \mathbb{E}[\boldsymbol{\xi}_t] = 0
```

| lens | the same idea, in one line |
|---|---|
| 🗣️ plain words | feel which way is downhill, take a small step, repeat |
| ⚛️ physics | gradient flow; momentum is a heavy ball with friction; noise is temperature |
| 🎲 statistics | stochastic approximation: noisy steps still converge if they shrink correctly |
| 📐 geometry | "steepest" depends on how you measure distance: Euclidean, sign, natural gradient |
| 🧠 brain and mind | the delta rule of the perceptron is the Rescorla–Wagner rule of animal learning |
| 🎛️ control | the learning rate is a gain; too high and the loop oscillates |
| ⚖️ the critics | Adam is not always best; "flat minima generalise" is contested |
| 🧊 in 3D | [walk around the surface](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/3d.html#descent) and [this model's real landscape](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/3d.html#landscape) |
| 🔬 measured | mini-batch noise falls as $`1/B^{0.91}`$; noise scale ≈ 386 windows ≫ batch 16 |

## 🗣️ Plain words

<a href="https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/3d.html#descent"><img src="../assets/descent3d.gif" width="100%" alt="Plain gradient descent zig-zags across a 3D valley while momentum swings and Adam runs along the floor"></a>

Stand on a hillside in fog. You cannot see the valley, but you can feel which way the ground slopes under your feet. Step that way, feel again, step again. The **gradient** is the slope in 153,344 directions at once; the **learning rate** $`\eta`$ is the step length. Using a random handful of examples (a mini-batch) to feel the slope is cheaper than using all of them, at the cost of a wobbly sense of direction.

## ⚛️ Physics

- **Gradient flow.** With tiny steps, gradient descent follows $`\dfrac{d\theta}{dt} = -\nabla L(\theta)`$: a particle sliding downhill through syrup, with no inertia.
- **Momentum is a heavy ball.** Polyak's heavy-ball method [1] is a discretisation of a mass on a spring with friction, $`m\ddot\theta + \gamma\dot\theta + \nabla L(\theta) = 0`$ [2]. Inertia carries the ball through the zig-zag of a narrow valley; friction stops it orbiting forever. Su, Boyd and Candès derived the differential equation behind Nesterov's accelerated method, whose friction fades over time [3]. Goh's interactive essay *Why Momentum Really Works* shows the physics directly [4].
- **Noise is temperature.** The mini-batch noise $`\boldsymbol\xi_t`$ makes stochastic gradient descent resemble **Langevin dynamics**, a particle jiggled by heat. Mandt, Hoffman and Blei, and Smith and Le, showed the effective temperature scales with $`\eta/B`$ [5, 6]: larger learning rates or smaller batches mean a "hotter" search.

## 🎲 Statistics: stochastic approximation

Robbins and Monro (1951) asked how to find a root of a function you can only measure with noise, and showed the steps must shrink, but not too fast [7]:

```math
\sum_t \eta_t = \infty \quad(\text{you can still travel anywhere}), \qquad \sum_t \eta_t^2 < \infty \quad(\text{the noise eventually averages out})
```

This model's cosine schedule lowers $`\eta`$ towards a floor of 10% for the same reason ([math §2.9](../math/02-gradient-descent.md)).

**How noisy is a mini-batch?** If examples are independent, averaging $`B`$ of them divides the variance of the noise by $`B`$:

```math
\mathbb{E}\,\lVert \mathbf{g}_B - \nabla L\rVert^2 = \frac{\operatorname{tr}\Sigma}{B}
```

Measured on the trained model (one "example" = one window of 64 tokens; true gradient estimated from 512 windows):

| batch $`B`$ | 1 | 4 | 16 |
|---|--:|--:|--:|
| $`\mathbb{E}\lVert\mathbf{g}_B - \nabla L\rVert^2`$ | 2.57 | 0.715 | 0.204 |

The log–log slope is **−0.91**, close to the theoretical −1 (windows overlap and share sentences, so they are not perfectly independent).

**The gradient noise scale.** McCandlish and colleagues define $`B_{\text{noise}} = \operatorname{tr}\Sigma / \lVert\nabla L\rVert^2`$: below it, doubling the batch nearly halves the steps needed; above it, extra batch is mostly wasted [8]. Here $`B_{\text{noise}} \approx`$ **386 windows** (about 25,000 tokens), far above the batch of 16 used in training. Two independent batches of 16 have gradients with cosine similarity only **0.09**: at the end of training, each step's direction is mostly noise, and progress comes from the small shared component adding up over many steps.

## 📐 Geometry: "steepest" depends on your ruler

The negative gradient is the steepest direction only if distance is measured with the ordinary Euclidean length. Change the ruler and the steepest step changes:

```math
\arg\min_{\lVert\Delta\rVert \le \varepsilon} \nabla L^{\top}\Delta =
\begin{cases}
-\varepsilon\,\nabla L / \lVert\nabla L\rVert_2 & \text{Euclidean length } \lVert\cdot\rVert_2 \\[2pt]
-\varepsilon\,\operatorname{sign}(\nabla L) & \text{largest single coordinate } \lVert\cdot\rVert_\infty
\end{cases}
```

Adam's first step is exactly $`-\eta\operatorname{sign}(\mathbf{g})`$ ([math §2.7](../math/02-gradient-descent.md)), and Adam behaves much like sign descent with per-parameter step sizes [9, 10]. Measuring distance between *models* by the change in their predictions (the Kullback–Leibler divergence) instead gives the **natural gradient**, $`-F^{-1}\nabla L`$ with $`F`$ the Fisher information [11]. Adam's second moment is sometimes described as a cheap diagonal Fisher; Kunstner and colleagues showed that the "empirical Fisher" it resembles can point in poor directions [12].

## 🧠 Brain and mind: one rule, three fields

| field | year | rule |
|---|:-:|---|
| engineering (Widrow–Hoff, least mean squares) | 1960 | $`\Delta\mathbf{w} = \eta\,(y - \hat y)\,\mathbf{x}`$ |
| psychology (Rescorla–Wagner, classical conditioning) | 1972 | $`\Delta V = \alpha\beta\,(\lambda - \textstyle\sum V)`$ |
| this repository (perceptron, [math §1.3](../math/01-perceptron.md)) | 1958 | $`\mathbf{w} \leftarrow \mathbf{w} + \eta\,(y - \hat y)\,\mathbf{x}`$ |

The Rescorla–Wagner model of how animals learn that a bell predicts food [13] and the Widrow–Hoff least-mean-squares rule for adaptive filters [14] are the same equation: change in proportion to the prediction error, $`(\text{what happened} - \text{what was expected})`$. For a linear model with squared error it is exactly gradient descent. Whether brains do anything like gradient descent through many layers is the question of [page 9](09-backpropagation.md).

## 🎛️ Control

Treat training as a feedback loop. On a quadratic bowl with curvature $`\lambda`$, the error obeys $`e_{t+1} = (1 - \eta\lambda)\,e_t`$: a discrete system that is stable only if $`|1 - \eta\lambda| < 1`$, that is $`\eta < 2/\lambda_{\max}`$, and oscillates when $`\eta\lambda > 1`$ ([math §2.3](../math/02-gradient-descent.md)). Gradient clipping is a **saturation** limit, and warm-up is a soft start, both familiar from control engineering.

## 🏛️ History

| year | step |
|:-:|---|
| 1847 | Cauchy proposes the method of steepest descent for astronomical calculations |
| 1951 | Robbins and Monro: stochastic approximation [7] |
| 1960 | Widrow and Hoff: the least-mean-squares rule [14] |
| 1964 | Polyak: the heavy-ball method [1] |
| 1983 | Nesterov: accelerated gradient |
| 2015 | Kingma and Ba: Adam [15] |
| 2019 | Loshchilov and Hutter: AdamW, weight decay done right [16] |

## ⚖️ The critics

- **Adam is not always fastest.** On the clean valley in [math chapter 2](../math/02-gradient-descent.md), tuned momentum and even plain gradient descent beat Adam. Adam wins on noisy, badly scaled problems like language models.
- **Flat minima.** Keskar and colleagues argued large batches find "sharp" minima that generalise worse [17]. Dinh and colleagues showed sharpness can be changed by reparameterising a network without changing what it computes, so sharpness alone cannot explain generalisation [18]. The debate continues.

## 🔬 Measured on this model

| quantity | value |
|---|---|
| validation loss, steps 0 → 500 → 1,500 | 6.666 → 0.456 → 0.398 |
| noise $`\mathbb{E}\lVert\mathbf{g}_B - \nabla L\rVert^2`$, $`B`$ = 1 / 4 / 16 | 2.57 / 0.715 / 0.204 (slope −0.91) |
| gradient noise scale $`B_{\text{noise}}`$ | ≈ 386 windows (training batch: 16) |
| cosine between two batch-16 gradients | 0.09 |

## 🧩 Misconceptions

- **"Training finds the lowest point."** It finds a low enough point; with 153,344 dimensions there are countless good solutions.
- **"The gradient points to the minimum."** It points downhill *locally*; in a narrow valley it points mostly across the valley, not along it.
- **"Bigger batches are always better."** Only up to the noise scale; beyond it, steps cost more without being much better.

## 🔗 Where the angles meet

Physics (⚛️) and statistics (🎲) agree that noise is not just a nuisance: it sets a temperature and must be annealed. Geometry (📐) explains why Adam and sign descent behave alike and why the "ruler" matters. Psychology (🧠) found the same error-correction rule in animals that engineers found in filters. Control (🎛️) supplies the stability limit, and the measurements (🔬) show this model trained deep in the noise-dominated regime.

## ✅ Check yourself

<details><summary>Why must a learning-rate schedule satisfy Σηₜ = ∞ but Σηₜ² &lt; ∞?</summary>

The first lets the parameters travel any distance; the second makes the accumulated noise variance finite, so it averages out.
</details>

<details><summary>What is Adam's very first step, and which "ruler" makes it steepest?</summary>

$`-\eta\operatorname{sign}(\mathbf{g})`$: steepest descent under the largest-coordinate length $`\lVert\cdot\rVert_\infty`$.
</details>

<details><summary>The noise scale is 386 windows and the batch is 16. Would doubling the batch roughly halve the steps needed?</summary>

Yes, roughly: far below the noise scale, steps are noise-limited, so averaging twice as many examples is nearly as good as taking twice as many steps.
</details>

## 📚 References

1. ⚛️ **reference** · [Gradient descent: momentum and the heavy-ball method](https://en.wikipedia.org/wiki/Gradient_descent). Polyak, B. T. (1964).
2. ⚛️ **paper** · Qian, N. (1999). [On the momentum term in gradient descent learning algorithms](https://doi.org/10.1016/S0893-6080(98)00116-6). *Neural Networks.*
3. ⚛️ **paper** · Su, W., Boyd, S., Candès, E. (2016). [A Differential Equation for Modeling Nesterov's Accelerated Gradient Method](https://arxiv.org/abs/1503.01243). *JMLR.*
4. 🗣️ **article** · Goh, G. (2017). [Why Momentum Really Works](https://distill.pub/2017/momentum/). *Distill.*
5. ⚛️ **paper** · Mandt, S., Hoffman, M. D., Blei, D. M. (2017). [Stochastic Gradient Descent as Approximate Bayesian Inference](https://arxiv.org/abs/1704.04289). *JMLR.*
6. ⚛️ **paper** · Smith, S. L., Le, Q. V. (2018). [A Bayesian Perspective on Generalization and Stochastic Gradient Descent](https://arxiv.org/abs/1710.06451). *ICLR.*
7. 🎲 **paper** · Robbins, H., Monro, S. (1951). [A Stochastic Approximation Method](https://doi.org/10.1214/aoms/1177729586). *Annals of Mathematical Statistics.*
8. 🎲 **paper** · McCandlish, S. et al. (2018). [An Empirical Model of Large-Batch Training](https://arxiv.org/abs/1812.06162).
9. 📐 **paper** · Bernstein, J. et al. (2018). [signSGD: Compressed Optimisation for Non-Convex Problems](https://arxiv.org/abs/1802.04434). *ICML.*
10. 📐 **paper** · Balles, L., Hennig, P. (2018). [Dissecting Adam: The Sign, Magnitude and Variance of Stochastic Gradients](https://arxiv.org/abs/1705.07774). *ICML.*
11. 📐 **paper** · Amari, S. (1998). [Natural Gradient Works Efficiently in Learning](https://doi.org/10.1162/089976698300017746). *Neural Computation.*
12. 📐 **paper** · Kunstner, F., Balles, L., Hennig, P. (2019). [Limitations of the Empirical Fisher Approximation for Natural Gradient Descent](https://arxiv.org/abs/1905.12558). *NeurIPS.*
13. 🧠 **reference** · [Rescorla–Wagner model](https://en.wikipedia.org/wiki/Rescorla%E2%80%93Wagner_model). Rescorla, R. A., Wagner, A. R. (1972).
14. 🎛️ **reference** · [Least mean squares filter](https://en.wikipedia.org/wiki/Least_mean_squares_filter). Widrow, B., Hoff, M. E. (1960).
15. 🏛️ **paper** · Kingma, D. P., Ba, J. (2015). [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980). *ICLR.*
16. 🏛️ **paper** · Loshchilov, I., Hutter, F. (2019). [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101). *ICLR.*
17. ⚖️ **paper** · Keskar, N. S. et al. (2017). [On Large-Batch Training for Deep Learning: Generalization Gap and Sharp Minima](https://arxiv.org/abs/1609.04836). *ICLR.*
18. ⚖️ **paper** · Dinh, L. et al. (2017). [Sharp Minima Can Generalize For Deep Nets](https://arxiv.org/abs/1703.04933). *ICML.*
19. 🗣️ **video** · 3Blue1Brown (2017). [Gradient descent, how neural networks learn (chapter 2)](https://www.3blue1brown.com/lessons/gradient-descent).

<sub>[🔭 All angles](README.md) · [next: 9 Backpropagation →](09-backpropagation.md)</sub>
