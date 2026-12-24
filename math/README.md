# 📐 The math, line by line

<a href="https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/math.html"><img src="../assets/math_descent.svg" width="100%" alt="Three optimizers on the same long, thin valley: tuned momentum swings wide then converges fastest, plain gradient descent zig-zags, Adam is slowest on this clean quadratic"></a>

The [lessons](../stages/) explain **what** each part of the model does. This track derives **exactly how**: every equation the code computes, from the perceptron's update rule to the gradient of DPO, with worked numbers. Nothing is hand-waved, and nothing is taken on trust: [`verify.py`](verify.py) re-checks **every claim on these pages** against this repository's own code or an independent finite difference, and runs in the test suite.

| | chapter | what you will be able to derive |
|:-:|---|---|
| 1 | [**The perceptron**](01-perceptron.md) | the update rule, the geometry of the decision boundary, the convergence theorem with its proof, why XOR needs two layers, $`\sigma' = \sigma(1-\sigma)`$ |
| 2 | [**Gradient descent**](02-gradient-descent.md) | why $`-\nabla L`$ is steepest, the largest safe step $`2/\lambda_{\max}`$, convergence rates, mini-batches, momentum, Nesterov, Adagrad, RMSprop, Adam's bias correction, and this model's AdamW, clipping and schedule, line for line |
| 3 | [**Softmax and cross-entropy**](03-softmax-and-cross-entropy.md) | the softmax Jacobian, why the loss starts at $`\ln 768`$, the gradient $`\mathbf{p} - \mathbf{e}_y`$, masking, temperature, top-k and top-p exactly as coded |
| 4 | [**Backpropagation through the transformer**](04-backprop-through-the-transformer.md) | the backward pass of every layer: linear, GELU, LayerNorm, attention, residuals, embeddings, weight tying; the exact parameter count; the 6 × parameters × tokens rule |
| 5 | [**The mathematics of alignment**](05-alignment-math.md) | the KL-regularised objective and its exact solution, Bradley–Terry, DPO derived step by step, REINFORCE and why a baseline adds no bias |
| 6 | [**LoRA and quantization**](06-efficiency-math.md) | low-rank updates and their gradients, rounding error bounds, and why measured error matches $`s/\sqrt{12}`$ |

<img src="../assets/math_perceptron.svg" width="100%" alt="The OR perceptron's decision boundary after each of its five mistakes, ending at x1 + x2 = 1">

**Try the equations, live:** the [math lab](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/math.html) trains a perceptron one update at a time, races six optimizers across a loss surface you choose, turns softmax and cross-entropy into sliders, and steps through backpropagation by hand on a network with 6 weights.

## Notation used throughout

| symbol | meaning |
|---|---|
| $`\mathbf{x}`$, $`X`$ | a vector, a matrix (one row per token or example) |
| $`\mathbf{w}^\top \mathbf{x}`$ | dot product $`\sum_i w_i x_i`$ |
| $`\odot`$ | element-by-element product |
| $`\nabla L`$, $`\partial L / \partial \theta`$ | gradient of the loss: how the loss changes as each parameter grows |
| $`\bar{Y}`$ | shorthand for $`\partial L / \partial Y`$, the gradient arriving at $`Y`$ during backpropagation |
| $`\eta`$ | learning rate |
| $`\sigma(z)`$ | sigmoid $`1/(1+e^{-z})`$ |
| $`\mathbf{p} = \operatorname{softmax}(\mathbf{z})`$ | probabilities from scores (logits) $`\mathbf{z}`$ |
| $`\mathbf{e}_y`$ | one-hot vector: 1 at position $`y`$, 0 elsewhere |
| $`V, C, d, H, d_h, d_{ff}, N_L`$ | 768, 64, 64, 4, 16, 256, 2 for this model |

## What `verify.py` checks

```text
$ python math/verify.py
  PASS  §1.4   or_gate_trace                     w=[1.0, 1.0], b=-1.0, mistakes=5
  PASS  §1.5   novikoff_bound                    OR: gamma=1/3, R=sqrt(3), bound 27 >= 5; 200 random datasets: worst mistakes/bound = 0.23
  PASS  §2.5   heavy_ball_rate                   measured contraction 0.5213, theory 0.5195 (plain GD: 0.8182)
  PASS  §2.7   adam_matches_the_formula          5 steps of optimizer.AdamW = the formula to 1e-12; step 1 = -lr*sign(g); ...
  PASS  §4.5   layernorm_backward                max relative error 4.4e-11; every row of dx sums to 0
  PASS  §4.6   attention_backward_and_scaling    relative error 1.5e-09; future weights exactly 0; Var(q.k) = 15.97 for d_h = 16
  PASS  §5.4   dpo_gradient                      alignment.dpo_loss_and_grad through the whole model: relative error 2e-05
  PASS  §6.2   quantization_error                8-bit: worst 0.500s, RMS 0.000750 vs s/sqrt(12) 0.000750; ...
  ... 28 of 28 checks passed
```

## Where to go deeper

- **[🔭 Many angles](../angles/)**: the same equations seen from physics, statistics, neuroscience, linguistics, hardware and history, with 193 references.

- Sebastian Raschka, [*Build a Large Language Model (From Scratch)*](https://github.com/rasbt/LLMs-from-scratch): the same pipeline, in PyTorch.
- Andrej Karpathy, [*Neural Networks: Zero to Hero*](https://karpathy.ai/zero-to-hero.html): backpropagation built from a single number up.
- 3Blue1Brown, [*Neural networks*](https://www.3blue1brown.com/topics/neural-networks) video series: the geometric picture of chapters 1, 2 and 4.
- GeeksforGeeks, [*What is Perceptron*](https://www.geeksforgeeks.org/deep-learning/what-is-perceptron-the-simplest-artificial-neural-network/) and [*Gradient Descent Algorithm in Machine Learning*](https://www.geeksforgeeks.org/machine-learning/gradient-descent-algorithm-and-its-variants/): short references for chapters 1 and 2.
- Papers cited in the chapters: Novikoff (1962), Polyak (1964), Kingma and Ba (2015, Adam), Loshchilov and Hutter (2019, AdamW), Hendrycks and Gimpel (2016, GELU), Ba, Kiros and Hinton (2016, layer normalisation), Vaswani et al. (2017, attention), Williams (1992, REINFORCE), Rafailov et al. (2023, DPO), Hu et al. (2021, LoRA).

## [Start with chapter 1: the perceptron &rarr;](01-perceptron.md)
