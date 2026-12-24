<sub>[🔭 All angles](README.md) · lessons: [4 Transformer](../stages/04_transformer/), [9 Sampling](../stages/09_sampling/) · math: [chapter 3](../math/03-softmax-and-cross-entropy.md) · try it: [angles explorer](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/angles.html#softmax) · [← 3 Next-token prediction](03-next-token-prediction.md) · [next: 5 Attention →](05-attention.md)</sub>

# 🔭 4 · Softmax and temperature

> **In one sentence:** softmax turns 768 raw scores into probabilities by exponentiating and normalising, and the formula is literally the Boltzmann distribution of statistical physics, the logit model of economic choice, the maximum-entropy guess of a statistician, and a smooth version of "pick the biggest".

```math
p_i = \frac{e^{z_i/T}}{\sum_{j} e^{z_j/T}}
\qquad\Longleftrightarrow\qquad
p_i = \frac{e^{-E_i/(k_B T)}}{Z}, \quad E_i = -z_i,\ k_B = 1
```

| lens | the same idea, in one line |
|---|---|
| 🗣️ plain words | make every score positive, then share out 100% in proportion |
| ⚛️ physics | the Boltzmann distribution: logits are negative energies, $`T`$ is temperature |
| 🎲 statistics | the maximum-entropy distribution with a given average score; calibration |
| 💹 economics and choice | Luce's choice axiom and the multinomial logit; the Gumbel-max trick |
| 📐 geometry | the gradient of log-sum-exp, a smooth maximum; the softmax bottleneck |
| 📡 information | temperature dials entropy, the number of "effective choices" |
| 🧠 brain and mind | divisive normalisation and winner-take-all circuits |
| ⚖️ the critics | a probability is not a truth value; temperature cannot add knowledge |
| 🔬 measured | identity $`S = (U - F)/T`$ to $`3\times10^{-14}`$; 1.90 effective choices at $`T = 1`$ |

## 🗣️ Plain words

The model's last layer gives every token a score, a logit, which can be any number, positive or negative. Softmax raises $`e`$ to the power of each score, which makes them all positive and makes big scores much bigger, then divides by the total so they add up to 1. **Temperature** divides the scores first: a low temperature exaggerates the gaps (the top token takes nearly everything), a high temperature shrinks them (probability spreads out).

## ⚛️ Physics

In 1868–77 Boltzmann, and later Gibbs, worked out that a system in contact with a heat bath at temperature $`T`$ occupies a state with energy $`E_i`$ with probability $`e^{-E_i/k_BT}/Z`$ [1]. Read logits as negative energies and softmax *is* that law. The whole vocabulary of thermodynamics comes with it:

```math
Z = \sum_i e^{-E_i/T},\qquad F = -T\ln Z\ \ (\text{free energy}),\qquad U = \sum_i p_i E_i\ \ (\text{mean energy}),\qquad S = -\sum_i p_i \ln p_i = \frac{U - F}{T}
```

The last identity holds for the model's real logits: `measure.py` checks it on 672 positions to a maximum error of $`3 \times 10^{-14}`$.

- $`T \to 0`$: the system freezes into its ground state, the lowest energy, which is **greedy decoding** (pick the top logit).
- $`T \to \infty`$: every state equally likely, maximum entropy, uniform random tokens.
- Gradually lowering $`T`$ while searching is **simulated annealing** [2], a physics-inspired optimisation method ([page 11](11-sampling.md)).

## 🎲 Probability and statistics

**Maximum entropy.** Jaynes showed in 1957 that if all you know is the average of some score, the least-biased distribution consistent with it is exponential in that score [3]. Maximise $`H(p) = -\sum p_i \ln p_i`$ subject to $`\sum p_i = 1`$ and $`\sum p_i z_i = \mu`$; with Lagrange multipliers,

```math
\frac{\partial}{\partial p_i}\Big[-\sum p\ln p + \lambda\big(\textstyle\sum p z - \mu\big) + \nu\big(\textstyle\sum p - 1\big)\Big] = -\ln p_i - 1 + \lambda z_i + \nu = 0 \;\Rightarrow\; p_i \propto e^{\lambda z_i}
```

That is softmax with $`T = 1/\lambda`$.

**Calibration.** A model is calibrated if, among all predictions made with confidence about $`c`$, a fraction $`c`$ is correct. Guo and colleagues found modern classifiers over-confident and fixed it with a single fitted temperature, **temperature scaling** [4]. This model, scored on held-out text, is already close: confidence 92.4%, accuracy 91.5%, expected calibration error 0.016.

## 💹 Economics and choice

- **Luce's choice axiom** (1959): the odds of choosing A over B should not depend on what other options are on the menu. The only rule satisfying it is $`P(i) = w_i / \sum_j w_j`$ [5]; with $`w_i = e^{u_i}`$ that is softmax.
- **Multinomial logit.** McFadden's random-utility model, the basis of his 2000 economics Nobel, assumes a person picks the option with the highest utility $`u_i + \varepsilon_i`$, with Gumbel-distributed noise $`\varepsilon_i`$. The resulting choice probabilities are exactly softmax.
- **The Gumbel-max trick** is the same fact used as an algorithm: to sample from softmax$`(\mathbf{z})`$, add independent Gumbel noise $`g_i = -\ln(-\ln u_i)`$, $`u_i \sim \text{Uniform}(0,1)`$, and take $`\arg\max_i (z_i + g_i)`$ [6]. Its differentiable relaxation, the Gumbel-softmax, lets networks learn through discrete choices [13].

## 📐 Geometry

Softmax is the gradient of the **log-sum-exp** function, a smooth stand-in for the maximum:

```math
\nabla_{\mathbf{z}} \log\sum_j e^{z_j} = \operatorname{softmax}(\mathbf{z}),
\qquad
\max_j z_j \;\le\; \log\sum_j e^{z_j} \;\le\; \max_j z_j + \ln n
```

So softmax is a "soft argmax": it points towards the largest entry, smoothly. Adding the same constant to every logit changes nothing, so only differences between logits matter.

**The softmax bottleneck.** The logits are $`\mathbf{h} W_E^{\top}`$ with $`\mathbf{h}`$ in 64 dimensions, so the matrix of log-probabilities over many contexts has rank at most about 64, even though there are 768 tokens. Yang and colleagues argued this limits what next-token distributions a model can express [7]. Measured: the 672 × 768 matrix of real logits has rank exactly **64**.

## 📡 Information theory

Temperature is an entropy dial. The **effective number of choices** $`2^{H}`$ (with $`H`$ in bits) turns entropy into a count you can picture. Averaged over 672 held-out positions:

| temperature | entropy (bits) | effective choices $`2^{H}`$ | probability of the top token |
|:-:|--:|--:|--:|
| 0.5 | 0.18 | 1.35 | 0.955 |
| 1.0 | 0.33 | 1.90 | 0.932 |
| 2.0 | 2.24 | 9.51 | 0.746 |

Doubling the temperature from 1 to 2 multiplies the effective choices by five. **Distillation** uses a high temperature on purpose so that a small student can learn from the teacher's whole distribution, not just its top answer [8].

## 🧠 Brain and mind

Neurons do something similar. **Divisive normalisation**, in which a neuron's response is divided by the pooled activity of its neighbours, appears in the retina, visual cortex and elsewhere and has been called a canonical neural computation [9]. Softmax is exponentiation followed by exactly such a division. Strong lateral inhibition turns normalisation into a **winner-take-all** circuit, the neural counterpart of $`T \to 0`$.

## 🏛️ History

| year | step |
|:-:|---|
| 1868–1902 | Boltzmann and Gibbs: the exponential distribution of energies [1] |
| 1957 | Jaynes: maximum entropy as a principle of inference [3] |
| 1959 | Luce: the choice axiom [5] |
| 1974 | McFadden: the conditional logit model of choices |
| 1990 | Bridle names the "softmax" for neural network outputs [10] |
| 2015 | Hinton, Vinyals and Dean: temperature for distillation [8] |

## ⚖️ The critics

- **A probability is not a truth value.** Softmax tells you how likely the model thinks a token is *as text*, not whether a statement is true. After alignment training, OpenAI reported GPT-4's calibration got worse [11]; and Kalai and Vempala proved that a calibrated model must sometimes generate falsehoods about rare facts ([page 11](11-sampling.md)).
- **Temperature is not creativity.** It reshapes one fixed distribution; it cannot make the model know anything new. High temperatures mostly add noise ([page 11](11-sampling.md), measured).
- **Luce's axiom fails for people.** The famous "red bus / blue bus" problem: adding a near-duplicate option should split the duplicate's share, not take share from everything. Real choices violate the axiom, which is why economists use richer models; a softmax layer has the same blind spot.

## 🔬 Measured on this model

| quantity | value |
|---|---|
| thermodynamic identity $`S = (U-F)/T`$ at $`T = 0.7`$, 672 positions | holds to $`3 \times 10^{-14}`$ |
| effective choices at $`T`$ = 0.5 / 1 / 2 | 1.35 / 1.90 / 9.51 |
| calibration: confidence vs accuracy | 92.4% vs 91.5% (error 0.016) |
| rank of the 672 × 768 logit matrix | 64 (the softmax bottleneck) |

## 🧩 Misconceptions

- **"Temperature 0 is just a very low temperature."** Dividing by 0 is undefined; code treats $`T \le 0`$ as a separate rule, greedy argmax (`sampling.py`).
- **"Softmax outputs are the model's confidence."** They are calibrated *for this kind of text* here; they are not guaranteed to be calibrated after fine-tuning or on unfamiliar inputs.
- **"Probabilities are computed for the few likely tokens."** All 768 get one, every step; truncation (top-k, top-p) happens afterwards.

## 🔗 Where the angles meet

Physics (⚛️), statistics (🎲) and economics (💹) arrived at the same exponential formula from three different starting points: thermal equilibrium, least-biased inference and noisy utility maximisation. Each lends a tool: free energy and annealing, temperature scaling, the Gumbel-max sampler. Geometry (📐) adds a hard limit, the rank bottleneck, and the critics (⚖️) remind us that the formula's probabilities are about text, not truth.

## ✅ Check yourself

<details><summary>Why does adding 100 to every logit not change the probabilities?</summary>

$`e^{z_i + 100} = e^{100}e^{z_i}`$; the common factor cancels between numerator and denominator.
</details>

<details><summary>What does softmax become as T → 0, and as T → ∞?</summary>

A one-hot vector on the largest logit (greedy); the uniform distribution.
</details>

<details><summary>Why can the logit matrix have rank at most about 64 here?</summary>

Logits are $`\mathbf{h}W_E^{\top}`$ and $`\mathbf{h}`$ has 64 dimensions, so every row lies in a 64-dimensional subspace of the 768-dimensional space.
</details>

## 📚 References

1. ⚛️ **reference** · [Boltzmann distribution](https://en.wikipedia.org/wiki/Boltzmann_distribution).
2. ⚛️ **paper** · Kirkpatrick, S., Gelatt, C. D., Vecchi, M. P. (1983). [Optimization by Simulated Annealing](https://doi.org/10.1126/science.220.4598.671). *Science.*
3. 🎲 **paper** · Jaynes, E. T. (1957). [Information Theory and Statistical Mechanics](https://doi.org/10.1103/PhysRev.106.620). *Physical Review.*
4. 🎲 **paper** · Guo, C. et al. (2017). [On Calibration of Modern Neural Networks](https://arxiv.org/abs/1706.04599). *ICML.*
5. 💹 **reference** · [Luce's choice axiom](https://en.wikipedia.org/wiki/Luce%27s_choice_axiom). Luce, R. D. (1959), *Individual Choice Behavior.*
6. 💹 **paper** · Maddison, C. J., Tarlow, D., Minka, T. (2014). [A* Sampling](https://arxiv.org/abs/1411.0030). *NeurIPS.* The Gumbel-max trick, which goes back to Gumbel (1954), in machine learning.
7. 📐 **paper** · Yang, Z. et al. (2018). [Breaking the Softmax Bottleneck: A High-Rank RNN Language Model](https://arxiv.org/abs/1711.03953). *ICLR.*
8. 📡 **paper** · Hinton, G., Vinyals, O., Dean, J. (2015). [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531).
9. 🧠 **paper** · Carandini, M., Heeger, D. J. (2012). [Normalization as a canonical neural computation](https://doi.org/10.1038/nrn3136). *Nature Reviews Neuroscience.*
10. 🏛️ **reference** · [Softmax function](https://en.wikipedia.org/wiki/Softmax_function), including Bridle (1990) and its history.
11. ⚖️ **paper** · OpenAI (2023). [GPT-4 Technical Report](https://arxiv.org/abs/2303.08774). See the calibration figure before and after post-training.
12. 🗣️ **video** · 3Blue1Brown (2024). [Transformers, the tech behind LLMs (Deep Learning chapter 5)](https://www.3blue1brown.com/lessons/gpt). Softmax and temperature, animated.
13. 💹 **paper** · Jang, E., Gu, S., Poole, B. (2017). [Categorical Reparameterization with Gumbel-Softmax](https://arxiv.org/abs/1611.01144). *ICLR.*

<sub>[🔭 All angles](README.md) · [next: 5 Attention →](05-attention.md)</sub>
