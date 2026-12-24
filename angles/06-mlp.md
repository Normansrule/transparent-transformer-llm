<sub>[🔭 All angles](README.md) · lessons: [4 Transformer](../stages/04_transformer/), [the perceptron](../perceptron/) · math: [chapter 1](../math/01-perceptron.md), [§4.4](../math/04-backprop-through-the-transformer.md) · try it: [angles explorer](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/angles.html#mlp) · [← 5 Attention](05-attention.md) · [next: 7 Residual stream →](07-residual-stream.md)</sub>

# 🔭 6 · The MLP: perceptrons that store facts

> **In one sentence:** inside every block, 256 perceptrons each test the token's vector against a learned pattern and, if it matches, add a learned vector back, which is a cartoon of a biological neuron, a universal function approximator, a space-folding machine, and a key–value memory where facts live.

```math
\operatorname{MLP}(\mathbf{x}) = W_2\,\operatorname{GELU}(W_1\mathbf{x} + \mathbf{b}_1) + \mathbf{b}_2
= \sum_{j=1}^{256} \underbrace{\operatorname{GELU}(\mathbf{k}_j\cdot\mathbf{x} + b_j)}_{\text{how well the key matches}}\ \underbrace{\mathbf{v}_j}_{\text{what gets written}} + \mathbf{b}_2
```

| lens | the same idea, in one line |
|---|---|
| 🗣️ plain words | 256 small detectors; each one that fires adds its own correction |
| 🧠 brain and mind | a 1943 cartoon of a neuron; real neurons are far richer (one can compute XOR) |
| 📐 geometry | each unit is a hyperplane; together they fold space into many linear pieces |
| 🎲 approximation theory | one hidden layer can approximate any continuous function, given enough units |
| 💻 memory | rows of $`W_1`$ are keys, rows of $`W_2`$ are values: a key–value store for facts |
| 💻 hardware | two thirds of each block's weights; mixture-of-experts makes it sparse |
| ⚖️ the critics | neurons are polysemantic: features live in superposition |
| 🔬 measured | 29% and 25% of units active; neuron 95 writes numbers, neuron 8 sentence starts |

## 🗣️ Plain words

After attention has gathered context into each token's vector, the MLP processes every token on its own. It expands the 64 numbers to 256, passes each through a soft on/off switch (GELU), and shrinks back to 64. Read the formula's right-hand side: each of the 256 hidden units checks one pattern (its **key**); the better the match, the more of its own vector (its **value**) gets added to the token's stream. "Is this the word after *Moscow is*? Then push towards *cold*."

## 🧠 Brain and mind

The artificial neuron goes back to McCulloch and Pitts (1943): sum weighted inputs and fire if above a threshold [1]. Rosenblatt's **perceptron** (1958) learned those weights [2] ([math chapter 1](../math/01-perceptron.md)).

Real neurons are much more capable. Gidon and colleagues found that dendrites of human cortical neurons can compute **XOR** [3], the function Minsky and Papert proved a single perceptron cannot [4]. Beniaguev, Segev and London trained deep networks to mimic a detailed model of a single cortical neuron and needed five to eight layers to do it [5]. A "neuron" in a network is a unit of computation inspired by biology, not a model of one.

## 📐 Geometry

Each unit $`\mathbf{k}_j\cdot\mathbf{x} + b_j = 0`$ is a **hyperplane** cutting the 64-dimensional space in two. GELU is nearly zero on one side and nearly linear on the other, so the MLP is close to a piecewise-linear function whose pieces are carved out by 256 hyperplanes. Stacking layers *folds* space: Montúfar and colleagues showed the number of linear regions can grow exponentially with depth [6]. Olah's visual essay shows networks untangling curled-up data by stretching and folding [7].

## 🎲 Approximation theory

**Universal approximation** (Cybenko 1989; Hornik, Stinchcombe and White 1989): for any continuous function $`f`$ on a closed, bounded (compact) region and any tolerance $`\varepsilon > 0`$, there is a one-hidden-layer network $`g`$ with enough units such that $`|f(\mathbf{x}) - g(\mathbf{x})| < \varepsilon`$ everywhere [8, 9].

It is an existence result. It does not say how many units are needed (sometimes astronomically many), nor that gradient descent will find the weights. It explains why MLPs *can* represent what they need to, not why they learn it.

## 💻 Memory: facts as key–value pairs

Geva and colleagues read the MLP exactly as the formula above: rows of $`W_1`$ are **keys** that match textual patterns, rows of $`W_2`$ are **values** that promote particular next tokens [10]. Meng and colleagues located factual associations ("The Eiffel Tower is in ___") in mid-layer MLPs and edited them by changing one weight matrix [11]. 3Blue1Brown's chapter 7 animates this view [12].

Here, `measure.py` takes the three most active hidden units of block 1 and reads what each value vector writes by projecting it through the output layer (the unembedding):

| unit | top tokens its value vector promotes |
|--:|---|
| 22 | ` and`, `.`, `,`, ` it`, line break, ` the` |
| 95 | ` 4`, `?`, `:`, ` very`, ` 3`, ` San` |
| 8 | `A`, `Th`, `If`, `R`, `The`, `ort` |

Unit 22 writes sentence glue, unit 8 writes sentence openings, unit 95 mixes numbers with unrelated tokens. That last mix is the next lens.

## ⚖️ The critics: superposition

If each unit stored one clean concept, interpretability would be easy. Usually it does not. Elhage and colleagues showed networks store **more features than they have neurons** by overlapping them in nearly-orthogonal directions, **superposition** [13], which makes single neurons **polysemantic**. Sparse autoencoders pull the features apart again [14]. This repository's [sparse autoencoder](../interpretability/) turns block 1's 256 neurons into 512 features and raises the share that are single-minded from **51% to 82%**.

## 💻 Hardware

Per block, attention has $`4d^2 = 16{,}384`$ weights and the MLP $`2\,d\,d_{ff} = 32{,}768`$: the MLP holds exactly **two thirds** of the matrix weights and does two thirds of the per-token multiplications. **Mixture of experts** replaces one MLP by many and routes each token to a few of them [15], so a model can hold far more parameters than it uses per token, a form of the sparsity measured below.

## 🏛️ History

| year | step |
|:-:|---|
| 1943 | McCulloch and Pitts: the threshold neuron [1] |
| 1958 | Rosenblatt: the perceptron learns [2] |
| 1969 | Minsky and Papert: one layer cannot do XOR [4]; neural network funding collapses |
| 1986 | backpropagation trains hidden layers ([page 9](09-backpropagation.md)) |
| 1989 | universal approximation theorems [8, 9] |
| 2016–20 | GELU [16]; gated variants such as SwiGLU now common [17] |
| 2021–24 | MLPs as key–value memories [10]; superposition and sparse autoencoders [13, 14] |

## 🔬 Measured on this model

| quantity | value |
|---|---|
| hidden units with positive input (GELU "on"), block 0 / block 1 | **29% / 25%** |
| MLP share of each block's matrix weights | 2/3 exactly |
| sparse autoencoder: single-minded units → features | 51% → 82% |

Only about a quarter of the units fire for a typical token. Brains are sparse too: Lennie estimated that the energy budget of the human cortex allows only around 1% of its neurons to be strongly active at once [18].

## 🧩 Misconceptions

- **"One neuron = one concept."** Sometimes, rarely; most units are polysemantic.
- **"The MLP is a separate network bolted on."** It is the same perceptron as [chapter 1](../math/01-perceptron.md), applied to every token independently and reading from and writing to the residual stream.
- **"Universal approximation means MLPs learn anything."** It means they can represent anything, given possibly enormous width.

## 🔗 Where the angles meet

Biology (🧠) gave the unit, approximation theory (🎲) proved enough units suffice, geometry (📐) shows how they carve space, and the key–value reading (💻) says what that carving is used for in a language model: storing associations. Superposition (⚖️) is why the stored associations are hard to read off one neuron at a time, and why both the brain (1% active) and mixture-of-experts models lean on sparsity.

## ✅ Check yourself

<details><summary>Rewrite the MLP as a sum over hidden units. What plays the role of "key" and of "value"?</summary>

$`\sum_j \operatorname{GELU}(\mathbf{k}_j\cdot\mathbf{x}+b_j)\,\mathbf{v}_j`$ with $`\mathbf{k}_j`$ = row $`j`$ of $`W_1`$ and $`\mathbf{v}_j`$ = column $`j`$ of $`W_2`$ (written as a row in code).
</details>

<details><summary>Why does a single perceptron fail at XOR but a dendrite can compute it?</summary>

XOR is not linearly separable; one hyperplane cannot split it. A dendrite has non-monotonic responses (the measured dendritic spikes are strongest for intermediate input), which gives it a second "fold".
</details>

<details><summary>What does superposition predict about reading a single neuron?</summary>

That it will often respond to several unrelated things, because several features share its direction.
</details>

## 📚 References

1. 🧠 **paper** · McCulloch, W. S., Pitts, W. (1943). [A logical calculus of the ideas immanent in nervous activity](https://doi.org/10.1007/BF02478259). *Bulletin of Mathematical Biophysics.*
2. 🏛️ **paper** · Rosenblatt, F. (1958). [The perceptron: a probabilistic model for information storage and organization in the brain](https://doi.org/10.1037/h0042519). *Psychological Review.*
3. 🧠 **paper** · Gidon, A. et al. (2020). [Dendritic action potentials and computation in human layer 2/3 cortical neurons](https://doi.org/10.1126/science.aax6239). *Science.*
4. 🏛️ **reference** · [Perceptrons (book)](https://en.wikipedia.org/wiki/Perceptrons_(book)). Minsky, M., Papert, S. (1969).
5. 🧠 **paper** · Beniaguev, D., Segev, I., London, M. (2021). [Single cortical neurons as deep artificial neural networks](https://doi.org/10.1016/j.neuron.2021.07.002). *Neuron.*
6. 📐 **paper** · Montúfar, G. et al. (2014). [On the Number of Linear Regions of Deep Neural Networks](https://arxiv.org/abs/1402.1869). *NeurIPS.*
7. 📐 **article** · Olah, C. (2014). [Neural Networks, Manifolds, and Topology](https://colah.github.io/posts/2014-03-NN-Manifolds-Topology/).
8. 🎲 **paper** · Cybenko, G. (1989). [Approximation by superpositions of a sigmoidal function](https://doi.org/10.1007/BF02551274). *Mathematics of Control, Signals and Systems.*
9. 🎲 **paper** · Hornik, K., Stinchcombe, M., White, H. (1989). [Multilayer feedforward networks are universal approximators](https://doi.org/10.1016/0893-6080(89)90020-8). *Neural Networks.*
10. 💻 **paper** · Geva, M. et al. (2021). [Transformer Feed-Forward Layers Are Key-Value Memories](https://arxiv.org/abs/2012.14913). *EMNLP.*
11. 💻 **paper** · Meng, K. et al. (2022). [Locating and Editing Factual Associations in GPT](https://arxiv.org/abs/2202.05262). *NeurIPS.*
12. 🗣️ **video** · 3Blue1Brown (2024). [How might LLMs store facts (Deep Learning chapter 7)](https://www.3blue1brown.com/lessons/mlp).
13. ⚖️ **paper** · Elhage, N. et al. (2022). [Toy Models of Superposition](https://transformer-circuits.pub/2022/toy_model/index.html). *Anthropic.*
14. ⚖️ **paper** · Bricken, T. et al. (2023). [Towards Monosemanticity: Decomposing Language Models With Dictionary Learning](https://transformer-circuits.pub/2023/monosemantic-features/index.html). *Anthropic.*
15. 💻 **paper** · Shazeer, N. et al. (2017). [Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer](https://arxiv.org/abs/1701.06538). *ICLR.*
16. 🏛️ **paper** · Hendrycks, D., Gimpel, K. (2016). [Gaussian Error Linear Units (GELUs)](https://arxiv.org/abs/1606.08415).
17. 💻 **paper** · Shazeer, N. (2020). [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202).
18. 🧠 **paper** · Lennie, P. (2003). [The cost of cortical computation](https://doi.org/10.1016/S0960-9822(03)00135-0). *Current Biology.*

<sub>[🔭 All angles](README.md) · [next: 7 Residual stream →](07-residual-stream.md)</sub>
